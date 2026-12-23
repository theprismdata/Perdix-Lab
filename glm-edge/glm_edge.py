"""Standalone GLM-Edge 1.5B Chat decoder for unpadded sequences."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer


class RMSNorm(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(cfg.hidden_size))
        self.eps = cfg.rms_norm_eps

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)
        return y.to(x.dtype) * self.weight


def rotate(x, cos, sin):
    even, odd = x[..., ::2], x[..., 1::2]
    perpendicular = torch.stack((-odd, even), dim=-1).flatten(-2)
    return x * cos + perpendicular * sin


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.width = cfg.head_dim
        self.groups = cfg.num_attention_heads // cfg.num_key_value_heads
        q = cfg.num_attention_heads * self.width
        kv = cfg.num_key_value_heads * self.width
        self.q_proj = nn.Linear(cfg.hidden_size, q, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, kv, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, kv, bias=False)
        self.o_proj = nn.Linear(q, cfg.hidden_size, bias=False)

    def forward(self, x, cos, sin):
        def heads(projection):
            return projection(x).unflatten(-1, (-1, self.width)).transpose(1, 2)

        q = rotate(heads(self.q_proj), cos, sin)
        k = rotate(heads(self.k_proj), cos, sin)
        v = heads(self.v_proj)
        k = k.repeat_interleave(self.groups, dim=1)
        v = v.repeat_interleave(self.groups, dim=1)
        context = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(context.transpose(1, 2).flatten(2))


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate_up_proj = nn.Linear(cfg.hidden_size, 2 * cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x):
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)
        return x + self.mlp(self.post_attention_layernorm(x))


class GlmEdge(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if (cfg.model_type != "glm" or cfg.partial_rotary_factor != 1
                or cfg.attention_bias or cfg.hidden_act != "silu"
                or not cfg.tie_word_embeddings or cfg.num_attention_heads % cfg.num_key_value_heads
                or cfg.head_dim % 2 or getattr(cfg, "rope_scaling", None)):
            raise ValueError("Unsupported GLM-Edge architecture")
        self.cfg = cfg
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.model.layers = nn.ModuleList(Block(cfg) for _ in range(cfg.num_hidden_layers))
        self.model.norm = RMSNorm(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight

    @classmethod
    def load(cls, directory):
        root = Path(directory)
        cfg = SimpleNamespace(**json.loads((root / "config.json").read_text()))
        with torch.device("meta"):
            net = cls(cfg)
        weights = load_file(str(root / "model.safetensors"))
        if not torch.equal(weights["lm_head.weight"], weights["model.embed_tokens.weight"]):
            raise ValueError("Expected tied input and output weights")
        net.load_state_dict(weights, strict=True, assign=True)
        net.lm_head.weight = net.model.embed_tokens.weight
        return net.eval()

    def forward(self, ids, *, last_only=False):
        length = ids.size(1)
        if not 0 < length <= self.cfg.max_position_embeddings:
            raise ValueError("Sequence outside model context window")
        x = self.model.embed_tokens(ids)
        d = self.cfg.head_dim
        exponent = torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d
        freq = 1.0 / (self.cfg.rope_theta ** exponent)
        angle = torch.outer(torch.arange(length, device=x.device).float(), freq)
        angle = angle.repeat_interleave(2, dim=-1)
        cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
        for layer in self.model.layers:
            x = layer(x, cos, sin)
        if last_only:
            x = x[:, -1:]
        return self.lm_head(self.model.norm(x))

    @torch.inference_mode()
    def generate(self, tokens, limit):
        ids = torch.tensor([tokens], device=self.lm_head.weight.device)
        result = []
        for _ in range(limit):
            token = self(ids, last_only=True)[0, -1].argmax()
            if token.item() in self.cfg.eos_token_id:
                break
            result.append(token.item())
            ids = torch.cat((ids, token.view(1, 1)), dim=1)
        return result


def chat_ids(tokenizer, prompt):
    return tokenizer.encode(f"<|user|>\n{prompt}<|assistant|>\n", add_special_tokens=False).ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(__file__).resolve().parent / "model")
    parser.add_argument("prompt")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.directory / "tokenizer.json"))
    net = GlmEdge.load(args.directory)
    tokens = chat_ids(tokenizer, args.prompt)
    print(tokenizer.decode(net.generate(tokens, args.max_new_tokens)))


if __name__ == "__main__":
    main()
