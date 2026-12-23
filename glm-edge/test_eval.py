"""Four-choice evaluation using only the local decoder."""
import argparse
import json
from collections import Counter
from pathlib import Path
import unittest

from glm_edge import GlmEdge, Tokenizer, chat_ids, torch

ROOT = Path(__file__).resolve().parent
KEYS = "ABCD"


def samples():
    return [json.loads(line) for line in (ROOT / "test_data/samples.jsonl").read_text().splitlines()]


class DatasetTest(unittest.TestCase):
    def test_samples(self):
        rows = samples()
        self.assertEqual([r["id"] for r in rows], list(range(1, 101)))
        self.assertEqual(len({r["question"] for r in rows}), 100)
        self.assertEqual(Counter(r["answer"] for r in rows), Counter(KEYS * 25))
        self.assertEqual(list(Counter(r["category"] for r in rows).values()), [10] * 10)
        for r in rows:
            self.assertEqual(len(r["options"]), 4)
            self.assertEqual(len(set(r["options"])), 4)


def prompt(r):
    options = "\n".join(f"{k}. {v}" for k, v in zip(KEYS, r["options"]))
    return f'{r["question"]}\n{options}\nAnswer with only one letter: A, B, C or D.'


@torch.inference_mode()
def evaluate(device, shift):
    tok = Tokenizer.from_file(str(ROOT / "model/tokenizer.json"))
    labels = [tok.encode(k, add_special_tokens=False).ids for k in KEYS]
    if any(len(ids) != 1 for ids in labels):
        raise ValueError("Expected one token per option")
    ids = [v[0] for v in labels]
    model = GlmEdge.load(ROOT / "model").to(device)
    rows = samples()
    for i, row in enumerate(rows, 1):
        options = row["options"]
        row["options"] = options[shift:] + options[:shift]
        row["answer"] = KEYS[(KEYS.index(row["answer"]) - shift) % 4]
        tokens = chat_ids(tok, prompt(row))
        logits = model(torch.tensor([tokens], device=device), last_only=True)[0, 0].float().cpu()
        if not torch.isfinite(logits).all():
            raise ValueError(f"Invalid logits at {i}")
        scores = logits[ids]
        pred = KEYS[scores.argmax().item()]
        top = logits.argmax().item()
        row.update(prediction=pred, correct=pred == row["answer"],
                   first_token=tok.id_to_token(top), first_correct=top == ids[KEYS.index(row["answer"])],
                   logits=dict(zip(KEYS, scores.tolist())))
        if i % 10 == 0:
            print(i, row["category"], sum(r["correct"] for r in rows[i-10:i]), flush=True)
    out = ROOT / "test_data" / f"results-{device}-{shift}.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print("Choice:", sum(r["correct"] for r in rows), "First token:", sum(r["first_correct"] for r in rows))
    print(Counter(r["prediction"] for r in rows), Counter(r["first_token"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--shift", type=int, choices=range(4), default=0)
    args = parser.parse_args()
    evaluate(args.device, args.shift)
