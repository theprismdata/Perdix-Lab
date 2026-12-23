"""Compare local HF reference with saved MPS predictions. Requires transformers."""
import json
from collections import Counter
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from test_eval import ROOT, KEYS, prompt, chat_ids, Tokenizer


@torch.inference_mode()
def main():
    folder = ROOT / "model"
    data = ROOT / "test_data"
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    simple = Tokenizer.from_file(str(folder / "tokenizer.json"))
    ids = [tok.encode(k, add_special_tokens=False) for k in KEYS]
    assert ids == [simple.encode(k, add_special_tokens=False).ids for k in KEYS]
    assert all(len(x) == 1 for x in ids)
    labels = [x[0] for x in ids]
    model = AutoModelForCausalLM.from_pretrained(
        folder, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).eval().to("mps")
    print(type(model).__name__, model.dtype, model.device, flush=True)
    total = []
    for shift in range(4):
        rows = [json.loads(line) for line in (data / f"results-mps-{shift}.jsonl").read_text().splitlines()]
        assert len(rows) == 100
        results = []
        for row in rows:
            question = prompt(row)
            tokens = tok.apply_chat_template([dict(role="user", content=question)],
                       tokenize=True, add_generation_prompt=True, return_dict=False)
            assert tokens == chat_ids(simple, question)
            out = model(torch.tensor([tokens], device="mps"), use_cache=False, logits_to_keep=1)
            logits = out.logits[0, -1].float().cpu()
            assert torch.isfinite(logits).all()
            scores = logits[labels]
            pred = KEYS[scores.argmax().item()]
            top = tok.convert_ids_to_tokens(logits.argmax().item())
            diff = max(abs(row["logits"][k] - score) for k, score in zip(KEYS, scores.tolist()))
            results.append(dict(id=row["id"], shift=shift, category=row["category"],
                answer=row["answer"], prediction=pred, correct=pred == row["answer"],
                first_token=top, logits=dict(zip(KEYS, scores.tolist())), max_error=diff,
                same_choice=pred == row["prediction"], same_first=top == row["first_token"]))
        (data / f"original-mps-{shift}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in results))
        total.extend(results)
        print(shift, sum(r["correct"] for r in results), Counter(r["prediction"] for r in results),
              sum(r["same_choice"] for r in results), max(r["max_error"] for r in results), flush=True)
    print({k:sum(r[k] for r in total) for k in ("correct","same_choice","same_first")})
    print(Counter(r["prediction"] for r in total), Counter(r["max_error"] for r in total).most_common(5))


if __name__ == "__main__":
    main()
