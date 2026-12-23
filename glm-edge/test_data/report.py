"""Summarize four option orders and list errors in the initial order."""
import json
import sys
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parent
device = sys.argv[1] if len(sys.argv) > 1 else "mps"
runs = [[json.loads(s) for s in (root / f"results-{device}-{i}.jsonl").read_text().splitlines()] for i in range(4)]
assert all(len(run) == 100 for run in runs)
for group in zip(*runs):
    assert len({r["question"] for r in group}) == 1
    assert len({r["options"]["ABCD".index(r["answer"])] for r in group}) == 1
print("# GLM-Edge 1.5B Chat 평가", device.upper())
print("\n동일한 100문항의 보기 순서만 변경했습니다. 각 열은 정답 수입니다.\n")
print("|분야|기본|1칸|2칸|3칸|네 번 모두 정답|\n|---|---:|---:|---:|---:|---:|")
for cat in [*dict.fromkeys(r["category"] for r in runs[0]), None]:
    groups = [g for g in zip(*runs) if cat is None or g[0]["category"] == cat]
    counts = [sum(r["correct"] for r in col) for col in zip(*groups)]
    stable = sum(all(r["correct"] for r in g) for g in groups)
    print("", cat or "전체", *counts, stable, "", sep="|")
all_rows = sum(runs, [])
print("\n총 정답", sum(r["correct"] for r in all_rows), "/ 400")
print("\n선택 분포", dict(sorted(Counter(r["prediction"] for r in all_rows).items())))
print("\n전체 어휘에서 첫 토큰이 정답인 횟수", sum(r["first_correct"] for r in all_rows))
print("\n## 기본 순서 오답\n\n|번호|질문|정답|모델 선택|\n|---|---|---|---|")
for r in runs[0]:
    if not r["correct"]:
        a, b = [r["options"]["ABCD".index(r[k])] for k in ("answer", "prediction")]
        print(f'|{r["id"]}|{r["question"]}|{a}|{b}|')
