"""Orbit in the engine vs GGUF files in llama.cpp, from the reply rows: python eval/gguf/report.py BASE TAG [TAG ...]
First the paired comparison per problem (pass rate over seeds; 10k bootstrap 95% CI, exact sign test), then
accuracy, speed and time per reply of every tag. Time = prefill + decode for engine rows, wall time of the
request for GGUF rows."""
import json
import math
import random
import statistics
import sys
from pathlib import Path

RES = Path(__file__).resolve().parent.parent / "results"
TASKS = ("humaneval", "gsm8k")


def rows(tag, task):
    return [json.loads(l) for l in (RES / f"engine_{tag}_{task}_s64.jsonl").read_text().splitlines()]


def per_problem(tag, task):
    per = {}
    for r in rows(tag, task):
        per.setdefault(r["id"].split("@")[0], {})[r["seed"]] = r["correct"]
    return per


random.seed(0)
base_tag, tags = sys.argv[1], sys.argv[2:]
for task in TASKS:
    base = per_problem(base_tag, task)
    for tag in tags:
        o = per_problem(tag, task)
        assert set(o) == set(base) and all(len(o[p]) == len(base[p]) for p in base)
        d = [statistics.mean(o[p].values()) - statistics.mean(base[p].values()) for p in base]
        pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
        n = pos + neg
        pv = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(pos, neg) + 1)) / 2 ** n) if n else 1.0
        bs = sorted(statistics.mean(random.choices(d, k=len(d))) for _ in range(10000))
        print(f"{task:9s} {tag} minus {base_tag}: {100 * statistics.mean(d):+.2f} pt, 95% CI [{100 * bs[250]:+.2f}, "
              f"{100 * bs[9750]:+.2f}], better on {pos}, worse on {neg} problems, sign test p={pv:.2f}")
for tag in [base_tag] + tags:
    for task in TASKS:
        r = rows(tag, task)
        tm = [(x["prefill_ms"] + x["decode_ms"]) / 1e3 if "decode_ms" in x else x["wall_s"] for x in r]
        seeds = sorted({x["seed"] for x in r})
        print(f"{tag:12s} {task:9s} n={len(r)} per seed={[sum(x['correct'] for x in r if x['seed'] == s) for s in seeds]} "
              f"acc={100 * sum(x['correct'] for x in r) / len(r):.2f} tok/s={sum(x['n_tokens'] for x in r) / sum(tm):.1f} "
              f"mean of per-reply tok/s={statistics.mean(x['n_tokens'] / s for x, s in zip(r, tm)):.1f} "
              f"tokens/reply={statistics.mean(x['n_tokens'] for x in r):.0f} blocks/reply={statistics.mean(x['blocks'] for x in r):.2f} "
              f"s/reply={statistics.mean(tm):.2f} hit_max_new={sum(x['hit_max_new'] for x in r)} peak={max(x['peak_vram_mb'] for x in r)} MB")
