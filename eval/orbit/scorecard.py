"""Scorecard rows from eval/results: python eval/orbit/scorecard.py TAG...

Per tag and task: problems and accuracy per seed, mean ms per forward and tok/s, peak VRAM. Then, per task and tag,
the paired difference to fast_svdq and fast_gptq on the problems and seeds both have (per problem: mean over the
shared seeds), with the exact two-sided sign test on the problems that differ."""
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from compare import load, sign_test  # noqa: E402

BASES = ("fast_svdq", "fast_gptq")


def paired(a, b):
    """b - a over problems whose seeds both have; a, b: compare.load()['per']."""
    d = []
    for p, sb in b.items():
        sa = a.get(p, {})
        seeds = sorted(set(sa) & set(sb))
        if seeds:
            d.append(statistics.mean(sb[s] for s in seeds) - statistics.mean(sa[s] for s in seeds))
    if not d:
        return "no shared problems"
    w, l = sum(x > 0 for x in d), sum(x < 0 for x in d)
    return f"{100 * statistics.mean(d):+.1f} pts on {len(d)} problems ({w} better, {l} worse, sign test p = {sign_test(w, l):.2f})"


def main():
    tags = sys.argv[1:]
    for task in ("gsm8k", "humaneval"):
        for t in tags:
            rows = load(t, task, 64)["rows"]
            if not rows:
                continue
            seeds = sorted({r["seed"] for r in rows})
            acc = {s: round(100 * statistics.mean(r["correct"] for r in rows if r["seed"] == s), 1) for s in seeds}
            n = {s: sum(r["seed"] == s for r in rows) for s in seeds}
            print(f"{task:9s} {t:16s} n {n} acc {acc} ms/fwd {statistics.mean(r['ms_per_forward'] for r in rows):.2f} "
                  f"tok/s {statistics.mean(r['tok_s'] for r in rows):.1f} peak {max(r['peak_vram_mb'] for r in rows)} MB")
        for t in tags:
            per = load(t, task, 64)["per"]
            if per and t not in BASES:
                for base in BASES:
                    print(f"{task:9s} {t:16s} vs {base}: {paired(load(base, task, 64)['per'], per)}")


if __name__ == "__main__":
    main()
