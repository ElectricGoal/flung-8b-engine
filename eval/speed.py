"""Speed of whole exams from the reply rows: python eval/speed.py TAG [TAG ...] [--task gsm8k] [--seeds 1973]
ms/forward = sum decode time / sum forwards, tok/s = sum reply tokens / sum (prefill + decode) time, peak VRAM."""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("tags", nargs="+")
ap.add_argument("--task", default="gsm8k")
ap.add_argument("--steps", type=int, default=64)
ap.add_argument("--seeds", default=None, help="comma list (default: all)")
a = ap.parse_args()
seeds = a.seeds and {int(s) for s in a.seeds.split(",")}
for tag in a.tags:
    path = Path(__file__).resolve().parent / "results" / f"engine_{tag}_{a.task}_s{a.steps}.jsonl"
    rows = [r for r in map(json.loads, path.read_text().splitlines()) if not seeds or r["seed"] in seeds]
    fwd = sum(r["decode_ms"] / r["ms_per_forward"] for r in rows)
    ms = sum(r["decode_ms"] for r in rows)
    tok_s = sum(r["n_tokens"] for r in rows) / (sum(r["prefill_ms"] + r["decode_ms"] for r in rows) / 1e3)
    acc = 100 * sum(r["correct"] for r in rows) / len(rows)
    print(f"{tag:24s} {a.task:9s} n={len(rows):4d} acc={acc:5.1f} ms/forward={ms / fwd:5.2f} tok/s={tok_s:6.1f} "
          f"peak={max(r['peak_vram_mb'] for r in rows)} MB")
