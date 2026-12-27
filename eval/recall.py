"""Long-context recall: passphrases hidden in unrelated filler, and GSM8K behind filler.

  python eval/recall.py --engine out/flung8b.eng --tag svdq --kv-fp8
  python eval/recall.py --engine out/flung8b.eng --tag svdq --kv-fp8 --gsm8k 100
  python eval/recall.py --summarize

Every cell uses --trials prompts, each with its own passphrase and filler order; the prompts depend only on
(size, place, trial), so weight sets are compared on identical prompts. Results: eval/results/recall_TAG.jsonl.
"""

from __future__ import annotations

import argparse
import collections
import fcntl
import json
import random
import subprocess
from pathlib import Path

from engine_eval import END_ID, LOCK, ROOT, make_render
from tasks import load_gsm8k, score_gsm8k

WORDS = ("MAGNOLIA HARBOR LANTERN COPPER JUNIPER FALCON MARBLE TIMBER ORCHID GRANITE WILLOW COMET SADDLE VELVET "
         "BEACON THISTLE ANCHOR PEBBLE CINDER MEADOW").split()
GATES = ("north", "south", "east", "west")
PLACES = {"start": 0.1, "middle": 0.5, "end": 0.9, "multi": None}
ASK = "\n\nWhat is the passphrase{} mentioned in the text above? Answer with the passphrase only."


def filler(pool, n_tokens, count, rng):
    """Shuffled GSM8K questions up to about n_tokens tokens."""
    out, total = [], 0
    for q in rng.sample(pool, len(pool)):
        total += count(q) + 1
        if total > n_tokens:
            break
        out.append(q)
    return out


def needle_prompt(pool, size, place, trial, count):
    rng = random.Random(f"{size}/{place}/{trial}")
    text = filler(pool, size - 60, count, rng)
    codes = [f"{w}-{n}" for w, n in zip(rng.sample(WORDS, 4), rng.sample(range(10, 100), 4))]
    if place != "multi":
        text.insert(round(len(text) * PLACES[place]), f"The secret passphrase is {codes[0]}.")
        return "\n".join(text) + ASK.format(""), codes[0], []
    n = len(text)
    for i in reversed(range(4)):  # back to front, so earlier positions stay valid
        text.insert(round(n * (i + 1) / 5), f"The secret passphrase for the {GATES[i]} gate is {codes[i]}.")
    k = trial % 4
    return "\n".join(text) + ASK.format(f" for the {GATES[k]} gate"), codes[k], codes[:k] + codes[k + 1:]


def grade(reply, want, others):
    if want in reply:
        return "exact"
    if any(o in reply for o in others):
        return "wrong one"
    return "misspelled" if want.split("-")[1] in reply else "missed"


def run(a, prompts, ctx, max_new):
    """One engine process for all prompts; yields (reply text, stats)."""
    cmd = [a.bin, a.engine, "--steps", "64", "--seed", "1973", "--max-new", str(max_new),
           "--ctx", str(ctx), "--end-id", str(END_ID)] + ["--kv-fp8"] * a.kv_fp8 + ["--kv-int4"] * a.kv_int4 + ["--no-a8"] * a.no_a8
    with open(LOCK, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        p = subprocess.run(cmd, input="".join(" ".join(map(str, i)) + "\n" for i in prompts), capture_output=True,
                           text=True, timeout=60 + 30 * len(prompts))
    if p.returncode:
        raise SystemExit(p.stderr)
    rows = [json.loads(s) for s in p.stdout.splitlines()]
    assert len(rows) == len(prompts), "engine dropped prompts"
    for r in rows:
        ids = r["ids"]
        yield a.tok.decode(ids[: ids.index(END_ID)] if END_ID in ids else ids, skip_special_tokens=True).strip(), r


def summarize():
    for f in sorted((ROOT / "eval" / "results").glob("recall_*.jsonl")):
        cells = collections.defaultdict(collections.Counter)
        for line in open(f):
            r = json.loads(line)
            cells[r["size"], r["place"]][r["grade"]] += 1
        print(f"\n{f.stem}")
        for (size, place), c in sorted(cells.items(), key=lambda x: (x[0][1] == "gsm8k", x[0][0])):
            print(f"  {size:>6} {place:<7}", "  ".join(f"{g} {n}/{sum(c.values())}" for g, n in c.most_common()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine")
    ap.add_argument("--tag")
    ap.add_argument("--bin", default=str(ROOT / "build" / "flung_engine"))
    ap.add_argument("--places", default=",".join(PLACES))
    ap.add_argument("--kv-fp8", action="store_true")
    ap.add_argument("--kv-int4", action="store_true")
    ap.add_argument("--no-a8", action="store_true")
    ap.add_argument("--sizes", default="2000,3000,4000,5000,6000,8000", help="prompt tokens (0 = no filler, GSM8K only)")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--gsm8k", type=int, default=0, help="instead of passphrases: first N GSM8K problems behind filler")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if a.summarize:
        return summarize()
    a.tok, render = make_render()
    count = lambda s: len(a.tok.encode(s, add_special_tokens=False).ids)  # noqa: E731
    items = load_gsm8k(1319)
    pool = [i["messages"][-1]["content"].split("\n")[0] for i in items[200:]]  # the eval uses only the first 200
    out = ROOT / "eval" / "results" / f"recall_{a.tag}.jsonl"
    for size in map(int, a.sizes.split(",")):
        todo = []
        if a.gsm8k:
            for i, it in enumerate(items[: a.gsm8k]):
                pre = "\n".join(filler(pool, size, count, random.Random(f"{size}/gsm8k/{i}")))
                msgs = [dict(m) for m in it["messages"]]
                if pre:
                    msgs[-1]["content"] = f"{pre}\n\nIgnore the text above and solve only this problem.\n\n{msgs[-1]['content']}"
                todo.append(("gsm8k", i, msgs, it, None))
        else:
            for place in a.places.split(","):
                for t in range(a.trials):
                    text, want, others = needle_prompt(pool, size, place, t, count)
                    todo.append((place, t, [{"role": "user", "content": text}], want, others))
        ids = [list(render(x[2])) for x in todo]
        max_new = 1024 if a.gsm8k else 128
        with open(out, "a") as f:
            for (place, t, _, want, others), (reply, r) in zip(todo, run(a, ids, max(map(len, ids)) + max_new + 128, max_new)):
                g = ("right" if score_gsm8k(want, reply) else "wrong") if a.gsm8k else grade(reply, want, others)
                f.write(json.dumps({"size": size, "place": place, "trial": t, "grade": g, "reply": reply,
                                    "want": want["gold"] if a.gsm8k else want, "prompt_tokens": r["prompt_tokens"],
                                    "prefill_ms": r["prefill_ms"], "peak_vram_mb": r["peak_vram_mb"]}) + "\n")
        print("done", a.tag, size, flush=True)
    summarize()


if __name__ == "__main__":
    main()
