"""HumanEval-164 x 3 seeds on the original bf16 model with its official code, scored like the engine. Needs ~20 GB of VRAM.

  python eval/bf16_humaneval.py      # resumes; writes eval/results/ref_bf16_l4_humaneval_s64.jsonl
"""
import json
import time
from pathlib import Path

import torch
from tasks import load_humaneval, score_humaneval
from transformers import AutoModel, AutoTokenizer

REPO, REV = "black-forest-labs/flung-8b", "38e2406e4850e04e78f2032a7ad4c07e57ce81fe"
OUT = Path(__file__).parent / "results/ref_bf16_l4_humaneval_s64.jsonl"

tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
model = AutoModel.from_pretrained(REPO, revision=REV, trust_remote_code=True, dtype=torch.bfloat16, device_map={"": "cuda"}).eval()
done = {json.loads(l)["id"] for l in OUT.open()} if OUT.exists() else set()
with OUT.open("a") as f:
    for seed in (1973, 1974, 1975):
        for it in load_humaneval(n=164, stride=1):
            rid = f"{it['id']}@{seed}"
            if rid in done:
                continue
            t = time.perf_counter()
            r = model.generate_chat(it["messages"], tok, steps=64, stable_stop=4, temperature=0.3, top_p=0.9, max_new_tokens=1024, seed=seed)
            f.write(json.dumps({"id": rid, "task": "humaneval", "seed": seed, "steps": 64, "backend": "official_bf16_l4",
                                "correct": score_humaneval(it, r["text"]), "text": r["text"], "n_tokens": r["n_tokens"],
                                "nfe_per_block": r["nfe_per_block"], "seconds": time.perf_counter() - t}) + "\n")
            f.flush()
