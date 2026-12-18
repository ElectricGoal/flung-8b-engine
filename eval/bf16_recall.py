"""The prompts of eval/recall.py on the original bf16 model, streamed through an 8 GB GPU (ref/stream_model.py).

  FLUNG_MODEL_DIR=/path/to/flung-8b python eval/bf16_recall.py 4000/start 4000/multi   # resumes; recall_bf16.jsonl
  ... eval/bf16_recall.py --gptq golden/quant/gptq 4000/start   # official code, 4-bit GPTQ trunk; recall_bf16_w4.jsonl
"""
import argparse
import json
import sys
import time

import torch
from safetensors import safe_open
from recall import ROOT, grade, needle_prompt
from tasks import load_gsm8k

sys.path.insert(0, str(ROOT / "ref"))
from stream_model import load_streamed, load_tokenizer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--gptq")
ap.add_argument("cells", nargs="+")
a = ap.parse_args()
TRIALS = 20
model, st, (_, gf, _) = load_streamed(resident_blocks=2)
tok = load_tokenizer()

if a.gptq:
    def w4(layer, name, w):
        with safe_open(f"{a.gptq}/L{layer:02d}.safetensors", framework="pt", device="cuda") as f:
            q, s, z = (f.get_tensor(f"{name}.{k}").float() for k in ("q", "scale", "zero"))
        return ((q.view(*s.shape, -1) - z[..., None]) * s[..., None]).view_as(w).to(w.dtype)

    st.weight_fn = w4

load, loaded = st.load, [None]


def load_once(layer):
    if loaded[0] != layer:
        load(layer)
        loaded[0] = layer


st.load = load_once
official_prefill = gf.prefill


def prefill(m, prompt, offset):
    """Official prefill with the loops swapped: every chunk through layer i, then layer i+1 (one weight sweep)."""
    chunks, start = [], 0
    while start < prompt.numel():
        end = min(prompt.numel(), start + 128 - (offset + start) % 128)
        x = m.clean_state_from_ids(prompt[None, start:end])
        pos = torch.arange(offset + start, offset + end, device=prompt.device)[None]
        chunks.append([m.input_head(m._embed_inputs(x, x)), m._time_cond(torch.zeros(1, end - start, device=x.device), None),
                       m.rope(1, end - start, pos, x.device)])
        start = end
    caches = []
    for block in m.blocks:
        kv = None
        for c in chunks:
            c[0], (k, v) = block(c[0], c[1], c[2], past_kv=kv, return_kv=True)
            kv = (k, v) if kv is None else (torch.cat([kv[0], k], 2), torch.cat([kv[1], v], 2))
        caches.append(kv)
    return caches


with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):  # self-check: bit-identical caches
    ids = torch.tensor(tok("The archive room held shelves of ledgers, maps and letters. " * 25)["input_ids"], device="cuda")
    for (k0, v0), (k1, v1) in zip(official_prefill(model, ids, 28), prefill(model, ids, 28)):
        assert torch.equal(k0, k1) and torch.equal(v0, v1), "prefill differs from the official one"
print(f"prefill check ok ({ids.numel()} tokens)", flush=True)
gf.prefill = prefill

count = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])  # noqa: E731
pool = [i["messages"][-1]["content"].split("\n")[0] for i in load_gsm8k(1319)[200:]]
out = ROOT / f"eval/results/recall_bf16{'_w4' if a.gptq else ''}.jsonl"
done = {(r["size"], r["place"], r["trial"]) for r in map(json.loads, out.open())} if out.exists() else set()
with out.open("a") as f:
    for cell in a.cells:
        size, place = int(cell.split("/")[0]), cell.split("/")[1]
        for t in range(TRIALS):
            if (size, place, t) in done:
                continue
            text, want, others = needle_prompt(pool, size, place, t, count)
            t0 = time.perf_counter()
            r = model.generate_chat([{"role": "user", "content": text}], tok, steps=64, max_new_tokens=128, seed=1973)
            g = grade(r["text"], want, others)
            f.write(json.dumps({"size": size, "place": place, "trial": t, "grade": g, "reply": r["text"], "want": want}) + "\n")
            f.flush()
            print("bf16", cell, t, g, f"{time.perf_counter() - t0:.0f}s", f"{torch.cuda.max_memory_allocated() / 2**20:.0f}MB", flush=True)
