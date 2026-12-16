"""Record trunk inputs with the official bf16 model, then quantize the trunk to W4A4 + low rank (ref/svdq.py).

  python ref/svdq_run.py collect  --model models/flung-8b --data out/calib            # needs ~20 GB of VRAM, ~110 GB of disk
  python ref/svdq_run.py quantize --model models/flung-8b --data out/calib --out out/svdq --gptq golden/quant/gptq
  python ref/svdq_run.py quantize ... --layers 0,17,33 --rank 128                     # without --out: only report errors

Calibration prompts come from prompts(); none are in the GSM8K-test / HumanEval evals.
The last HELD_OUT prompts are never fitted: the reported output errors are measured on them, next to the same error for
the engine's current W4A8 (GPTQ codes, int8 activations per token and group of 128).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

import quant as Q
import svdq
from prompts import CALIB_PROMPTS, gsm8k_messages

OPS = ("attn.qkv", "attn.proj", "mlp.0", "mlp.2")
HELD_OUT = 16
MATH_SUBJECTS = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus")


def prompts(n: int, source: str) -> list[list[dict]]:
    """bench: GSM8K train + MBPP train, the style of the evals. The other two avoid GSM8K and MBPP, to check that a gain is
    not just calibration data that looks like the benchmark. general: two Dolly prompts per CodeAlpaca one.
    mixed: half Dolly, a quarter MATH train, a quarter CodeAlpaca."""
    from datasets import concatenate_datasets, load_dataset

    pick = lambda d, k: d.shuffle(seed=0).select(range(k))
    user = lambda text: [{"role": "user", "content": text.strip()}]
    if source != "bench":
        chat = load_dataset("databricks/databricks-dolly-15k", split="train").filter(lambda r: len(r["instruction"] + r["context"]) < 2000)
        code = load_dataset("sahil2801/CodeAlpaca-20k", split="train")
        chat = [user(f"{r['instruction']}\n\n{r['context']}") for r in pick(chat, n // 2 if source == "mixed" else n // 3 * 2)]
        code = [user(f"{r['instruction']}\n\n{r['input']}") for r in pick(code, n // 4 if source == "mixed" else n // 3)]
        if source == "mixed":
            math = concatenate_datasets([load_dataset("EleutherAI/hendrycks_math", c, split="train") for c in MATH_SUBJECTS])
            math = [user(r["problem"]) for r in pick(math, n // 4)]
            return [m for i in range(n // 4) for m in (chat[2 * i], math[i], chat[2 * i + 1], code[i])]
        out = [m for k, m in CALIB_PROMPTS.items() if not k.startswith("c_math")]
        for i, c in enumerate(code):
            out += [chat[2 * i], chat[2 * i + 1], c]
        return out
    math = pick(load_dataset("openai/gsm8k", "main", split="train"), n // 2)
    code = pick(load_dataset("google-research-datasets/mbpp", "full", split="train"), n // 2)
    out = list(CALIB_PROMPTS.values())
    for m, c in zip(math, code):
        ask = f"{c['text']} Your code should satisfy this test:\n{c['test_list'][0]}\nReturn the function in one ```python block."
        out += [gsm8k_messages(m["question"]), user(ask)]
    return out


@torch.no_grad()
def collect(a):
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModel.from_pretrained(a.model, trust_remote_code=True, dtype=torch.bfloat16, device_map={"": "cuda"}).eval()
    a.data.mkdir(parents=True, exist_ok=True)
    files = {(i, op): open(a.data / f"L{i:02d}.{op}.f16", "wb") for i in range(len(model.blocks)) for op in OPS}
    k = {op: model.blocks[0].get_submodule(op).in_features for op in OPS}
    gen = torch.Generator(device="cuda").manual_seed(0)

    def hook(key):
        def pre(_m, args):
            x = args[0].flatten(0, -2)
            x[torch.randperm(len(x), device=x.device, generator=gen)[:a.rows_per_pass]].half().cpu().numpy().tofile(files[key])
        return pre

    for i, b in enumerate(model.blocks):
        for op in OPS:
            b.get_submodule(op).register_forward_pre_hook(hook((i, op)))
    todo, fit_rows = prompts(a.prompts, a.source), None
    rows = lambda: files[0, "mlp.0"].tell() // (2 * k["mlp.0"])
    for j, m in enumerate(todo):
        if j == len(todo) - HELD_OUT:
            fit_rows = rows()
        t0 = time.time()
        r = model.generate_chat(m, tok, max_new_tokens=512, seed=j)
        print(f"{j + 1}/{len(todo)}: {r['n_tokens']} tok, {time.time() - t0:.1f}s, {rows()} rows", flush=True)
    meta = {"rows": rows(), "fit_rows": fit_rows, "k": k, "prompts": len(todo)}
    for f in files.values():
        f.close()
    (a.data / "meta.json").write_text(json.dumps(meta))
    print(meta)


def w4a8_error(gptq_dir: Path, i: int, op: str, x: torch.Tensor, ref: torch.Tensor) -> float:
    with safe_open(str(gptq_dir / f"L{i:02d}.safetensors"), framework="pt", device="cuda") as f:
        w = Q.int4_dequant(*(f.get_tensor(f"{op}.weight.{n}").float() for n in ("q", "scale", "zero")))
    z = Q.act_int8(x.unflatten(-1, (-1, Q.GROUP))).flatten(-2)
    return svdq.rel_err(z @ w.T, ref)


@torch.no_grad()
def quantize(a):
    meta = json.loads((a.data / "meta.json").read_text())
    layers = range(34) if a.layers is None else [int(v) for v in a.layers.split(",")]
    report = open(a.report, "a")
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
    with safe_open(str(a.model / "model.safetensors"), framework="pt", device="cuda") as st:
        for i in layers:
            dst = a.out / f"L{i:02d}.safetensors" if a.out else None
            if dst and dst.exists():  # resume
                continue
            tensors = {}
            for op in a.ops.split(","):
                t0 = time.time()
                x = torch.from_file(str(a.data / f"L{i:02d}.{op}.f16"), size=meta["rows"] * meta["k"][op],
                                    dtype=torch.float16).view(meta["rows"], -1)
                w = st.get_tensor(f"blocks.{i}.{op}.weight").float()
                p = svdq.quantize_linear(w, x[: meta["fit_rows"]], a.rank, a.iters, a.damp, a.abits)
                held = x[meta["fit_rows"]:].cuda().float()
                ref = held @ w.T
                row = {"layer": i, "op": op, "abits": a.abits, "rank": a.rank, "damp": a.damp, "iters": a.iters, "best_iter": p["iter"], "smooth": p["smooth_name"],
                       "fit_err": round(max(p["rel_mse"], 0) ** 0.5, 4), "held_err": round(svdq.rel_err(svdq.apply(p, held), ref), 4)}
                if a.gptq:
                    row["w4a8_held_err"] = round(w4a8_error(a.gptq, i, op, held, ref), 4)
                row["s"] = round(time.time() - t0, 1)
                print(json.dumps(row), flush=True)
                report.write(json.dumps(row) + "\n")
                report.flush()
                empty = torch.zeros(0, w.shape[1])
                tensors |= {f"{op}.q": p["q"], f"{op}.scale": p["scale"].half(), f"{op}.zero": p["zero"].to(torch.uint8),
                            f"{op}.smooth": p["smooth"], f"{op}.down": (p["down"] if a.rank else empty).half(),
                            f"{op}.up": (p["up"] if a.rank else torch.zeros(len(w), 0)).half()}
                del p, w, held, ref
                torch.cuda.empty_cache()
            if dst:
                tmp = dst.with_suffix(".tmp")
                save_file({n: t.contiguous().cpu() for n, t in tensors.items()}, str(tmp))
                tmp.rename(dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["collect", "quantize"])
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--prompts", type=int, default=250)
    ap.add_argument("--source", choices=["bench", "general", "mixed"], default="bench")
    ap.add_argument("--rows-per-pass", type=int, default=12, help="random token rows kept per forward pass")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--gptq", type=Path)
    ap.add_argument("--layers")
    ap.add_argument("--ops", default=",".join(OPS))
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--iters", type=int, default=2)
    ap.add_argument("--damp", type=float, default=0.001)
    ap.add_argument("--abits", type=int, choices=[4, 8], default=4)
    ap.add_argument("--report", type=Path, default=Path("out/svdq_report.jsonl"))
    a = ap.parse_args()
    {"collect": collect, "quantize": quantize}[a.cmd](a)


if __name__ == "__main__":
    main()
