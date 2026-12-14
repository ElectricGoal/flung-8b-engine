# flung_infer_engine

A small C++/CUDA inference engine for [FLUNG 8B](https://huggingface.co/black-forest-labs/flung-8b), a semi-autoregressive flow language model. It shrinks the 18 GB bf16 checkpoint to a 4.61 GB engine file and runs it on a laptop with an NVIDIA RTX 4060 (8 GB VRAM) and 16 GB of RAM. There is no PyTorch at inference; Python is only used for the offline converter and the tokenizer front end.

Project site (visual explainer): <https://electricgoal.github.io/flung_infer_engine/>

Ready-to-use engine files (no conversion needed): <https://huggingface.co/ElectricGoal/flung-8b-engine>, see [Quick start](#quick-start).

## Headline numbers

NVIDIA RTX 4060 (8 GB VRAM), 16 GB RAM, 64 steps, 3 seeds, default W4A8 engine. Full tables are in [RESULTS.md](RESULTS.md) and [eval/README.md](eval/README.md).

| | Engine | Lab bf16 |
|---|---|---|
| GSM8K (200 problems) | 88.7 | 87.9 |
| HumanEval (164 problems) | 69.5 | 70.7 |
| Speed, GSM8K / HumanEval prompts | 104 / 148 tok/s | n/a |
| Peak VRAM during eval | 6978 MB | does not fit in 8 GB |
| Context | ~4.7k tokens (fp16 KV), ~9.8k (`--kv-fp8`) | n/a |
| Reliable recall | ~4k tokens | ~4k tokens (same failures) |

The context figures are interpolated under a 7.3 GB budget, not measured. Longer prompts fit, but past ~4k tokens the model itself stops using early text well: a fact hidden near the start of an 8k prompt is missed, while one near the end is found. The original bf16 model fails the same prompts, so this is a model limit, not the quantization (details in [RESULTS.md](RESULTS.md#recall-quality-past-4k-tokens)). tok/s varies a lot per prompt; see [RESULTS.md](RESULTS.md).

I also ran the original bf16 model through my own HumanEval setup (same prompts, scorer and 3 seeds). It scores 66.7, and the engine scores 69.7 with the same scorer. The difference is within noise, so I see no measurable quality loss from the 4-bit weights ([details](RESULTS.md#humaneval-engine-vs-the-original-bf16-model)).

## Requirements

- NVIDIA GPU with sm_89 (built and measured only on an NVIDIA RTX 4060 with 8 GB VRAM, 16 GB RAM), nvcc 13.5, CMake, Ninja.
- Python with `torch`, `numpy`, `safetensors`, `tokenizers` and `jinja2` for the converter and `tools/flung`. Versions I used are pinned under [Pinned versions](#pinned-versions).
- Disk: 4.6 GB for the engine file, plus 18 GB for the original bf16 model if you convert it yourself (Option B).
- RAM: converting (Option B) peaks at about 7.4 GB, so 16 GB is enough.

## Quick start

Three steps: build the engine, get an engine file, run it.

### Step 1. Build the engine

```sh
cmake -S . -B build -G Ninja && ninja -C build
```

### Step 2. Get the engine file

You need `out/flung8b.eng` (the quantized model) and the tokenizer in `models/flung-8b/`. Pick **one** option.

**Option A: download it (recommended, about 4.6 GB, no conversion)**

```sh
hf download ElectricGoal/flung-8b-engine flung8b_gptq.eng --local-dir out
mv out/flung8b_gptq.eng out/flung8b.eng
hf download ElectricGoal/flung-8b-engine tokenizer.json tokenizer_config.json --local-dir models/flung-8b
```

**Option B: convert it yourself from the original model (18 GB download, then 5-10 min)**

```sh
# download the original bf16 model (CC BY-NC 4.0) into models/flung-8b
hf download black-forest-labs/flung-8b --local-dir models/flung-8b

# convert it to the engine file, then check the result
python tools/convert.py models/flung-8b out/flung8b.eng --gptq golden/quant/gptq   # omit --gptq for RTN
python tools/check_convert.py models/flung-8b out/flung8b.eng
```

For Option B: `golden/quant/gptq/` (the GPTQ weights) is not in the repo because of its size. Without `--gptq` the converter uses plain round-to-nearest W4, which is lower quality (see [RESULTS.md](RESULTS.md)). Option A already uses GPTQ.

### Step 3. Run

```sh
python tools/flung "What is the capital of France?"
python tools/flung "..." --steps 32 --kv-fp8      # faster, longer context
```

`tools/flung` prints the reply and a stats line (tok/s, forwards per block, ms per forward, peak VRAM). Flags it does not know are passed to the engine.

| Flag | Default | Effect |
|---|---|---|
| `--steps N` | 64 | Denoising steps per block. 32 is faster at similar quality per the lab. |
| `--seed N` | 1973 | RNG seed. |
| `--max-new N` | 2048 | Maximum new tokens. |
| `--ctx N` | 4096 | Context length to allocate. |
| `--kv-fp8` | off | fp8 KV cache: halves KV memory, so ~9.8k context instead of ~4.7k. |
| `--no-a8` (alias `--a16`) | W4A8 on | Use fp16 activations instead of int8. `--a8` is accepted and does nothing. |
| `--acc32` | fp16 accumulate | fp32 accumulation in the GEMMs (slower). |

The raw engine takes more options (`--stable-stop`, `--temperature`, `--top-p`, `--end-id`, ...), see `src/main.cpp`:

```sh
build/flung_engine out/flung8b.eng [--steps 64|32] [--seed N] [--max-new N] [--ctx N] \
    [--acc32] [--kv-fp8] [--no-a8] < ids.txt   # one prompt of token ids per line, one JSON result per line
```

**Remote build.** If the GPU box is a different machine, `FLUNG_HOST=user@host ./sync.sh 'ninja -C build'` rsyncs the repo (without models, golden, eval, venvs) and runs the command there. `FLUNG_REMOTE_PATH` optionally sets the remote `PATH`.

## How it works

- **4-bit trunk.** Trunk weights are W4 with group size 128 (GPTQ), the head and input projection are W8. This is what takes 18 GB down to 4.61 GB.
- **Int8 activations (W4A8).** qkv, proj and mlp0 run per-token int8 activations on int8 tensor cores; mlp2 stays fp16 because of outlier channels. About 1.4x the throughput at equal quality.
- **Precomputed modulation.** The time-conditioning tables are computed once per (steps, step) at conversion time and stored in the engine file.
- **Pre-normalized fp16 embedding**, stored in the file.
- **fp8 KV cache** (optional) to stretch context, since the KV cache is what limits it on 8 GB.
- **CUDA graphs** for the forward pass, and a sampler on the GPU (Philox noise, SDE backtrack, sparse top-p clean estimate with dense fallback).

Details and diagrams are on the [project site](https://electricgoal.github.io/flung_infer_engine/); design notes are in [PLAN.md](PLAN.md) and [SAMPLER_NOTES.md](SAMPLER_NOTES.md).

## Repository layout

| Path | Contents |
|---|---|
| `src/` | Kernels (`gemm.cu`, `gemm_a8.cu`, `attn.cu`, `ops.cu`, `sampler.cu`), Ops (`flung_ops.*`), the FLUNG model and sampler loop (`engine.cu`), the engine-file loader (`weights.*`), `main.cpp` (`flung_engine`) |
| `src/rt/` | Model-agnostic runtime: Op registry, init forward, graph regions, side streams, trace (see below) |
| `tools/` | `convert.py` (checkpoint -> engine file), `check_convert.py`, `flung` (chat CLI) |
| `tests/` | GEMM unit test, kernel parity, golden replay, benchmarks and profiling helpers |
| `eval/` | GSM8K / HumanEval harness and recorded results, see [eval/README.md](eval/README.md) |
| `ref/` | Python bf16 reference, quantization study and recipe generators |
| `golden/` | Recorded bf16 reference runs (noise, per-step and per-layer dumps) and quantization data |
| `recipes/` | Mixed-precision recipes |
| `docs/` | Source of the project site (GitHub Pages) |
| `sync.sh` | Remote build helper (see above) |

## Engine structure

The engine follows the design of [WeaveLayer](https://arxiv.org/abs/2612.03253) (sections 3.3 to 3.5), with the same kernels and bit-identical output to the previous hand-wired engine:

- **The code is the IR.** `Engine::trunk` in `src/engine.cu` is FLUNG written as a flat sequence of `rt.op<T>(id, params...)(inputs...)` calls. Each Op in `src/flung_ops.h` wraps one kernel. It takes its parameters once and its tensors on every call, and it allocates its own output by name.
- **Init by one forward.** The constructor runs every Op once, eagerly, at the largest block (128 rows) on dummy inputs. That builds the Ops and their buffers, creates the side stream and (with `FLUNG_AUTOTUNE=1`) autotunes split-K for each GEMM shape. `freeze()` then zeroes all state and fixes every address.
- **Region markers.** `region_begin/region_end` wrap the trunk in two CUDA graphs, `clean` and `denoise`. Each is captured on first use and replayed after that. `fork/fork_end/wait` draws the arrival noise on a side stream while the forward runs.
- **Trace.** `FLUNG_TRACE=file` writes the dataflow graph recorded on the init forward, one line per Op call (`l0.qkv  LinearW4A8  in=[act]  out=[c]`).

Split-K autotuning reorders the fp32 sums, so it is off by default to keep output identical to the recorded evals.

## Testing and evaluation

```sh
python tests/make_gemm_case.py out/g4.bin 3584 3584 4 && build/test_gemm out/g4.bin 4 1   # GEMM unit test
FLUNG_DUMP=out/dump.bin build/flung_engine out/flung8b.eng --max-new 1 < ids.txt          # per-layer dump
python tests/parity_layers.py models/flung-8b out/flung8b.eng out/dump.bin "$(cat ids.txt)" # parity vs fp32 CPU reference
tests/replay_golden.sh natalia_s64          # replay vs golden/<run> (teacher-forced + free)
tests/a8_gemm_check.sh                      # W4A8 GEMM vs reference + speed
tests/long_context.sh 150 [--no-a8|--kv-fp8]  # needle in a ~3.8k-token prompt
FLUNG_PROFILE=1 build/flung_engine out/flung8b.eng < ids.txt                              # per-op ms per forward
FLUNG_TRACE=out/trace.txt build/flung_engine out/flung8b.eng --max-new 1 < ids.txt   # op graph of the init forward
FLUNG_AUTOTUNE=1 build/flung_engine out/flung8b.eng < ids.txt                             # split-K picked per GEMM shape
```

Test scripts pass extra args to `flung_engine`, so they run W4A8 unless given `--no-a8`. The task evals (GSM8K, HumanEval, 3 seeds, paired comparisons) are documented in [eval/README.md](eval/README.md); results are in [RESULTS.md](RESULTS.md).

## Limitations

- Built and measured on one GPU (NVIDIA RTX 4060, 8 GB VRAM, sm_89, in a laptop with 16 GB RAM) with nvcc 13.5. Nothing else is tested.
- HumanEval is about 1 pt under the lab number for W4A8. The original bf16 model is also under it in my setup (66.7 vs 70.7), so quantization does not explain the gap. The lab's exact prompt and extraction are not published, so I could not close it.
- W4 free-run trajectories diverge from bf16 earlier than a W8 trunk does, and throughput swings with when the stable-stop rule fires.
- Some HumanEval failures are garbled code (for example `range(1 1)`). The original bf16 model does this too.

## Pinned versions

nvcc 13.5 (CUDA UMD 13.5, driver 620.85.02), torch 2.15.0+cu132, tokenizers 0.23.3, jinja2 3.1.6 (Python 3.14), model sha256 `44328d16...a43e`, default seed 1973.

## License and attribution

- Model weights: FLUNG 8B by Black Forest Labs, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). They are not redistributed in this repo; the converted engine files on [Hugging Face](https://huggingface.co/ElectricGoal/flung-8b-engine) are shared under the same license, non-commercial only.
- Tokenizer: Qwen3's, Apache 2.0.
- Paper: Abdessaied et al., *Towards Training Your Language Flow Model from Scratch*, 2026, arXiv:2612.06003.
