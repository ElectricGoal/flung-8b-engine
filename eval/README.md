# eval/ — FLUNG 8B accuracy / speed harness

`python eval/run_eval.py --backend {ref|cmd} --task {gsm8k|humaneval|mbpp|svamp} [--steps 32] [--seeds 1973,1974,1975]`

- **gsm8k**: first 200 of `openai/gsm8k` main/test; prompt = question + "Please reason step by step,
  and put your final answer within \boxed{}."; score = last `\boxed{}` number (else last number) == gold
  after `####` (numeric compare).
- **humaneval**: fixed subset = every 4th problem of `openai/openai_humaneval` (HumanEval/0, /4, …, 41
  problems); prompt asks for the full function in a ```python block; pass@1 by running
  `code + test + check(entry_point)` in a sandbox: `python -I`, empty env, temp cwd, rlimits
  (2 GB AS, 10 s CPU, 1 MB files, 64 procs), own session, no network namespace via `unshare -rn`
  when available, 10 s wall timeout.
- **mbpp**: first 200 of `google-research-datasets/mbpp` sanitized/test; the prompt shows the tests, scored by running them in the same sandbox.
- **svamp**: first 200 of `ChilleD/SVAMP` test; same prompt and scoring as gsm8k.
- 3 seeds, defaults stable_stop 4, temperature 0.3, top_p 0.9, max_new_tokens 1024.
- Output: `eval/results/<tag>.jsonl` (per sample) and a row in `eval/results/summary.jsonl`:
  `acc_per_seed`, `acc_mean`, `acc_sd`, `bar`, `nfe_per_block`, `tok_per_s` (reply tokens / generation
  wall time, prefill included), `peak_vram_gib`.

Bars (lab bf16, mean of 3 seeds): 64+ES GSM8K 87.9, HE 70.7; 32+ES GSM8K 88.5, HE 70.3.
Our HE number is on a 41-problem subset and our prompt format may differ from the lab's: compare
engine vs our own bf16 numbers first, the lab bar second. A 41-problem subset has ±7 pt sampling
noise per seed, GSM8K-200 about ±2.3 pt — gate on ≥ 3 seeds.

## Backends
- `ref`: the streamed bf16 reference in-process (`--quant '<spec json>'` applies a fake-quant config from
  `ref/configs.py`). ~1–2 s per forward: a GSM8K item is ~3 blocks × ~25 forwards ≈ 2 min, so only spot checks.
- `cmd`: the engine as a long-running process. **Contract**: started once with `--cmd "<argv>"`; reads one
  JSON request per stdin line, writes exactly one JSON response line per request to stdout (logs to stderr).

Request:
```json
{"id": "gsm8k/0@1973", "messages": [{"role": "user", "content": "..."}], "steps": 32, "stable_stop": 4,
 "seed": 1973, "max_new_tokens": 1024, "temperature": 0.3, "top_p": 0.9}
```
The engine renders `messages` with the official chat template (Qwen3 template, then delete
`"<think>\n\n</think>\n\n"`, see `generation_flung.render`).

Response:
```json
{"id": "gsm8k/0@1973", "text": "...", "n_tokens": 143, "nfe_per_block": 21.5, "seconds": 3.2}
```
`text` = decoded reply up to `<|im_end|>` with special tokens skipped, stripped; `nfe_per_block` = denoise
forwards / reply blocks (not counting clean passes), as `generation_flung.generate`. `seconds` optional.
Peak VRAM is measured by the harness from `nvidia-smi` for the engine's PID.

## Engine results (GPTQ v1, GPTQ v2, SVDQ and Orbit)
Four tasks, 64 steps, 8 seeds (1973-1980). Scores, paired comparisons and speed are in [RESULTS.md](../RESULTS.md#weight-versions).

| weights | tag, seeds 1973-1975 | tag, seeds 1976-1980 | HumanEval | GSM8K | MBPP | SVAMP |
|---|---|---|---|---|---|---|
| GPTQ v1 | `fast_gptq` (RTX 4060) | `l4_head_new` (L4) | 69.21 | 89.19 | 67.69 | 85.38 |
| GPTQ v2 | `l4_fast_gptq_v2` (L4) | `l4_5s_gptq_v2_new` (L4) | 66.46 | 88.88 | 66.88 | 85.81 |
| SVDQ | `fast_svdq` (RTX 4060) | `l4_5s_svdq_new` (L4) | 65.40 | 88.62 | 66.56 | 87.75 |
| Orbit (default) | `orbit` (RTX 4060) | `orbit` (RTX 4060) | 68.52 | 88.00 | 67.81 | 87.00 |
| original bf16 (official code, L4, 3 seeds) | `ref_bf16_l4` | | 68.90 | not run | not run | not run |
| lab bar 64+ES | | | 70.7 | 87.9 | | |

Reproduce: `python eval/engine_eval.py --bin build/flung_engine --engine out/flung8b_gptq_v2.eng --tag my_v2 --task mbpp --steps 64` (add `--he-all` for HumanEval), then
`python eval/compare.py --task mbpp l4_head_new l4_5s_gptq_v2_new l4_5s_svdq_new`.

Tags `v_*`, `orbit_mix_f`, `orbit_m8w_f` and `orbit_b_*` are the OrbitQuant candidates and their baselines ([ORBITQUANT.md](../ORBITQUANT.md)).
The other files in `results/` are replies of earlier builds and settings. Their tables are in the git history (46b5a20).

## HumanEval gap to the lab bar (2026-12-09)
A study of prompt, extraction and stop rule, done on the build of 2026-12-09 ("a8" below; 69.72 with the current extraction). HE-164 × seeds 1973-1975, s64, ES 4.
Runs: `eval/gap_queue.sh`; failure audit and extraction-only re-scoring: `python eval/he_audit.py <jsonl>`
(output in `results/he_audit.txt`).

**What the lab states** (model card README, generation_config.json, generation_flung.py, paper arXiv 2612.06003):
- Dataset: "HE" and "HE+" reported as separate columns (card table, paper Table 2), so HE is plain HumanEval. Problem count: not stated.
- Prompt format, system prompt, instruction wording: not stated. Chat use goes through `render()` (Qwen3 template, empty
  think block removed; generation_flung.py). Paper Table 2: "zero-shot open-ended generative benchmarks".
- Max new tokens: not stated for the eval. Default `max_new_tokens: 2048` (generation_config.json).
- Stop rule: "Decoding stops after the block that contains <|im_end|>" (generation_flung.py docstring).
- Sampler: "temperature 0.3, top-p 0.9" for all rows (card); 64 steps + ES n=4 / 32 + ES; SDE γ=5, linear grid,
  ω=1 for the distilled model (paper App. D, Table 6).
- Code extraction: not stated. Test timeout or sandbox: not stated.
- pass@1 method / samples: "mean of 3 seeds" (card), one sample per problem per seed implied but not stated. Seeds: not stated.

**Our harness vs that**: same render, same sampler settings, same stop rule, ES 4, 3 seeds. Differences: our
instruction prompt (theirs not stated); max_new 1024 vs default 2048 (no reply exceeded 504 tokens, and the budget
only shortens a block that reaches it, so outputs are identical); extraction (theirs not stated).
Engine sampler vs `generation_flung.py` (`sample_block`, `top_p_mask`, `generate`) checked by reading `src/engine.cu`
`sample_block`/`generate` and `src/sampler.cu`: same backtrack/arrival order, the RNG draw before an early stop, the ES
counter, the exclusive-mass top-p keep rule, prompt padding to the block grid. No difference found. The RNG stream
(Philox vs torch) differs by design.

**Failure audit, gptq a8 (= main build), 150 failures of 492**: 133 wrong logic (assert), 5 unpaired code fence
(HumanEval/64 ×3 open the reply without the opening fence and are also wrong logic; /156@1974 closes with `()`
and passes once the fence is handled; /5@1973 is garbled), 3 syntax errors from garbled tokens (`{...]`,
`range(1 1)`, a lost indent), 3 TypeError, 2 IndexError, 2 ValueError, 2 SyntaxError raised by `eval` inside
/160 (logic). 0 missing-import or missing-helper failures, 0 extra text inside the code block, 0 harness errors.
W8 (153 failures): 131 assert, 6 NameError from incoherent variable names (`lambda x: (t[0], …)`,
`[n for num in x …]`), 5 unpaired fence, 3 syntax, 5 IndexError, 3 ValueError. Roughly 5 (a8) to 12 (W8)
failures per 492 are token-level incoherence (parallel decoding), not harness.

| candidate cause | change (one per row) | HE mean | paired vs unchanged, pts [95% CI], sign p |
|---|---|---|---|
| unchanged | our prompt, legacy extraction | 69.51 | — |
| extraction: stray fence | drop an unpaired fence line (now `tasks.extract_code`) | 69.72 | +0.20 [0, 0.61] p=1.0 (1 reply) |
| extraction: helpers/imports | full prompt before the code | 69.51 | 0.00 (0 replies) |
| extraction: multi-block | join all fenced blocks | 69.51 | 0.00 (no multi-block replies) |
| prompt: bare stub | user message = HumanEval prompt only | 58.94 | −10.57 [−15.65, −5.49] p<0.001 |
| prompt: bare stub, fixed extraction | as above, re-indent stripped body + fence fix | 67.07 | +8.13 vs bare-stub legacy; still −2.65 vs our fixed 69.72 |
| prompt: EvalPlus instruction | EvalPlus chat instruction, no response prefix | 65.85 | −3.66 [−6.91, −0.61] p=0.10 (66.67 fixed) |
| max_new 2048 | not run: identical outputs by construction | 69.51 | 0 |
| sampler difference | none found in code | — | — |
Same extraction fix on saved rows: W8 68.90 → 69.11, gptq W4A16 68.09 → 68.70.

**Conclusion: partly explained, not closed.** Extraction accounts for 0.2 pt (a8, W8) to 0.6 pt (W4A16). No tested
prompt beats ours. The remaining gap is 1.0 pt (a8: 69.72 vs 70.7) and 1.6 pt (W8: 69.11). Seed-to-seed SD of one
run is 1.1-1.4 pt here, so the 3-seed mean has SE ≈ 0.7 and a difference of two 3-seed means has SE ≈ 1.0: the a8 gap
is within seed noise (one of our seeds, 70.73, is above the bar), and the W8 gap is about 1.6 SE. Not measured: the lab's
exact prompt and extraction (not published).

**Our own bf16 reference (2026-12-16)**: the original model with its official code, HE-164 × 3 seeds on an L4, gives 68.90 with the
current extraction. The engine (GPTQ v1) gives 68.90 on the same seeds (0.0 [−3.66, 3.46] p=1.0) and 69.21 over 8 seeds; with Orbit, the default, 68.09 (−0.81 [−4.67, 3.25] p=0.33) and 68.52.
bf16 is 1.8 pt under the bar in this harness, so the gap is not quantization. An earlier bf16 run scored 66.67, which is within noise of this one.
Details: [RESULTS.md](../RESULTS.md#humaneval-engine-vs-the-original-bf16-model); replies: `results/ref_bf16_l4_humaneval_s64.jsonl`; script: `bf16_humaneval.py`.

## Recall in long prompts (2026-12-18)

`python eval/recall.py --engine out/flung8b.eng --tag orbit --kv-fp8` hides a passphrase in 2k to 8k tokens of filler, 20 prompts per cell;
`--gsm8k 100` puts the filler in front of GSM8K problems; `--summarize` prints every `results/recall_*.jsonl`.
`bf16_recall.py` runs the same prompts on the original model. Tags: `bf16`, `gptq`, `svdq`, `orbit` (fp8 KV), `*_fp16` (fp16 KV), `*_gsm8k`,
`bf16_w4` (official code with GPTQ v1 weights), `d_*` (GPTQ v1 at 4k start: older builds, `--no-a8`, fp16 KV, GPTQ v2).
Table: [RESULTS.md](../RESULTS.md#recall-in-long-prompts).

## GGUF files in llama.cpp
`eval/gguf_eval.py` gives the same exams to a GGUF file served by `llama-flung-server` (the llama.cpp patch of
[Luro-FLUNG-8B-Heretic-GGUF](https://huggingface.co/therealluro/Luro-FLUNG-8B-Heretic-GGUF)): same items, prompts, seeds and grading, rows in the same format (`engine_<tag>_<task>_s64.jsonl`).
Results are in [RESULTS.md](../RESULTS.md#compared-with-gguf-files-in-llamacpp).

```sh
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout 0a06981 && git apply ../llama.cpp-flung.patch
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF
cmake --build build --target llama-flung-cli llama-flung-server && cd ..
python eval/gguf_eval.py --server llama.cpp/build/bin/llama-flung-server --model gguf/luro-flung-8b-IQ4_XS.gguf \
  --tag luro_IQ4_XS --task humaneval --he-all --server-args "-ngl 99"
python eval/gguf/report.py cmp_orbit luro_IQ4_XS luro_Q4_K_M luro_Q3_K_M   # paired comparison, speed, time per reply
python eval/gguf/cli_stats.py 30 IQ4_XS Q4_K_M Q3_K_M                      # forwards per block, ms per forward
```

- `eval/gguf/run.sh` is the run behind the table (engine and GGUF files in turn, one seed at a time); `run.log` and `cli.log` are its output.
- Tags: `cmp_orbit` = the default engine file in that run (its replies equal those of tag `orbit`), `luro_<quant>` = the GGUF files.
- `-DLLAMA_OPENSSL=OFF` only because the laptop's OpenSSL did not link; the server listens on localhost.
- Time per reply is the wall time of the HTTP request for GGUF rows and prefill + decode for engine rows.
