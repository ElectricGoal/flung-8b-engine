"""Forwards per block and time per forward of the GGUF files, from llama-flung-cli -v on the first N GSM8K questions.
Run from the repo root: python eval/gguf/cli_stats.py 30 IQ4_XS Q4_K_M Q3_K_M (W = folder with llama.cpp/ and gguf/)."""
import re, subprocess, sys
sys.path.insert(0, "eval")
from tasks import load_gsm8k
W = "/home/toxu/Workspace/luro_cmp"
pat = re.compile(r"\[(\d+) tokens, (\d+) blocks, ([\d.]+) forwards/block, ([\d.]+) s, [\d.]+ tok/s; forwards ([\d.]+) s, sampler ([\d.]+) s\]")
items = load_gsm8k()[: int(sys.argv[1])]
for q in sys.argv[2:]:
    tok = blk = fwd = sec = dec = host = 0.0
    for it in items:
        out = subprocess.run([f"{W}/llama.cpp/build/bin/llama-flung-cli", "-m", f"{W}/gguf/luro-flung-8b-{q}.gguf", "-ngl", "99", "-n", "1024",
                              "--seed", "1973", "-v", "-p", it["messages"][-1]["content"]], capture_output=True, text=True, timeout=600).stderr
        m = pat.findall(out)
        assert len(m) == 1, out[-500:]
        t, b, fpb, s, d, h = map(float, m[0])
        tok += t; blk += b; fwd += fpb * b; sec += s; dec += d; host += h
    print(f"CLI {q}: {len(items)} replies, {fwd / blk:.1f} forwards/block, {1e3 * dec / fwd:.1f} ms per denoise forward "
          f"(forward time {dec:.1f} s of {sec:.1f} s, sampler {host:.1f} s), {tok / sec:.1f} tok/s", flush=True)
