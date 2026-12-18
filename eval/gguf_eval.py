"""The same exams as engine_eval.py for a GGUF file served by llama.cpp's `llama-flung-server`
(the FLUNG patch of therealluro/Luro-FLUNG-8B-Heretic-GGUF). Same items, prompts, seeds and grading;
rows go to eval/results/engine_<tag>_<task>_s<steps>.jsonl, so compare.py reads them like engine rows.

  python eval/gguf_eval.py --server llama.cpp/build/bin/llama-flung-server --model x.gguf --tag luro_iq4xs --task gsm8k
  python eval/gguf_eval.py ... --task humaneval --he-all

tok_s = reply tokens / wall time of the request (prompt included), as engine_eval counts it."""
import argparse
import json
import re
import subprocess
import time
import urllib.request
from pathlib import Path

from tasks import TASKS, load_humaneval

HERE = Path(__file__).resolve().parent
LOG = re.compile(r"\[prompt (\d+) tokens, reply (\d+) tokens, (\d+) blocks, ([\d.]+) s")


def vram_mb(pid):
    q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=10).stdout
    return max([int(l.split(",")[1]) for l in q.splitlines() if int(l.split(",")[0]) == pid], default=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--task", choices=list(TASKS), required=True)
    ap.add_argument("--he-all", action="store_true")
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--stable-stop", type=int, default=4)
    ap.add_argument("--seeds", default="1973,1974,1975")
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--port", type=int, default=8177)
    ap.add_argument("--server-args", default="")
    a = ap.parse_args()
    items = load_humaneval(n=164, stride=1, style="ours") if (a.task == "humaneval" and a.he_all) else TASKS[a.task][0]()
    items = items[: a.limit] if a.limit else items
    path = HERE / "results" / f"engine_{a.tag}_{a.task}_s{a.steps}.jsonl"
    done = {json.loads(l)["id"] for l in path.read_text().splitlines()} if path.exists() else set()
    log_path = path.with_suffix(".server.log")
    cmd = [a.server, "-m", a.model, "--port", str(a.port), "--steps", str(a.steps), "--stable-stop", str(a.stable_stop),
           "-c", str(a.ctx), "-v"] + a.server_args.split()
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=log_path.open("a"))
    log = log_path.open()
    url = f"http://127.0.0.1:{a.port}"
    try:
        for _ in range(600):  # model load
            try:
                urllib.request.urlopen(url + "/health", timeout=2).read()
                break
            except OSError:
                if p.poll() is not None:
                    raise SystemExit(f"server exited, see {log_path}")
                time.sleep(1)
        else:
            raise SystemExit("server did not come up")
        gpu = re.findall(r"GPU: .*", log.read())
        print("server up;", gpu[-1] if gpu else "no GPU line", flush=True)
        with path.open("a") as f:
            for seed in map(int, a.seeds.split(",")):
                for it in items:
                    rid = f"{it['id']}@{seed}"
                    if rid in done:
                        continue
                    body = json.dumps({"messages": it["messages"], "seed": seed, "max_tokens": a.max_new}).encode()
                    req = urllib.request.Request(url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
                    t0 = time.time()
                    r = json.loads(urllib.request.urlopen(req, timeout=1800).read())
                    wall = time.time() - t0
                    text = r["choices"][0]["message"]["content"].strip()
                    n = r["usage"]["completion_tokens"]
                    m = LOG.findall(log.read())
                    ok = TASKS[a.task][1](it, text)
                    row = {"id": rid, "task": a.task, "seed": seed, "steps": a.steps, "engine": a.model, "bin": a.server,
                           "engine_args": a.server_args, "gpu": gpu[-1] if gpu else None, "time": time.time(),
                           "correct": bool(ok), "text": text, "reply_tokens": n, "n_tokens": n,
                           "hit_max_new": r["choices"][0]["finish_reason"] == "length", "wall_s": wall, "tok_s": n / wall,
                           "blocks": int(m[-1][2]) if m else None, "server_s": float(m[-1][3]) if m else None,
                           "peak_vram_mb": vram_mb(p.pid)}
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    print(f"{rid}: {'OK ' if ok else 'BAD'} {n} tok {wall:.1f}s {n / wall:.1f} tok/s", flush=True)
    finally:
        p.terminate()
        p.wait(timeout=60)
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    for s in sorted({r["seed"] for r in rows}):
        sub = [r for r in rows if r["seed"] == s]
        print(f"EXAM {a.tag} {a.task} seed {s}: {sum(r['correct'] for r in sub)}/{len(sub)} "
              f"tok/s={sum(r['n_tokens'] for r in sub) / sum(r['wall_s'] for r in sub):.1f} peak={max(r['peak_vram_mb'] for r in sub)} MB")


if __name__ == "__main__":
    main()
