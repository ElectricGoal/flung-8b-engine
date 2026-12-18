#!/usr/bin/env bash
# Orbit, 8 seeds on all four exams (tag orbit). GSM8K and HumanEval rows of seeds 1973-1977 are the verified v_b_a4t2 rows.
set -u
R=/home/toxu/Workspace/orbit; S=/home/toxu/Workspace/flung_infer_engine
export PATH=$S/.venv/bin:/home/toxu/Workspace/relay/toolchain/env/bin:/usr/local/bin:/usr/bin HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1
cd $R/final/repo; e=$(readlink -f out/flung8b_orbit.eng)
for t in gsm8k humaneval; do [ -f eval/results/engine_orbit_${t}_s64.jsonl ] || cp eval/results/engine_v_b_a4t2_${t}_s64.jsonl eval/results/engine_orbit_${t}_s64.jsonl; done
for t in gsm8k humaneval mbpp svamp; do he=; [ $t = humaneval ] && he=--he-all
  python eval/engine_eval.py --bin build/flung_engine --engine $e --tag orbit --task $t $he --steps 64 --seeds 1973,1974,1975,1976,1977,1978,1979,1980 > $R/logs/exam8_$t.log 2>&1 || echo "EXAM FAILED $t"
  python3 - $t <<'P'
import json,sys,collections
t=sys.argv[1]; c=collections.Counter(); k=collections.Counter()
for r in map(json.loads,open(f"eval/results/engine_orbit_{t}_s64.jsonl")): c[r["seed"]]+=r["correct"]; k[r["seed"]]+=1
print("EXAM",t,dict(sorted(c.items())),"n per seed",sorted(set(k.values())),"total %.2f%%"%(100*sum(c.values())/sum(k.values())))
P
done
echo "$(date +%T) ALL DONE"
