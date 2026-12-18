#!/usr/bin/env bash
# Finalist b_a4t2: the three seeds the agents used, and the two recall cells they used.
set -u
R=/home/toxu/Workspace/orbit; M=$R/mgr
export PATH=/home/toxu/Workspace/flung_infer_engine/.venv/bin:/home/toxu/Workspace/relay/toolchain/env/bin:/usr/local/bin:/usr/bin
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1
exec 9< $R/gpu.lock; flock 9
cd $R/b/repo; f=flung8b_orbit_a4t2.eng; n=b_a4t2; e=$(readlink -f out/$f)
for cell in 4000:start 6000:middle; do
  python eval/recall.py --bin build_v/flung_engine --engine out/$f --tag v_$n --kv-fp8 --sizes ${cell%:*} --places ${cell#*:} > $M/recall_${n}_${cell/:/_}.log 2>&1 || echo "RECALL FAILED $cell"
  echo "$(date +%T) RECALL $n $cell exact=$(python3 -c "
import json; print(sum(r['grade']=='exact' for r in map(json.loads,open('eval/results/recall_v_$n.jsonl')) if r['size']==${cell%:*} and r['place']=='${cell#*:}'))")"
done
for t in gsm8k humaneval; do he=; [ $t = humaneval ] && he=--he-all
  python eval/engine_eval.py --bin build_v/flung_engine --engine $e --tag v_$n --task $t $he --steps 64 --seeds 1973,1974,1975 > $M/exam2_${n}_$t.log 2>&1 || echo "EXAM FAILED $t"
  python3 - $t <<'P'
import json,sys,collections
t=sys.argv[1]; c=collections.Counter(); k=collections.Counter()
for r in map(json.loads,open(f"eval/results/engine_v_b_a4t2_{t}_s64.jsonl")): c[r["seed"]]+=r["correct"]; k[r["seed"]]+=1
print("EXAM b_a4t2",t,dict(sorted(c.items())),dict(sorted(k.items())))
P
done
echo "$(date +%T) ALL DONE"
