#!/usr/bin/env bash
# Manager phase 2: long confirmation of B's candidates, all with B's final binary.
set -u
W=/home/toxu/Workspace; B=$W/soloq/b; M=$W/soloq/mgr
export PATH=$B/.venv/bin:$W/relay/toolchain/env/bin:/usr/local/bin:/usr/bin HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1
cd $B; S8=1973,1974,1975,1976,1977,1978,1979,1980
echo "$(date +%T) == shipped files on B's binary (published: orbit 0.9300, gptq 0.953, svdq 0.934)"
for e in flung8b_orbit flung8b flung8b_svdq; do echo "REGR $e $(tests/forced_all.sh out/$e.eng | tail -1)"; done
ex() { tag=$1; eng=$2; t=$3; seeds=$4; shift 4; he=; [ $t = humaneval ] && he=--he-all
  python eval/engine_eval.py --bin build/flung_engine --engine $B/out/$eng --tag $tag --task $t $he --steps 64 --seeds $seeds "$@" > $M/exam_${tag}_$t.log 2>&1 || echo "EXAM FAILED $tag $t"
  python3 - $tag $t <<'P'
import json,sys,collections
tag,t=sys.argv[1:]; c=collections.Counter(); k=collections.Counter()
for r in map(json.loads,open(f"eval/results/engine_{tag}_{t}_s64.jsonl")): c[r["seed"]]+=r["correct"]; k[r["seed"]]+=1
print("EXAM",tag,t,dict(sorted(c.items())),"n per seed",sorted(set(k.values())),"total %.2f%%"%(100*sum(c.values())/sum(k.values())),flush=True)
P
}
for t in gsm8k humaneval; do ex soloq flung8b_soloq.eng $t $S8; done; echo "$(date +%T) B 8 seeds done"
for t in gsm8k humaneval; do ex soloq_w8 flung8b_soloq_w8.eng $t $S8; done; echo "$(date +%T) BW8 8 seeds done"
for t in gsm8k humaneval; do ex soloq_kvi4 flung8b_soloq.eng $t 1973,1974,1975 --engine-args=--kv-int4; done; echo "$(date +%T) B kv-int4 done"
for t in mbpp svamp; do ex soloq flung8b_soloq.eng $t $S8; done; echo "$(date +%T) B mbpp svamp done"
echo "$(date +%T) == recall on new prompts (offset 100), 20 per cell"
rc() { tag=$1; eng=$2; shift 2
  python $M/recall_new.py 100 --bin build/flung_engine --engine out/$eng --tag $tag "$@" --sizes 4000 --places start > $M/recall_$tag.log 2>&1 || echo "RECALL FAILED $tag"
  python $M/recall_new.py 100 --bin build/flung_engine --engine out/$eng --tag $tag "$@" --sizes 6000,8000 --places middle >> $M/recall_$tag.log 2>&1 || echo "RECALL FAILED $tag"
  python3 - $tag <<'P'
import json,sys,collections
c=collections.Counter(); n=collections.Counter()
for r in map(json.loads,open(f"eval/results/recall_{sys.argv[1]}.jsonl")): c[r["size"],r["place"]]+=r["grade"]=="exact"; n[r["size"],r["place"]]+=1
print("RECALL",sys.argv[1],*[f"{s} {p}={c[s,p]}/{n[s,p]}" for s,p in sorted(c)],"total",sum(c.values()),flush=True)
P
}
rc m_orbit_fp8 flung8b_orbit.eng --kv-fp8; rc m_soloq_fp8 flung8b_soloq.eng --kv-fp8; rc m_soloq_kv4 flung8b_soloq.eng --kv-int4; rc m_w8_fp8 flung8b_soloq_w8.eng --kv-fp8
echo "$(date +%T) ALL DONE"
