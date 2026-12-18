#!/usr/bin/env bash
# Numbers the docs need for Orbit as the default: warm alternating speed, VRAM per context, full recall grid, GSM8K behind filler.
set -u
R=/home/toxu/Workspace/orbit; S=/home/toxu/Workspace/flung_infer_engine
export PATH=$S/.venv/bin:/home/toxu/Workspace/relay/toolchain/env/bin:/usr/local/bin:/usr/bin HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1
until grep -q "ALL DONE" $R/logs/exams.log; do sleep 30; done
cd $R/final/repo; ln -sfn $S/out/flung8b.eng out/flung8b_gptq.eng
run1() { build/flung_engine "$@" < out/gsm8k0_s64/ids.txt 2>/dev/null | python3 -c "import json,sys; r=json.loads(sys.stdin.read()); print('%.2f %d %d' % (r['ms_per_forward'], r['peak_vram_mb'], r['n_tokens']))" 2>/dev/null || echo FAIL; }
echo "$(date +%T) == speed: stop rule off, fp8 KV, 21 alternating runs on a warm GPU"
for r in $(seq 21); do for f in gptq svdq orbit; do echo "SPEED $f $r $(run1 out/flung8b_$f.eng --steps 64 --seed 1973 --stable-stop 0 --kv-fp8)"; done; done
echo "$(date +%T) == peak VRAM per context, one gsm8k0 reply"
for c in 2048 4096 4608 5120; do echo "VRAM orbit fp16 ctx $c $(run1 out/flung8b_orbit.eng --steps 64 --seed 1973 --ctx $c)"; done
for c in 4096 6144 8192 9216 10240 11264; do echo "VRAM orbit fp8 ctx $c $(run1 out/flung8b_orbit.eng --steps 64 --seed 1973 --kv-fp8 --ctx $c)"; done
echo "$(date +%T) == long_context"; tests/long_context.sh 150 --engine out/flung8b_orbit.eng --kv-fp8 2>&1 | tail -2
tests/long_context.sh 150 --engine out/flung8b_orbit.eng 2>&1 | tail -2
echo "$(date +%T) == recall, remaining 18 cells"
[ -f eval/results/recall_orbit.jsonl ] || cp eval/results/recall_v_b_a4t2.jsonl eval/results/recall_orbit.jsonl
rc() { python eval/recall.py --bin build/flung_engine --engine out/flung8b_orbit.eng --tag orbit --kv-fp8 --sizes $1 --places $2 > $R/logs/recall8_$1.log 2>&1 || echo "RECALL FAILED $1 $2"; echo "$(date +%T) recall $1 $2 done"; }
rc 2000,3000 start,middle,end,multi; rc 4000 middle,end; rc 5000 end,multi; rc 6000 start,end,multi; rc 8000 start,end,multi
python3 - <<'P'
import json,collections
c=collections.Counter(); n=collections.Counter(); v=collections.defaultdict(int)
for r in map(json.loads,open("eval/results/recall_orbit.jsonl")): c[r["size"],r["place"]]+=r["grade"]=="exact"; n[r["size"],r["place"]]+=1; v[r["size"]]=max(v[r["size"]],r["peak_vram_mb"])
for s in sorted({k[0] for k in c}): print("RECALL",s,*[f"{p}={c[s,p]}/{n[s,p]}" for p in ("start","middle","end","multi")],"peak",v[s])
P
echo "$(date +%T) == GSM8K behind filler"
python eval/recall.py --bin build/flung_engine --engine out/flung8b_orbit.eng --tag orbit_gsm8k --kv-fp8 --gsm8k 100 --sizes 0,4000,8000 > $R/logs/recall8_gsm8k.log 2>&1 || echo "RECALL FAILED gsm8k"
python3 - <<'P'
import json,collections
c=collections.Counter(); v=collections.defaultdict(int)
for r in map(json.loads,open("eval/results/recall_orbit_gsm8k.jsonl")): c[r["size"]]+=r["grade"]=="right"; v[r["size"]]=max(v[r["size"]],r["peak_vram_mb"])
print("FILLER",dict(sorted(c.items())),dict(sorted(v.items())))
P
echo "$(date +%T) ALL DONE"
