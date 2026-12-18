#!/usr/bin/env bash
# Manager's check of the three agents' engine files: fresh builds, agreement, speed, exams on fresh seeds, recall.
set -u
R=/home/toxu/Workspace/orbit; M=$R/mgr
export PATH=/home/toxu/Workspace/flung_infer_engine/.venv/bin:/home/toxu/Workspace/relay/toolchain/env/bin:/usr/local/bin:/usr/bin
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1
# name:agent:engine file
C="svdq:b:flung8b_svdq.eng gptq:b:flung8b_gptq.eng b_mix:b:flung8b_orbit_mix.eng b_a4t2:b:flung8b_orbit_a4t2.eng b_m8w:b:flung8b_orbit_m8w.eng a_h128:a:flung8b_orbit.eng c_rtn:c:flung8b_orbit_rtn_a4.eng"
say() { echo "$(date +%T) $*"; }
exec 9< $R/gpu.lock; flock 9
say "== builds from the committed source"
for i in a b c; do
  cd $R/$i/repo; say "$i $(git log --oneline -1 | cut -c1-60) modified-tracked=$(git status --short | grep -vc '^??')"
  cmake -S . -B build_v -G Ninja -DCMAKE_BUILD_TYPE=Release > build_v.log 2>&1 && ninja -C build_v -j10 >> build_v.log 2>&1 || { say "BUILD FAILED $i"; exit 1; }
  sha256sum build/flung_engine build_v/flung_engine | cut -c1-16,65- | tr '\n' ' '; echo
done
say "== teacher-forced agreement, 8 golden runs"
for c in $C; do IFS=: read n i f <<< "$c"; cd $R/$i/repo; sum=0; cnt=0; line=
  for run in gsm8k0_s32 gsm8k0_s64 humaneval0_s32 humaneval0_s64 chat0_s32 chat0_s64 natalia_s32 natalia_s64; do
    o=out/$run; [ -f $o/force.raw ] || python tools/golden_to_raw.py golden/$run $o > /dev/null
    read steps maxnew k < <(python3 -c "import json;m=json.load(open('$o/meta.json'));g=json.load(open('golden/$run/manifest.json'));print(m['steps'],m['max_new'],len(g['steps']))")
    build_v/flung_engine out/$f --steps $steps --max-new $maxnew --force $o/force.raw --step-dump $M/sf_$n.bin < $o/ids.txt > /dev/null 2>&1
    a=$(python tests/compare_golden.py steps golden/$run $M/sf_$n.bin 2>/dev/null | grep -m1 "mean argmax" | sed 's/mean argmax agreement \([0-9.]*\);.*/\1/')
    line="$line $run=$a"; sum=$(python3 -c "print($sum + $k * ${a:-0})"); cnt=$((cnt + k))
  done
  say "AGREE $n $(python3 -c "print('%.4f' % ($sum / $cnt))") ($cnt steps)$line"; rm -f $M/sf_$n.bin
done
say "== speed: 64 forwards per block, stop rule off, fp8 KV, 3 alternating rounds; then peak VRAM with defaults"
for r in 1 2 3; do for c in $C; do IFS=: read n i f <<< "$c"; cd $R/$i/repo
  build_v/flung_engine out/$f --steps 64 --seed 1973 --stable-stop 0 --kv-fp8 --max-new 128 < out/gsm8k0_s64/ids.txt 2>/dev/null |
    python3 -c "import json,sys; r=json.loads(sys.stdin.read()); print('SPEED $n round $r ms_per_forward %.2f tok_s %.1f peak %d' % (r['ms_per_forward'], r['tok_s'], r['peak_vram_mb']))"
done; done
for c in $C; do IFS=: read n i f <<< "$c"; cd $R/$i/repo
  build_v/flung_engine out/$f --steps 64 --seed 1973 --max-new 128 < out/gsm8k0_s64/ids.txt 2>/dev/null |
    python3 -c "import json,sys; r=json.loads(sys.stdin.read()); print('VRAM $n default ctx peak %d MB, file %d bytes' % (r['peak_vram_mb'], $(stat -L -c %s out/$f)))"
done
exams() { # seed
  for c in $C; do IFS=: read n i f <<< "$c"; cd $R/$i/repo; e=$(readlink -f out/$f)
    for t in gsm8k humaneval; do he=; [ $t = humaneval ] && he=--he-all
      python eval/engine_eval.py --bin build_v/flung_engine --engine $e --tag v_$n --task $t $he --steps 64 --seeds $1 > $M/exam_${n}_${t}_$1.log 2>&1 || say "EXAM FAILED $n $t $1"
      python3 - $n $t $1 <<'P'
import json,sys
n,t,s=sys.argv[1:]; rows=[r for r in map(json.loads,open(f"eval/results/engine_v_{n}_{t}_s64.jsonl")) if r["seed"]==int(s)]
fwd=sum(r["decode_ms"]/r["ms_per_forward"] for r in rows); ms=sum(r["decode_ms"] for r in rows)
print(f"EXAM {n} {t} seed {s} n={len(rows)} correct={sum(r['correct'] for r in rows)} ms_per_forward={ms/fwd:.2f} tok_s={sum(r['n_tokens'] for r in rows)/(sum(r['prefill_ms']+r['decode_ms'] for r in rows)/1e3):.1f} peak={max(r['peak_vram_mb'] for r in rows)}")
P
    done
  done
}
say "== exams, seed 1976"; exams 1976
say "== recall, fresh cells"
for c in $C; do IFS=: read n i f <<< "$c"; case $n in b_mix|b_a4t2|a_h128) ;; *) continue;; esac; cd $R/$i/repo
  for cell in 4000:multi 5000:start 5000:middle 8000:middle; do
    python eval/recall.py --bin build_v/flung_engine --engine out/$f --tag v_$n --kv-fp8 --sizes ${cell%:*} --places ${cell#*:} > $M/recall_${n}_${cell/:/_}.log 2>&1 || say "RECALL FAILED $n $cell"
    say "RECALL $n $cell exact=$(python3 -c "
import json; print(sum(r['grade']=='exact' for r in map(json.loads,open('eval/results/recall_v_$n.jsonl')) if r['size']==${cell%:*} and r['place']=='${cell#*:}'))")"
  done
done
say "== exams, seed 1977"; exams 1977
say "ALL DONE"
