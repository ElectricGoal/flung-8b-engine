#!/usr/bin/env bash
# Orbit engine vs the Luro GGUF files, same exams and seeds, one seed at a time so the runs alternate.
# usage: run.sh "IQ4_XS Q3_K_M Q4_K_M" "humaneval gsm8k" "1973 1974 1975"
set -u
W=/home/toxu/Workspace/luro_cmp; S=/home/toxu/Workspace/flung_infer_engine
export PATH=$S/.venv/bin:/home/toxu/Workspace/relay/toolchain/env/bin:/usr/local/bin:/usr/bin HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1
cd $W/engine
for t in $2; do he=; [ $t = humaneval ] && he=--he-all
  for s in $3; do
    echo "$(date +%T) START orbit $t $s"
    python eval/engine_eval.py --bin build/flung_engine --engine $(readlink -f out/flung8b_orbit.eng) --tag cmp_orbit --task $t $he --steps 64 --seeds $s > $W/logs/orbit_${t}_$s.log 2>&1 || echo "FAILED orbit $t $s"
    for q in $1; do
      echo "$(date +%T) START $q $t $s"
      python eval/gguf_eval.py --server $W/llama.cpp/build/bin/llama-flung-server --model $W/gguf/luro-flung-8b-$q.gguf --tag luro_$q --task $t $he --seeds $s --server-args "${NGL:--ngl 99}" > $W/logs/${q}_${t}_$s.log 2>&1 || echo "FAILED $q $t $s"
      grep "^EXAM.*seed $s" $W/logs/${q}_${t}_$s.log
    done
    python eval/speed.py cmp_orbit --task $t --seeds $s
  done
done
echo "$(date +%T) RUN DONE"
