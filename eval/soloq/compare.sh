#!/usr/bin/env bash
# Manager phase 1: same commands for every candidate on a quiet GPU. name|dir|engine|4-bit KV flag
set -u
W=/home/toxu/Workspace; L=$W/soloq; M=$L/mgr
export PATH=$M/.venv/bin:$W/relay/toolchain/env/bin:/usr/local/bin:/usr/bin HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1
C="ORBIT|mgr|out/flung8b_orbit.eng| A|a|out/flung8b_soloq.eng|--kv-int4 B|b|out/flung8b_soloq.eng|--kv-int4 BW8|b|out/flung8b_soloq_w8.eng|--kv-int4 C|c|out/flung8b_soloq_free.eng|--kv4"
run1() { "$@" < $M/out/gsm8k0_s64/ids.txt 2>/dev/null | python3 -c "import json,sys; r=json.loads(sys.stdin.read()); print('%.2f %d %d' % (r['ms_per_forward'], r['peak_vram_mb'], r['n_tokens']))" 2>/dev/null || echo FAIL; }
echo "$(date +%T) == agreement 187 steps"
for c in $C; do IFS='|' read n d e k <<< "$c"; cd $L/$d
  echo "AGREE $n fp16 $(tests/forced_all.sh $e | tail -1)"
  echo "AGREE $n fp8 $(tests/forced_all.sh $e --kv-fp8 | tail -1)"
  [ -n "$k" ] && echo "AGREE $n kv4 $(tests/forced_all.sh $e $k | tail -1)"
done
echo "$(date +%T) == speed, fixed 64 forwards, fp8 KV, 6 alternating rounds"
for r in 1 2 3 4 5 6; do for c in $C; do IFS='|' read n d e k <<< "$c"; cd $L/$d
  echo "SPEED $n fp8 $r $(run1 build/flung_engine $e --steps 64 --seed 1973 --stable-stop 0 --kv-fp8)"
  [ -n "$k" ] && echo "SPEED $n kv4 $r $(run1 build/flung_engine $e --steps 64 --seed 1973 --stable-stop 0 $k)"
done; done
echo "$(date +%T) == VRAM"
for c in $C; do IFS='|' read n d e k <<< "$c"; cd $L/$d
  for x in 4096 8192 16384; do
    echo "VRAM $n fp16 $x $(run1 build/flung_engine $e --steps 64 --seed 1973 --ctx $x)"
    echo "VRAM $n fp8 $x $(run1 build/flung_engine $e --steps 64 --seed 1973 --ctx $x --kv-fp8)"
    [ -n "$k" ] && echo "VRAM $n kv4 $x $(run1 build/flung_engine $e --steps 64 --seed 1973 --ctx $x $k)"
  done
done
echo "$(date +%T) == independent agreement: 634 steps on 24 exam prompts (A's bf16 reference)"
cd $L/a
for c in $C; do IFS='|' read n d e k <<< "$c"; .venv/bin/python lab/bigref.py run $L/$d/build/flung_engine v_$n $L/$d/$e 2>&1 | tail -1; done
.venv/bin/python lab/bigref.py cmp v_ORBIT v_A v_B v_BW8 v_C 2>&1 | tail -4
echo "$(date +%T) ALL DONE"
