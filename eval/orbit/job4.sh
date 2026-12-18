#!/usr/bin/env bash
# GEMM tests with the second RPBH round; engines with it (a4t: all int4, twice everywhere; a4t2: all int4, twice on mlp.2;
# mixt: mix with twice on mlp.2): convert, golden replay, speed; cheap check (first 50 GSM8K and HumanEval) of the better
# all-int4 engine and the better mix (by agreement); then the fake-quant sweeps.
cd "$(dirname "$0")/../.."
ok=1
for c in out/t/o_*.bin; do
  sp=1; case $c in *_3584_9600_*|*3584_3584_*) sp=2;; esac
  build/test_orbit $c $sp || ok=0
  case $c in *19200_3584_*) build/test_orbit $c 0 || ok=0;; esac
done
echo "tests ok=$ok"
[ $ok = 1 ] || exit 1
Q=attn.qkv,attn.proj,mlp.0,mlp.2
for v in "a4t 4 $Q" "a4t2 4 mlp.2" "mixt attn.qkv:4,attn.proj:4,mlp.0:4,mlp.2:8 mlp.2"; do set -- $v
  echo "== engine orbit_$1 ($2, twice $3)"
  CONVERT_THREADS=6 python tools/convert.py $FLUNG_MODEL_DIR out/flung8b_orbit_$1.eng --orbit $2 --orbit-twice $3 2>&1 | grep -E "block 0 |block 33|wrote"
  tests/replay_golden.sh natalia_s64 out/flung8b_orbit_$1.eng 2>&1 | grep -m1 "mean argmax" | tee out/agree_$1.txt
  FLUNG_AUTOTUNE=1 build/flung_engine out/flung8b_orbit_$1.eng --max-new 128 < out/gsm8k0_s64/ids.txt 2>&1 | grep -E "autotune"
done
for i in 1 2 3; do for e in orbit_a4t orbit_a4t2 orbit_mixt orbit_mix svdq; do
  printf "%s " $e; ENG=out/flung8b_$e.eng tests/bench.sh out/gsm8k0_s64/ids.txt 64 1973 --stable-stop 0 --kv-fp8 --max-new 128
done; done
echo "mean argmax agreement 0.9771 (job2b)" > out/agree_mix.txt
pick() { for n in "$@"; do echo "$(awk '{print $4}' out/agree_$n.txt) $n"; done | sort -rn | head -1 | cut -d' ' -f2; }
b4=$(pick a4t a4t2); bm=$(pick mixt mix)
echo "== cheap check: orbit_$b4 and orbit_$bm"
for n in $b4 $bm; do bash eval/orbit/evals.sh orbit_$n out/flung8b_orbit_$n.eng 50; done
bash eval/orbit/job3.sh
