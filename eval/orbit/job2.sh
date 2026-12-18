#!/usr/bin/env bash
# GEMM unit tests, fake-quant sweep 2, then (if the tests pass) the all-int8-activation engine: convert, golden replay, speed.
cd "$(dirname "$0")/../.."
pass=1
for c in out/t/o_*.bin; do
  sp=1; case $c in *_3584_9600_*|*3584_3584_*) sp=2;; esac
  build/test_orbit $c $sp || pass=0
  case $c in *19200_3584_*) build/test_orbit $c 0 || pass=0;; esac
done
echo "tests pass=$pass"
bash eval/orbit/study2.sh 2>&1 | grep -v Warn
[ $pass = 1 ] || exit 1
T=$(command -v /usr/bin/time > /dev/null && echo "/usr/bin/time -v"); CONVERT_THREADS=6 $T python tools/convert.py $FLUNG_MODEL_DIR out/flung8b_orbit_a8.eng --orbit 8 2>&1 | grep -E "relerr|wrote|Maximum resident|Elapsed" | tail -8
tests/replay_golden.sh natalia_s64 out/flung8b_orbit_a8.eng 2>&1 | grep -E "mean argmax|nfe|engine" 
[ -f out/gsm8k0_s64/ids.txt ] || .venv/bin/python tools/golden_to_raw.py golden/gsm8k0_s64 out/gsm8k0_s64 > /dev/null
FLUNG_AUTOTUNE=1 build/flung_engine out/flung8b_orbit_a8.eng --max-new 128 < out/gsm8k0_s64/ids.txt 2>&1 | grep -E "autotune|loaded" 
for i in 1 2 3; do for e in out/flung8b_orbit_a8.eng out/flung8b_svdq.eng out/flung8b_gptq.eng; do
  printf "%s " $(basename $e); ENG=$e tests/bench.sh out/gsm8k0_s64/ids.txt 64 1973 --stable-stop 0 --kv-fp8 --max-new 128
done; done
