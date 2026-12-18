#!/usr/bin/env bash
# GEMM unit tests; then (if they pass) two engines: all int8 activations, and int4 for qkv / proj / mlp.0 with int8 for mlp.2:
# convert, golden replay, speed; then fake-quant sweeps 2 and 3.
cd "$(dirname "$0")/../.."
pass=1
for c in out/t/o_*.bin; do
  sp=1; case $c in *_3584_9600_*|*3584_3584_*) sp=2;; esac
  build/test_orbit $c $sp || pass=0
  case $c in *19200_3584_*) build/test_orbit $c 0 || pass=0;; esac
done
echo "tests pass=$pass"
[ $pass = 1 ] || exit 1
[ -f out/gsm8k0_s64/ids.txt ] || .venv/bin/python tools/golden_to_raw.py golden/gsm8k0_s64 out/gsm8k0_s64 > /dev/null
T=$(command -v /usr/bin/time > /dev/null && echo "/usr/bin/time -v")
for v in "a8 8" "mix attn.qkv:4,attn.proj:4,mlp.0:4,mlp.2:8"; do set -- $v
  echo "== engine orbit_$1"
  CONVERT_THREADS=6 $T python tools/convert.py $FLUNG_MODEL_DIR out/flung8b_orbit_$1.eng --orbit $2 2>&1 | grep -E "block 0 |block 33|wrote|Maximum resident|Elapsed"
  tests/replay_golden.sh natalia_s64 out/flung8b_orbit_$1.eng 2>&1 | grep -E "mean argmax|nfe|engine"
  FLUNG_AUTOTUNE=1 build/flung_engine out/flung8b_orbit_$1.eng --max-new 128 < out/gsm8k0_s64/ids.txt 2>&1 | grep -E "autotune|loaded"
done
for i in 1 2 3; do for e in out/flung8b_orbit_a8.eng out/flung8b_orbit_mix.eng out/flung8b_svdq.eng out/flung8b_gptq.eng; do
  printf "%s " $(basename $e); ENG=$e tests/bench.sh out/gsm8k0_s64/ids.txt 64 1973 --stable-stop 0 --kv-fp8 --max-new 128
done; done
FLUNG_PROFILE=1 build/flung_engine out/flung8b_orbit_mix.eng --max-new 128 --stable-stop 0 < out/gsm8k0_s64/ids.txt 2>&1 | tail -25
bash eval/orbit/study2.sh 2>&1 | grep -v Warn
bash eval/orbit/study3.sh 2>&1 | grep -v Warn
