#!/usr/bin/env bash
# GEMM unit tests; engines: all int4 activations (the paper's fixed grid), int4 qkv / proj / mlp.0 + int8 mlp.2 (mix), all int8:
# convert, golden replay, speed, profile; SVDQ GEMM times for comparison; fake-quant sweep 2.
cd "$(dirname "$0")/../.."
a4=1; a8=1
for c in out/t/o_*.bin; do
  sp=1; case $c in *_3584_9600_*|*3584_3584_*) sp=2;; esac
  ok=1; build/test_orbit $c $sp || ok=0
  case $c in *19200_3584_*) build/test_orbit $c 0 || ok=0;; esac
  [ $ok = 1 ] || case $c in *_8.bin) a8=0;; *) a4=0;; esac
done
echo "tests a4=$a4 a8=$a8"
[ $a4 = 1 ] || exit 1
[ -f out/gsm8k0_s64/ids.txt ] || .venv/bin/python tools/golden_to_raw.py golden/gsm8k0_s64 out/gsm8k0_s64 > /dev/null
T=$(command -v /usr/bin/time > /dev/null && echo "/usr/bin/time -v")
vs="a4:4"; [ $a8 = 1 ] && vs="$vs mix:attn.qkv:4,attn.proj:4,mlp.0:4,mlp.2:8 a8:8"
engs=""
for v in $vs; do n=${v%%:*}; spec=${v#*:}
  echo "== engine orbit_$n ($spec)"
  CONVERT_THREADS=6 $T python tools/convert.py $FLUNG_MODEL_DIR out/flung8b_orbit_$n.eng --orbit $spec 2>&1 | grep -E "block 0 |block 33|wrote|Maximum resident|Elapsed"
  tests/replay_golden.sh natalia_s64 out/flung8b_orbit_$n.eng 2>&1 | grep -E "mean argmax|nfe|engine"
  FLUNG_AUTOTUNE=1 build/flung_engine out/flung8b_orbit_$n.eng --max-new 128 < out/gsm8k0_s64/ids.txt 2>&1 | grep -E "autotune|loaded"
  engs="$engs out/flung8b_orbit_$n.eng"
done
for i in 1 2 3; do for e in $engs out/flung8b_svdq.eng out/flung8b_gptq.eng; do
  printf "%s " $(basename $e); ENG=$e tests/bench.sh out/gsm8k0_s64/ids.txt 64 1973 --stable-stop 0 --kv-fp8 --max-new 128
done; done
for e in $engs out/flung8b_svdq.eng; do echo "== profile $e"
  FLUNG_PROFILE=1 build/flung_engine $e --max-new 128 --stable-stop 0 < out/gsm8k0_s64/ids.txt 2>&1 | grep -v "^{" | tail -22
done
for c in "10752 3584 1" "3584 3584 2" "19200 3584 0" "3584 9600 2"; do set -- $c
  [ -f out/t/s_$1_$2.bin ] || python tests/make_gemm_case.py out/t/s_$1_$2.bin $1 $2 4 128 > /dev/null
  build/test_gemm_a4 out/t/s_$1_$2.bin $3
done
bash eval/orbit/study2.sh 2>&1 | grep -v Warn
