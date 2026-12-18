#!/usr/bin/env bash
# Rotation-kernel cost; engines with the per-row MSE weight scale (--orbit-wmse) and int8 activations on 1 to 3 linear
# types; golden replay of them and of both baselines; speed back to back; cheap check (first 50 GSM8K and HumanEval).
cd "$(dirname "$0")/../.."
for c in 10752_3584_4_1_1 3584_3584_4_1_1 3584_3584_4_1_2 3584_9600_4_1_1 3584_9600_4_1_2 3584_9600_8_0_1; do
  sp=1; case $c in 3584_*) sp=2;; esac
  build/test_orbit out/t/o_$c.bin $sp
done
if [ -x build2/test_orbit ]; then  # the register transform (build2): correctness on every case, then A/B time vs the old kernel
  ok=1
  for c in out/t/o_*.bin; do
    sp=1; case $c in *_3584_9600_*|*3584_3584_*) sp=2;; esac
    build2/test_orbit $c $sp || ok=0
    FLUNG_ORBIT_SMEM_PREP=1 build2/test_orbit $c $sp | sed 's/^/smem: /'
    case $c in *19200_3584_*) build2/test_orbit $c 0 || ok=0;; esac
  done
  echo "build2 tests ok=$ok"
fi
for v in "a4t2w 4 mlp.2" "mixw attn.qkv:4,attn.proj:4,mlp.0:4,mlp.2:8 ''" "m8w attn.qkv:4,attn.proj:4,mlp.0:8,mlp.2:8 ''" \
         "q4w attn.qkv:4,attn.proj:8,mlp.0:8,mlp.2:8 ''"; do eval set -- $v
  echo "== engine orbit_$1 ($2, twice '$3', wmse)"
  CONVERT_THREADS=6 python tools/convert.py $FLUNG_MODEL_DIR out/flung8b_orbit_$1.eng --orbit $2 --orbit-twice "$3" --orbit-wmse 2>&1 | grep -E "block 0 |block 33|wrote"
  tests/replay_golden.sh natalia_s64 out/flung8b_orbit_$1.eng 2>&1 | grep -m1 "mean argmax"
done
for e in svdq gptq; do echo "== $e"; tests/replay_golden.sh natalia_s64 out/flung8b_$e.eng 2>&1 | grep -m1 "mean argmax"; done
for i in 1 2; do for e in orbit_a4t2w orbit_mixw orbit_m8w orbit_q4w orbit_a4t2 orbit_mix svdq gptq; do
  printf "%s " $e; ENG=out/flung8b_$e.eng tests/bench.sh out/gsm8k0_s64/ids.txt 64 1973 --stable-stop 0 --kv-fp8 --max-new 128
done; done
for n in a4t2w mixw m8w q4w; do bash eval/orbit/evals.sh orbit_$n out/flung8b_orbit_$n.eng 50; done
