#!/usr/bin/env bash
# E030: the particle model's speed law on shp-4-55 (CPU only, 8 cores, 8 host devices).
# Usage, from the repository root: bash run.sh DATA_PATH [VARIANT ...]
# Variants: baseline shrink regimes tod regimes_tod (default: all five, in that order).
# SAMPLER_SEED=1 refits with another sampler seed (outputs <variant>_s1).
set -u
E=notebook/experiments/E030-particle-speed-law
R=$E/runs
mkdir -p $R
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
data="--data-path $1 --shape-id shp-4-55 --start 2026-10-25T19:00 --end 2026-11-08T06:20 --seed 0 --holdout 0.25 --val-dates 20261104,20261107"
fit="--max-trips 60 --particles 200 --iters 100 --burn-in 50 --init-speeds observed --fixed-sigma-ft 45 --shards 8 --max-step-ft 3000"
score="--ll-particles 2000 --ll-repeats 3 --forecast-particles 500 --forecast-samples 200 --max-horizon 900"
shift
variants=${@:-baseline shrink regimes tod regimes_tod}
for v in $variants; do
  case $v in
    baseline) extra="" ;;
    shrink) extra="--shrink-steps eb" ;;
    regimes) extra="--regimes" ;;
    tod) extra="--tod-offsets" ;;
    regimes_tod) extra="--regimes --tod-offsets" ;;
    *) echo "unknown variant $v"; exit 2 ;;
  esac
  name=$v
  if [ -n "${SAMPLER_SEED:-}" ]; then extra="$extra --sampler-seed $SAMPLER_SEED"; name=${v}_s$SAMPLER_SEED; fi
  taskset -c 48-55 uv run scripts/particle_study.py real $data $fit $score $extra --out $R/$name > $R/$name.log 2>&1
done
