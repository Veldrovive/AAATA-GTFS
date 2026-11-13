#!/usr/bin/env bash
# E024: the particle model's dependence on starting values and fitting settings (route 4).
# Usage: bash run.sh DATA_PATH (from anywhere; GPU 4 only). Runs everything in series.
set -u
cd "$(dirname "$0")/../../.."
E=notebook/experiments/E024-particle-start-dependence
O=$E/runs
DATA=$1
export CUDA_VISIBLE_DEVICES=4 XLA_PYTHON_CLIENT_PREALLOCATE=false
common="--data-path $DATA --start 2026-10-25T19:00 --end 2026-11-08T06:20 --seed 0 --holdout 0.25 \
  --val-dates 20261104,20261107 --device gpu --max-step-ft 3000 --ll-particles 2000 --ll-repeats 3 --train-ll-trips 150"
fit="--max-trips 150 --particles 1000 --iters 400 --burn-in 200"
# The starts: name -> starting-value flags.
declare -A START=(
  [s10u]="--init-sigma-ft 10"
  [s25u]="--init-sigma-ft 25"
  [s50u]=""
  [s100u]="--init-sigma-ft 100"
  [s150u]="--init-sigma-ft 150"
  [s50pert]="--init-speeds perturbed --init-speed-sd 0.3"
  [s25obs]="--init-sigma-ft 25 --init-speeds observed --init-queue long"
  [s150obs]="--init-sigma-ft 150 --init-speeds observed --init-queue long"
)
worst=0
run() {  # run SHAPE NAME FLAGS...
  local shape=$1 name=$2; shift 2
  mkdir -p $O/$shape
  echo "$(date) start: $shape/$name $*"
  taskset -c 0-15 uv run scripts/particle_study.py real $common --shape-id $shape "$@" --out $O/$shape/$name \
    > $O/$shape/$name.log 2>&1
  local s=$?; [ $s -gt $worst ] && worst=$s
  echo "$(date) finished: $shape/$name (status $s)"
}

# 1. Starts on shp-4-55.
for name in s10u s25u s50u s100u s150u s50pert s25obs s150obs; do
  run shp-4-55 $name $fit ${START[$name]}
done
# The best start by validation log-likelihood (never test).
best=$(uv run $E/choose.py $(for n in "${!START[@]}"; do echo $O/shp-4-55/$n; done))
echo "$(date) best start by validation: $best"
echo "$best" > $O/shp-4-55/best_start.txt
# 2. Monte Carlo spread: the best start and the plain uninformed start with other sampler seeds.
run shp-4-55 ${best}-mc1 $fit ${START[$best]} --sampler-seed 1
run shp-4-55 ${best}-mc2 $fit ${START[$best]} --sampler-seed 2
run shp-4-55 s50u-mc1 $fit ${START[s50u]} --sampler-seed 1
# 3. Settings, from the best start: particles, SAEM length, all training trips.
run shp-4-55 ${best}-n100 --max-trips 150 --particles 100 --iters 400 --burn-in 200 ${START[$best]}
run shp-4-55 ${best}-n300 --max-trips 150 --particles 300 --iters 400 --burn-in 200 ${START[$best]}
run shp-4-55 ${best}-long --max-trips 150 --particles 1000 --iters 1000 --burn-in 500 ${START[$best]}
run shp-4-55 ${best}-alltrips --particles 1000 --iters 400 --burn-in 200 ${START[$best]}
# 4. shp-4-06: four of the starts.
for name in s10u s50u s150u s25obs; do
  run shp-4-06 $name $fit ${START[$name]}
done
echo "$(date) all done (worst status $worst)"
exit $worst
