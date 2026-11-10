#!/usr/bin/env bash
# E020 stages 2b and 3, one job at a time on one GPU. Usage: bash drive_stage3.sh GPU
# Ends by printing "driver exited with status N" (N = the worst status of the jobs).
set -u
cd "$(dirname "$0")/../../.."
E=notebook/experiments/E020-time-of-day-offsets
R=$E/runs
export CUDA_VISIBLE_DEVICES=$1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
worst=0
note() { [ "$1" -gt "$worst" ] && worst=$1; }
option() {  # option mode kappa tag
  uv run python $E/run_options.py cuda:0 "$1" --mode "$2" --kappa "$3" --out "_$4" >> $R/modes.log 2>&1
  note $?
  echo "$(date) finished option $1 $2 kappa $3" >> $R/driver.log
}
for opt in global_fourier3 route_group_1e4 route_group_1e3 spline_route_group; do
  option $opt queue 1.0 queue
  option $opt half 1.0 half
done
for opt in global_fourier3 route_group_1e4 route_group_1e3; do
  option $opt tilt 0.7 k07
done
uv run python $E/fit_offsets.py cuda:0 --name net --kinds global,route,group --params tilt,queue \
  --lam-global 1 --lam-route 5000 --lam-group 5000 --steps 300 > $R/fit_net.log 2>&1
note $?
echo "$(date) finished fit net" >> $R/driver.log
uv run python $E/fit_offsets.py cuda:0 --name global --kinds global --params tilt,queue \
  --lam-global 1 --steps 150 > $R/fit_global.log 2>&1
note $?
echo "$(date) finished fit global" >> $R/driver.log
echo "driver exited with status $worst" | tee -a $R/driver.log
