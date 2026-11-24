#!/bin/bash
# Reproduces everything in sysid/out from the converted real-car runs (read only):
#   ~/imu_odometry/data/real/1111/raw/<run>.npz
# All jobs are single-threaded CPU jobs and are run in parallel; about 1.5 h on a shared 32-thread machine.
# These are the exact experiments behind the README (same names as in out/exp).
set -e
cd "$(dirname "$0")"
PY=${PY:-$HOME/miniforge3/envs/imuchal/bin/python}
mkdir -p out/logs out/final out/exp
E="$PY exp.py --threads 1 --bs 8192 --stride 40"
FINAL='{"run_trim": 1, "diff_open": true}'      # final vehicle model
run() { name=$1; shift; $E --name $name "$@" > out/logs/$name.log 2>&1 & }

# 1. data preparation (15 s)
$PY prep.py > out/prep.log

# 2. actuator analyses that need no vehicle model, with bootstrap of the VESC controller fit (15 min)
OMP_NUM_THREADS=1 $PY actuators.py --boot > out/logs/actuators.log 2>&1 &

# 3. vehicle + tire + steering on the measured wheel speed: final model, ablations, generalisation, bootstraps
run c2_do     --iters 300 --cfg "$FINAL"
run c_base    --iters 300 --cfg '{"run_trim": 1}'                                      # without the open-diff correction
run c_g1      --iters 300 --cfg '{"run_trim": 1, "free_gamma": false}'
run c_nolt    --iters 300 --cfg '{"run_trim": 1, "load_transfer": false, "free_h": false}'
run b_norelax --iters 300 --cfg '{"run_trim": 1, "free_h": false}'                     # h = 0.074 m fixed
run b_base    --iters 300 --cfg '{"run_trim": 1, "free_h": false, "relax": true}'      # ... plus tire relaxation
run c_hc      --iters 300 --cfg '{"run_trim": 1, "h_per_cond": true}'
run c_nodyn   --iters 300 --cfg '{"run_trim": 1, "steer_dyn": false, "tau_d0": 0.0, "tau_s0": 0.005}'
wait
run c_mu      --iters 300 --cfg '{"run_trim": 1, "per_cond": "mu"}'
run c_none    --iters 300 --cfg '{"run_trim": 1, "per_cond": "none"}'
run c_lin     --iters 300 --cfg '{"run_trim": 1, "tire": "linear"}'
run h_H50     --iters 300 --cfg '{"run_trim": 1}' --H 50
run h_H200    --iters 200 --cfg '{"run_trim": 1}' --H 200
run g2_grip   --iters 300 --cfg "$FINAL" --fit grip                                     # fit on grip laps only -> test on slip
run g2_slip   --iters 300 --cfg "$FINAL" --fit slip                                     # fit on slip runs only -> test on grip
run c3_relax  --iters 300 --cfg '{"run_trim": 1, "diff_open": true, "relax": true, "sig0": 0.2}'   # relaxation re-test
for i in 1 2 3 4; do run boot2_$i --iters 300 --cfg "$FINAL" --boot $i; done            # runs resampled with replacement
wait

# 4. drivetrain in command mode, vehicle parameters frozen (as it was done: first on c_base, then continued on the final model)
$E --name d_cmd --iters 250 --mode cmd --init out/exp/c_base.pt --free dr_ --keys vxm,vym,r,vw,cur > out/logs/d_cmd.log 2>&1
$PY - <<'EOF'
import torch
a = torch.load('out/exp/c2_do.pt', weights_only=False); b = torch.load('out/exp/d_cmd.pt', weights_only=False)
a['state'].update({k: v for k, v in b['state'].items() if k.startswith('dr_')}); torch.save(a, 'out/exp/c2_init_cmd.pt')
EOF
$E --name d2_cmd --iters 150 --mode cmd --init out/exp/c2_init_cmd.pt --free dr_ --keys vxm,vym,r,vw,cur > out/logs/d2_cmd.log 2>&1

# 5. residual network on top (physics frozen), bootstrap of the drivetrain fit, kinematic baseline
run e_res --iters 300 --mode cmd --init out/exp/d2_cmd.pt --cfg '{"residual": 32}' --free res --keys vxm,vym,r --lr 0.003
for i in 1 2 3; do run bootc_$i --iters 150 --mode cmd --init out/exp/d2_cmd.pt --free dr_ --keys vxm,vym,r,vw,cur --boot $i; done
mkdir -p out/final
$PY baseline_fit.py > out/logs/kin.log 2>&1 &
wait

# 6. final models, table, figures, parameter spread, export
cp out/exp/c2_do.pt out/final/pac_meas.pt; cp out/exp/c_lin.pt out/final/lin_meas.pt
cp out/exp/d2_cmd.pt out/final/pac_cmd.pt; cp out/exp/e_res.pt out/final/pac_cmd_res.pt
$PY evaluate.py > out/logs/evaluate.log 2>&1
$PY uncertainty.py > out/logs/uncertainty.log 2>&1
$PY export.py > out/logs/export.log 2>&1
$PY figures.py > out/logs/figures.log 2>&1
$PY -B crosscheck_stack_calib.py out/crosscheck_stack_calib.json > out/logs/crosscheck_stack_calib.log 2>&1   # the stack's own calibration code on the same runs
echo "done: out/table.md out/metrics.json out/vehicle_params.yaml out/fig/"
