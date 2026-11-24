# System identification of the 1/10 car SRX_R_1 from real-car data

Goal: a dynamics model that maps the two VESC commands the real car receives (motor ERPM command, steering servo
command) to its motion (vx, vy, yaw rate), identified from the real-car dataset `Learning_based_io` (2026-11-11,
40 runs), so that a simulator driven by the same commands behaves like the car.

Everything here was produced by the scripts in this folder. Numbers are from held-out runs unless stated.
Final numbers: `out/table.md`, `out/metrics.json`. Parameters: `out/vehicle_params.yaml`. Figures: `out/fig/`.

## 1. Result in short

**Model.** Dynamic single-track model, per-axle Pacejka curve on the combined slip (one tire set per condition),
steering actuator (linear servo map, 55 ms delay, 10 ms lag) and a drivetrain model of the VESC speed loop
(setpoint ramp -> PI with current limits -> thrust -> wheel inertia -> tire). Input: only `cmd_erpm` and `servo`.
39 fitted numbers for vehicle, tires and steering, 16 for the drivetrain; fitted on 19 runs, tested on 19 other runs.

**Held-out runs, horizon 1 s** (open loop from the measured state, mean ± std across runs; 7 grip runs / 1808 windows,
12 slip runs / 1795 windows; all horizons and per-condition numbers in section 6 and `out/table.md`):

| model (commands only) | runs | vx [m/s] | vy [m/s] | yaw rate [rad/s] | position drift [m] | heading drift [deg] |
|---|---|---|---|---|---|---|
| current simulator as is: `dynamics.yaml`, Ackermann command of the stack | grip | 0.353 ± 0.272 | 0.178 ± 0.121 | 1.126 ± 1.014 | 1.233 ± 0.731 | 46.8 ± 29.9 |
| | slip | 1.256 ± 0.525 | 0.929 ± 0.495 | 2.463 ± 1.407 | 1.608 ± 0.404 | 63.1 ± 27.7 |
| `dynamics.yaml` with corrected command maps (speed and steering) | grip | 0.249 ± 0.210 | 0.113 ± 0.108 | 0.556 ± 0.704 | 0.537 ± 0.462 | 17.1 ± 19.2 |
| | slip | 1.318 ± 0.595 | 0.907 ± 0.497 | 2.377 ± 1.622 | 1.335 ± 0.453 | 54.0 ± 30.1 |
| kinematic bicycle, fitted steering map and speed lag | grip | 0.111 ± 0.083 | 0.144 ± 0.084 | 0.232 ± 0.101 | 0.343 ± 0.221 | 7.9 ± 2.9 |
| | slip | 1.402 ± 0.971 | 1.047 ± 0.544 | 0.907 ± 0.366 | 1.347 ± 0.687 | 29.4 ± 15.7 |
| **fitted Pacejka + actuators (this work)** | grip | 0.060 ± 0.033 | 0.041 ± 0.018 | 0.117 ± 0.033 | 0.172 ± 0.042 | 3.4 ± 0.5 |
| | slip | 0.261 ± 0.161 | 0.201 ± 0.093 | 0.360 ± 0.181 | 0.262 ± 0.112 | 10.3 ± 5.6 |

**How wrong the current simulator is.** Fed the same commands as the real car, it turns much harder and drives
at the wrong speed: on plain grip laps the yaw-rate error is 0.4 rad/s (slow laps) to 3.4 rad/s (very fast laps),
1.1 rad/s on average, and the position is off by 1.2 m after 1 s. Three causes, in this order:

1. *Steering command map.* `vesc.yaml` says `servo = 0.5153 * angle + 0.41`. The car does
   `angle = 1.462 * (servo - 0.4394)`. So for an Ackermann command the real wheel angle is
   **0.75 x the commanded angle, minus 2.5 deg** (servo 0.41 steers 2.5 deg to the right).
2. *Speed command map.* `speed_to_erpm_gain` is 3447.54, the car rolls **3059 / 3176 / 3500 ERPM per m/s**
   (unsuffixed / normal / slick). The real car is 12.7 % / 8.6 % faster and 1.5 % slower than commanded.
3. *Tires and drivetrain.* `dynamics.yaml` has linear tires with mu = 1.05 and reaches the commanded speed with up to
   9.5 m/s^2. The real car saturates at 0.38 g (unsuffixed), 0.6 g (slick), about 1.0-1.2 g (normal), and its wheel
   speed follows the command through a 25,000 ERPM/s ramp and a soft PI loop.
   With causes 1 and 2 corrected the old model is fine on the slow laps (yaw-rate error 0.09-0.12 rad/s, like the
   new model) and fails where the tires saturate (fast laps 0.14 / 0.53 / 0.73 / 2.2 rad/s for slick / normal /
   unsuffixed / very fast, slip runs 0.3-4.6 rad/s).

**Reasons to distrust.** (i) High-grip drifting is the weak spot: yaw-rate error at 1 s 0.83 rad/s (`donut_normal_2`)
and 0.54 (`spin_normal_2`), the other ten slip runs 0.15-0.49. (ii) Quick steering reversals on the slow low-grip
laps are in places under-predicted by 2x in yaw-rate amplitude; no model variant tried here fixes it.
(iii) Ground truth in spins is a LiDAR-inertial estimate of unverified accuracy. (iv) The conditions are three blocks of one afternoon, one car, one floor.
Details in section 8.

## 2. How to reproduce

```
bash sysid/run_all.sh        # ~1.5 h on a shared 32-thread machine (single-thread jobs in parallel), CPU only
```
Python: `~/miniforge3/envs/imuchal/bin/python` (torch 2.6, numpy, scipy, matplotlib, pyyaml). Nothing is installed.
Input (read only): `~/imu_odometry/data/real/1111/raw/<run>.npz` (converted bags of the dataset).

| file | what it does |
|---|---|
| `prep.py` | raw runs -> 200 Hz arrays (`out/prep/<run>.npz`): velocity smoother, yaw rate, wheel speed, current, commands |
| `actuators.py` | analyses that need no vehicle model: ERPM per m/s, VESC speed controller from the motor current, electrical power balance, mass estimate, static steering map |
| `model.py` | differentiable single-track model (PyTorch): Pacejka axles, steering actuator, drivetrain |
| `data.py`, `fit.py`, `exp.py` | windows, rollout loss, one fitting experiment (fit + evaluation on all runs) |
| `baselines.py`, `baseline_fit.py` | current simulator (f1tenth-gym single track with `dynamics.yaml`, ported 1:1) and kinematic bicycle |
| `evaluate.py`, `figures.py`, `uncertainty.py` | final table, figures, bootstrap spread of the parameters |
| `export.py` | `out/vehicle_params.yaml` + check that the numpy model reproduces the PyTorch rollouts |
| `single_track_model.py` | **pure-numpy reference implementation** with `step(state, cmd, dt)` for the simulator |

## 3. Data preparation (`prep.py`)

* Clock: MicroStrain header stamps (5 ms grid). Vehicle frame = IMU frame rotated 180 deg about z (x forward, y left).
* Ground truth = 10 Hz GLIM pose of the IMU. Velocity is **not** a plain difference: an RTS (Kalman) smoother in the
  map frame uses the 10 Hz positions as measurements and the 200 Hz accelerometer (rotated with the GLIM attitude) as
  input, with body- and map-frame acceleration biases as random walks. Checked three ways:
  position innovations 2-6 mm; smoother minus central difference of the positions: mean 0.000-0.004 m/s, std
  0.007-0.06 m/s (the central difference under-reads by up to 0.05 m/s in tight donuts, chord vs arc);
  velocity at rest 3-6 mm/s rms; high-passed (vx - wheel speed) on the slow high-grip laps 0.013 m/s rms.
  So the velocity noise is about **0.01-0.02 m/s (1 sigma)** in normal driving. In spins it rests on GLIM, whose own
  accuracy there is unknown.
* GLIM's own twist is not used: against the position derivative it has a constant body-frame offset of about
  (+0.02, -0.03) m/s in every run.
* Yaw rate = gyro z minus the per-run bias (|bias| < 1.5 mrad/s), zero-phase low-pass at 10 Hz for the targets.
  The 3-10 Hz content that no smooth model can follow is 0.02-0.03 rad/s rms on grip laps, 0.06-0.11 on slip runs.
* All velocities are those **of the IMU point in the IMU-derived axes**. The model carries the lever arm and the axis
  yaw as parameters (identified: IMU 0.27 m ahead of the rear axle, 0.03 m right of the centre line, axes yawed
  1.5 deg against the driving direction; the nominal extrinsics give 0.254 m and 0.041 m).
* Commands (`cmd_erpm`, `servo`) are zero-order held from their bag time. In several runs the command stream starts
  seconds after the bag (car at rest): before the first message the command is 0, not the first value.
  The 17 gaps of 0.08-1 s in the command stream are bridged by holding the last value (the VESC does the same: the
  ERPM stays on the command during the gaps).
* The VESC motor current is "directional" (positive = motoring in either direction). It is multiplied by the sign
  of the rotation to get the forward-torque current.
* The floor is level: the plane through the track and gravity at rest agree within 0.3-0.5 deg (the map frame itself
  is tilted 1.5 deg, which only matters for the accelerometer and is absorbed by the bias states).
* `damaged_1/2` are never used. The floor is treated as flat.

## 4. What the actuators do (`actuators.py`, `out/actuators.json`)

**ERPM per m/s is not one number.** Free rolling (straight, |a| < 0.7 m/s^2), median over the grip runs:
unsuffixed **3059** (3059-3060), normal **3176** (3167-3184), slick **3500** (3498-3503). The dataset's 3196 is a
blend; `vesc.yaml` has 3447.54. A 14 % spread at zero slip means the rolling radius differs, i.e. the three
conditions are different tire sets, not only different friction (confirmed by the user on 2026-11-12: the suffix is
the tire type; the unsuffixed runs used tires covered with paper tape). (The model uses 3060 / 3172 / 3508.)

**Steering.** No angle sensor, so the angle comes from the motion.
* Static map from quasi-kinematic samples (v < 2.5 m/s, |a_y| < 0.8 m/s^2): linear over the whole range, including
  full lock (servo 0.10 gives -30 to -31 deg). Per condition 1.34-1.44 rad per servo unit, zero at 0.439-0.450.
* Rollout fit (tire slip modelled): **gain 1.462 ± 0.039 rad per servo unit, zero 0.4394 ± 0.0014**
  (± = std over 4 bootstrap refits with the runs resampled). A cubic term is not needed.
* **Delay 55 ± 4 ms, first-order lag 10 ± 4 ms.** Only the sum (about 65 ms) is well determined. A rate limit is not
  identifiable (fit 14 ± 5 servo units/s = 21 rad/s, never binding for the commands in the data).
  Without delay and lag the yaw-rate error on grip laps rises from 0.116 to 0.140 rad/s.
* The steering zero moves from run to run (final model `pac_cmd`, 38 runs: std 0.40 deg, from -1.35 deg in
  `launch_2` to +0.57 deg in `slow_1`; the numbers that follow are from the earlier experiment `c2_do`): std 0.004 servo units (0.33 deg), range -0.8 to +0.6 deg, with a pattern
  (slow laps +0.3 to +0.6 deg, donuts -0.4 to -0.8 deg) and one outlier in the raw data (`slow_slick_1`, 1 deg off its
  neighbour run two minutes later). Calibrating this single number on a held-out run lowers its 2 s position drift
  on grip laps from 0.41 to 0.33 m (heading 5.6 to 4.5 deg) and hardly anything else.

**Drivetrain = VESC speed loop.** All runs use ERPM commands (no current or brake commands in any bag).
The structure was read off the motor current, which the VESC reports:
* setpoint **ramp 25,100 ± 60 ERPM/s** in both directions (7.2-8.2 m/s^2 of wheel speed, depending on the tire set);
* **PI** on (ramped setpoint - ERPM): kp 0.0199 ± 0.0003 A/ERPM, ki 0.0092 ± 0.0001 A/(ERPM s);
* the P part saturates at **63 ± 5 A** when driving and 57 ± 11 A when braking, the integrator is frozen while it is
  saturated, P + I is limited to **90 ± 6 A** (100 A is reached in the high-grip donuts);
* below a setpoint of **990 ± 30 ERPM** the PI is off and a weak P brake acts (0.0084 A/ERPM);
* that open-loop controller model predicts the measured current with 4.2 A rms (fit runs) / 4.8 A (held-out runs),
  worst run 14.7 A (`donut_normal_2`).
  These numbers match VESC firmware defaults (ramp 25,000 ERPM/s, minimum 900 ERPM); the firmware itself was not read.
* Current -> force, from 67,000 low-slip samples: 7.1-8.1 A per m/s^2 when driving, 5.4-5.8 A per m/s^2 when braking
  (R^2 0.94-0.99), plus 3-6 A to roll.

The closed-loop fit (section 5, command mode) then adjusts these to reproduce speed, not current:
ramp 24,200 ERPM/s, delay 6 ms, kp 0.0246, ki 0.0151, P limits 72 / 77 A, total 81 A, thrust 0.142 m/s^2 per A
(times ERPM-ratio of the tire set), braking 1.45x that, wheel + driveline inertia 10 % of the vehicle mass, friction
0.56 m/s^2 + 0.096 v. Three bootstrap refits (runs resampled, 150 more iterations) leave the held-out errors
unchanged but move the parameters, i.e. these directions are flat: ramp 23,500-24,200, kp 0.025-0.027, ki 0.015-0.020, drive P limit 72-80 A,
total 75-81 A, thrust 0.142-0.152, braking ratio 1.39-1.53, inertia 10-16 %, friction 0.52-0.64 + 0.095-0.116 v.
The braking limits are not identified by the motion (P limit 77-104 A, battery regen limit 7-15 A).
Use the closed-loop set in the simulator; quote the open-loop set when the VESC configuration is discussed.

**Mass, from the motor.** The electrical power balance `v_in i_in = a ERPM i + b i^2 + c` holds with R^2 = 0.996 and
gives the electromagnetic thrust per ampere (0.75 / 0.78 / 0.86 N/A for the three tire sets). With the drive and
brake slopes above (drive = m_eff / eta, brake = m_eff * eta): **m_eff = 5.2-5.4 kg, driveline efficiency 0.84-0.87**
in all three conditions. Minus the rotating inertia from the command-mode fit: **vehicle mass about 4.8 kg**
(`dynamics.yaml`: 3.47 kg). This assumes equal efficiency in both directions and that the regression separates the
copper loss correctly. The user confirmed on 2026-11-12 that the car weighs 4.8 kg (`dynamics.yaml` is 1.3 kg too light).

### Cross-check with the stack's own calibration code (`crosscheck_stack_calib.py`, `out/crosscheck_stack_calib.json`)

The racing stack has its own gain identification (`race_utils/odom_calib`: robust regression of the `vesc_to_odom`
model against a ground-truth trajectory). It was written by others and shares no code with this folder. Run on the
grip runs of each tire set (10 runs, each with the 50 Hz and the 10 Hz ground-truth series):

| | stack tool | this folder | car's `vesc.yaml` |
|---|---|---|---|
| ERPM per m/s, taped (unsuffixed) | 3048-3058 | 3059 | 3447.54 |
| ERPM per m/s, normal | 3154-3198 | 3176 | 3447.54 |
| ERPM per m/s, slick | 3504-3524 | 3500 | 3447.54 |
| servo value at zero steering | 0.435-0.453 (median per tire 0.445-0.450) | 0.439 (joint fit), 0.439-0.450 (static, per tire) | 0.41 |
| servo per rad, slow runs | 0.66-0.71 | 0.684 (joint fit) | 0.5153 |
| wheel angle at a zero command | 1.8-3.7 deg to the right | 2.3-3.3 deg to the right | 0 |

All 20 values of the servo zero are above 0.41. The tool's steering fit is kinematic: on the fast laps with the
grippy tires it reads 0.94-1.02 servo per rad, because tire slip makes the car turn less than the wheel angle says
and a static fit books that as steering gain. Use slow laps for the tool's steering gain; the servo zero is anchored
by the straights and does not depend on this.

What this check shares with the fit here is the data (the same converted runs, the same GLIM ground truth). A test
on the car is still needed.

## 5. Vehicle and tire model (`model.py`)

State `vx, vy` (CG, vehicle frame), `r`; inputs steering angle `delta` and wheel circumferential speed `vw`.
Per axle (front, rear), per unit mass:

```
slip velocity in the wheel frame:  sx = kx' * (vw_axle - v_wheel_x) / vn ,  sy = -v_wheel_y / vn
vn = sqrt(max(vw_axle^2, v_wheel_x^2) + v_eps^2),  v_eps = 1 m/s   (regular at standstill, wheel spin and lock-up)
s  = sqrt(sx^2 + sy^2);  mu(s) = D sin(C atan(B s - E (B s - atan(B s))))      (magic formula on the combined slip)
(fx, fy) = Fz/m * mu(s) * (sx, sy) / s
Fz_f/m = (g lr - a_x h) / L ,  Fz_r/m = (g lf + a_x h) / L       (a_x low-passed with 50 ms)
front wheel speed = gamma * vw + (1 - gamma) * (free-rolling speed)   (gamma = 1: locked 4WD)
kx' = kx / (1 + (a_y / a0)^2)                                      (open left/right differentials, see below; a_y low-passed)
```
Body: `dvx = fx_body + r vy`, `dvy = fy_body - r vx`, `dr = (lf * fy_front_body - lr * fy_rear) / (Iz/m)`,
aero drag 0.0039 v^2 m/s^2 (fixed: the stack's 0.0136 kg/m over its 3.47 kg). RK4 at 10 ms.

Everything is per unit mass, so **the mass cancels**: only `Iz/m`, the effective `h`, and the axle friction curves
enter. One tire set (B, C, D, E front and rear, kx) per condition; chassis, steering and drivetrain are shared.

Fit: gradient descent (Adam, 300 full-batch iterations) on the **1 s open-loop rollout error** of vx, vy, r,
started from the measured state every 0.4 s (multiple shooting with fixed initial states; 2400 windows from the 19
fit runs). Loss = sum over the six groups (condition x grip/slip) of log(mean Huber of the residuals scaled by
0.10 m/s, 0.06 m/s, 0.10 rad/s), so that the large residuals of the slip runs do not swamp the grip laps.
A steering trim per fit run (1 scalar) is a nuisance parameter; held-out runs are evaluated with trim 0.

### Identified parameters (final model `c2_do`; ± = std over 4 bootstrap refits)

| parameter | value | note |
|---|---|---|
| Iz / m | 0.0141 ± 0.0006 m^2 | radius of gyration 0.119 m; Iz = 0.068 kg m^2 at 4.8 kg (`dynamics.yaml`: 0.0136 m^2, 0.047 kg m^2) |
| effective load-transfer height h | **0.013 ± 0.002 m** | not the CG height, see below |
| front drive coupling gamma | 0.94 (bootstrap 0.97 ± 0.02) | 1 = locked 4WD; fixing it to 1 costs nothing measurable |
| open-diff constant a0 | 5.2 ± 0.3 m/s^2 | lateral acceleration at which wheel spin is half as effective |
| IMU ahead of CG / left of CG | 0.095 ± 0.009 m / -0.033 ± 0.004 m | 0.266 m ahead of the rear axle with the assumed lr |
| IMU axes vs driving direction | 1.45 ± 0.04 deg | the car shows vy = -0.025 vx when it drives straight |
| steering | see section 4 | |

Axle friction curves, force / static axle load (peak value D is an asymptote, the curves hardly fall after the peak;
`mu@10deg` etc. are more telling; stiffness = B C D = initial slope per rad):

| condition | axle | stiffness | D | C | mu @ 5 deg | mu @ 10 deg | mu @ 20 deg | mu @ slip 1 |
|---|---|---|---|---|---|---|---|---|
| unsuffixed | front | 6.1 ± 0.7 | 0.380 ± 0.007 | 1.06 | 0.28 | 0.32 | 0.35 | 0.37 |
| unsuffixed | rear | 5.3 ± 0.8 | 0.387 ± 0.006 | 1.08 | 0.33 | 0.38 | 0.39 | 0.39 |
| normal | front | 3.4 ± 0.1 | 1.46 ± 0.02 | 1.13 | 0.29 | 0.55 | 0.92 | 1.32 |
| normal | rear | 6.5 ± 0.5 | 1.23 ± 0.02 | 1.19 | 0.53 | 0.89 | 1.17 | 1.23 |
| slick | front | 5.0 ± 0.2 | 0.60 ± 0.03 | 1.07 | 0.34 | 0.46 | 0.54 | 0.59 |
| slick | rear | 4.6 ± 0.5 | 0.579 ± 0.005 | 1.06 | 0.41 | 0.56 | 0.58 | 0.58 |

Longitudinal / lateral stiffness ratio kx: 1.45 ± 0.02, 2.39 ± 0.03, 1.58 ± 0.18. E: 0.87 / -0.97, 0.54 / -0.16,
0.67 / -3.3 (front / rear); the rear E of the two low-grip sets is not determined (± 0.8-1.0).
`dynamics.yaml` for comparison: mu 1.05, stiffness 4.9 (front) and 5.7 (rear), linear.

Plain reading: unsuffixed is a 0.38 g tire set, slick 0.6 g, normal 1.0-1.2 g at realistic slip (the numbers above 1.2
are at slip that only donuts reach). This order was found from the motion alone and matches what the user said
afterwards (2026-11-12): unsuffixed = tires covered with paper tape, the most slippery; slick = slippery but better
than the tape; normal = the best grip. Stiffness does not scale with the peak, which is why one shared shape with a
friction scale per condition is worse on grip laps (below).

### What is identifiable and what is not

* **Mass**: not from motion (everything is per unit mass). Estimated from the current (section 4).
* **lf / lr** (CG position): fixed to the f1tenth split (0.1587 / 0.1713 m, L = 0.33 m). It is confounded with the
  front / rear friction levels and with the IMU lever arm; only their combinations are identified.
  The front / rear split of the *normal* peak friction is the least robust number of the model: it flips between
  model variants (front 1.04 / rear 1.43 without the open-diff term, front 1.46 / rear 1.23 with it), although
  each fit is stable under bootstrap.
* **Load transfer**: with h = 0.074 m (f1tenth) the fit is much worse (slip yaw-rate error 0.68 instead of 0.43
  rad/s at 1 s, grip 0.153 instead of 0.116). Free, h goes to 0.010-0.015 m in every variant; h = 0 is slightly worse
  again (0.46). So the axle force capacity hardly follows the longitudinal load shift. Either the tires are strongly
  load-sensitive or something else cancels it; the data cannot say which. h in the export is this effective value.
* **Tire relaxation**: tested twice (start values 0.08 and 0.2 m); the relaxation length collapses to 0.01 m and the
  error does not change. Not in the model.
* **Steering gain vs front stiffness**: they trade off (a soft front axle looks like a small gain). The gain is
  bounded to 1.40-1.65 rad/unit from the low-speed kinematic data; inside the final model it is not at a bound.
* **Peak vs shape (D, C, E)**: C goes to 1.05-1.2, i.e. no drop after the peak is visible; E of the rear axle is loose.
* **Open differentials**: a single-track model has one wheel per axle. On the high-grip set the inner wheels unload
  and spin, so the measured ERPM overstates the slip of the wheels that carry the force. The term
  `kx / (1 + (a_y / a0)^2)` (one number, a0 = 5.2 m/s^2) roughly halves the error of the high-grip slip runs (2 s
  drift 2.3 -> 1.2 m, yaw rate at 0.5 s 0.75 -> 0.48 rad/s) and changes nothing else. It is a patch, not the
  physics of a differential.

### Ablations (held-out runs, horizon 1 s unless stated, mean over runs)

The rows below `c_base` each change ONE thing in `c_base` (they were run before the open-diff term was added).

| variant (`out/exp/<name>.json`) | grip vx | grip vy | grip r | grip pos 2 s | slip vx | slip vy | slip r | slip pos 2 s |
|---|---|---|---|---|---|---|---|---|
| **final** (`c2_do`) | 0.070 | 0.042 | 0.119 | 0.410 | 0.250 | 0.201 | 0.361 | 0.772 |
| final + tire relaxation (`c3_relax`) | 0.070 | 0.042 | 0.119 | 0.409 | 0.255 | 0.208 | 0.369 | 0.776 |
| final without the open-diff term (`c_base`) | 0.072 | 0.038 | 0.116 | 0.431 | 0.319 | 0.249 | 0.432 | 1.049 |
| `c_base`, locked 4WD, gamma = 1 (`c_g1`) | 0.072 | 0.038 | 0.116 | 0.431 | 0.325 | 0.250 | 0.437 | 1.057 |
| `c_base`, no load transfer, h = 0 (`c_nolt`) | 0.071 | 0.038 | 0.118 | 0.440 | 0.324 | 0.269 | 0.462 | 1.092 |
| `c_base`, h = 0.074 m fixed (`b_norelax`) | 0.077 | 0.056 | 0.153 | 0.426 | 0.523 | 0.368 | 0.683 | 1.444 |
| `c_base`, no steering delay / lag (`c_nodyn`) | 0.079 | 0.041 | 0.140 | 0.418 | 0.324 | 0.249 | 0.436 | 1.023 |
| `c_base`, one tire shape + friction scale per condition (`c_mu`) | 0.078 | 0.041 | 0.134 | 0.514 | 0.326 | 0.242 | 0.425 | 0.923 |
| `c_base`, one tire set for everything (`c_none`) | 0.199 | 0.210 | 0.221 | 0.769 | 0.735 | 0.476 | 0.617 | 1.527 |
| `c_base`, linear tires (`c_lin`) | 0.097 | 0.063 | 0.148 | 0.441 | 0.947 | 0.678 | 0.762 | 1.808 |
| `c_base`, fitted with 0.5 s rollouts (`h_H50`) | 0.077 | 0.041 | 0.117 | 0.431 | 0.323 | 0.242 | 0.419 | 0.982 |
| `c_base`, fitted with 2 s rollouts (`h_H200`) | 0.072 | 0.038 | 0.118 | 0.440 | 0.329 | 0.253 | 0.455 | 1.120 |

Friction scale per condition with shared shape: scales 0.57 / 2.00 / 0.81 (unsuffixed / normal / slick). It is as
good on slip runs and 15 % worse in yaw rate on grip laps, so the answer to "shared geometry, separate friction" is:
shared chassis yes, but the tire sets differ in stiffness too, not only in friction.

## 6. Evaluation

**Split.** Run index 1 of every sequence is used for fitting (19 runs, incl. `grip_low_1`), index >= 2 is held out
(19 runs, incl. `spin_3`). `damaged_*` excluded. Grip = slow / fast / very_fast laps, slip = donut / spin / launch /
overshoot / grip_low. Windows: 2 s, every 0.25 s, started from the measured state (vx, vy, r; wheel speed and motor
current for the drivetrain states; the actuator states are replayed over the previous second). Windows where
nothing moves are dropped.

**Metrics.** Per window the RMSE of vx, vy, r over [0, T] (IMU point, IMU axes) and the position and heading error
at T against the GLIM pose. Per run: RMS over windows (drift: mean). Tables give mean ± std **across runs**.
Held-out steering trim is 0 (no adaptation to the test run) unless stated.

### All models, held-out runs, horizon 1 s

With the measured wheel speed as input (tests vehicle + tires + steering only):

| model | runs | vx [m/s] | vy [m/s] | yaw rate [rad/s] | position drift [m] | heading drift [deg] |
|---|---|---|---|---|---|---|
| kinematic bicycle | grip | 0.129 ± 0.098 | 0.144 ± 0.085 | 0.230 ± 0.098 | 0.335 ± 0.215 | 7.7 ± 2.7 |
| | slip | 1.388 ± 0.894 | 1.044 ± 0.541 | 0.950 ± 0.387 | 1.326 ± 0.664 | 31.1 ± 16.3 |
| `dynamics.yaml` (identified steering angle as input) | grip | 0.165 ± 0.119 | 0.125 ± 0.127 | 0.520 ± 0.636 | 0.501 ± 0.402 | 16.1 ± 17.2 |
| | slip | 1.107 ± 0.708 | 0.878 ± 0.482 | 2.232 ± 1.536 | 1.210 ± 0.484 | 55.9 ± 32.1 |
| fitted single track, linear tires | grip | 0.096 ± 0.051 | 0.063 ± 0.042 | 0.146 ± 0.072 | 0.179 ± 0.061 | 4.3 ± 2.1 |
| | slip | 0.953 ± 0.725 | 0.683 ± 0.368 | 0.766 ± 0.361 | 0.849 ± 0.525 | 24.3 ± 12.4 |
| fitted single track, Pacejka | grip | 0.070 ± 0.047 | 0.042 ± 0.021 | 0.118 ± 0.032 | 0.174 ± 0.044 | 3.4 ± 0.5 |
| | slip | 0.251 ± 0.148 | 0.202 ± 0.092 | 0.363 ± 0.188 | 0.256 ± 0.106 | 10.3 ± 5.5 |

Commands only: table in section 1. The command-driven model is as good as the one fed with the measured wheel
speed (and better in vx on grip laps: 0.060 vs 0.070 m/s), so the drivetrain model costs nothing.

### Final model (Pacejka + actuators, commands only), all horizons

| T [s] | runs | n runs / windows | vx [m/s] | vy [m/s] | yaw rate [rad/s] | position drift [m] | heading drift [deg] | wheel speed [m/s] |
|---|---|---|---|---|---|---|---|---|
| 0.5 | grip | 7 / 1808 | 0.054 ± 0.029 | 0.037 ± 0.015 | 0.113 ± 0.030 | 0.078 ± 0.022 | 2.0 ± 0.3 | 0.051 ± 0.033 |
| 0.5 | slip | 12 / 1795 | 0.160 ± 0.100 | 0.135 ± 0.078 | 0.300 ± 0.154 | 0.099 ± 0.030 | 4.7 ± 2.6 | 0.150 ± 0.077 |
| 1.0 | grip | 7 / 1808 | 0.060 ± 0.033 | 0.041 ± 0.018 | 0.117 ± 0.033 | 0.172 ± 0.042 | 3.4 ± 0.5 | 0.052 ± 0.035 |
| 1.0 | slip | 12 / 1795 | 0.261 ± 0.161 | 0.201 ± 0.093 | 0.360 ± 0.181 | 0.262 ± 0.112 | 10.3 ± 5.6 | 0.168 ± 0.096 |
| 2.0 | grip | 7 / 1808 | 0.061 ± 0.036 | 0.043 ± 0.021 | 0.120 ± 0.035 | 0.409 ± 0.084 | 5.6 ± 0.6 | 0.049 ± 0.033 |
| 2.0 | slip | 12 / 1795 | 0.364 ± 0.228 | 0.285 ± 0.127 | 0.417 ± 0.206 | 0.786 ± 0.351 | 20.7 ± 13.3 | 0.162 ± 0.097 |

Spread across single runs at 1 s: yaw rate 0.073 (`slow_normal_2`) to 0.176 rad/s (`very_fast_normal_2`) on grip
laps, 0.15 (`launch_slick_2`) to 0.83 rad/s (`donut_normal_2`) on slip runs; position drift 0.11-0.22 m and
0.16-0.53 m. For scale: the part of the measured yaw rate between 3 and 10 Hz, which no smooth model follows, is
0.02-0.03 rad/s on grip laps and 0.06-0.11 rad/s on slip runs; velocity noise 0.01-0.02 m/s.

### Per condition, final model, horizon 1 s

| group | n runs / windows | vx [m/s] | vy [m/s] | yaw rate [rad/s] | position drift [m] | heading drift [deg] |
|---|---|---|---|---|---|---|
| grip / unsuffixed | 2 / 593 | 0.044 ± 0.012 | 0.045 ± 0.012 | 0.131 ± 0.013 | 0.161 ± 0.031 | 3.6 ± 0.3 |
| grip / normal | 3 / 694 | 0.080 ± 0.038 | 0.047 ± 0.023 | 0.125 ± 0.042 | 0.188 ± 0.037 | 3.7 ± 0.6 |
| grip / slick | 2 / 521 | 0.044 ± 0.017 | 0.028 ± 0.003 | 0.093 ± 0.011 | 0.160 ± 0.049 | 2.8 ± 0.1 |
| slip / unsuffixed | 5 / 825 | 0.200 ± 0.080 | 0.195 ± 0.054 | 0.310 ± 0.094 | 0.197 ± 0.023 | 8.1 ± 1.3 |
| slip / normal | 3 / 328 | 0.406 ± 0.204 | 0.258 ± 0.135 | 0.525 ± 0.251 | 0.391 ± 0.153 | 15.6 ± 8.4 |
| slip / slick | 4 / 642 | 0.227 ± 0.128 | 0.166 ± 0.070 | 0.298 ± 0.112 | 0.247 ± 0.038 | 9.1 ± 3.3 |

The current simulator on the same groups: yaw rate 0.55-1.73 rad/s (grip) and 2.3-2.6 rad/s (slip), position drift
0.8-1.7 m (`out/table.md`).

### Generalisation

* **Fit runs vs held-out runs**: the same within the spread (grip yaw rate 0.111 vs 0.117 rad/s, slip 0.340 vs
  0.360 rad/s at 1 s). 39 + 16 parameters on 2400 windows do not overfit.
* **Grip laps only -> slip runs** (`g2_grip`): grip laps unchanged or slightly better (yaw rate 0.114), slip runs
  2.3x worse (yaw rate 0.82 instead of 0.36 rad/s, vx 0.54 instead of 0.25 m/s, 2 s drift 1.77 instead of 0.77 m).
  Laps alone do not tell where and how the tires saturate.
* **Slip runs only -> grip laps** (`g2_slip`): slip runs slightly better (yaw rate 0.33), grip laps 1.5x worse (yaw
  rate 0.179 instead of 0.119 rad/s, 2 s drift 0.54 instead of 0.41 m). Slip data alone gets the small-slip
  stiffness and the steering zero wrong.
* The joint fit therefore gives up about 10 % on the slip runs to be right on the laps. That is the loss weighting
  (every condition x grip/slip group counts equally), not a property of the car.

### What is left

A residual network was added on top of the final command-driven model as a diagnostic: 2 x 32 tanh units (1,507
weights), inputs vx, vy, r, steering angle, wheel speed, wheel slip speed, a_x and the condition, output added to the
three accelerations, physical parameters frozen, same rollout loss, same fit runs (`e_res`). Held-out errors at 1 s:

| | runs | vx [m/s] | vy [m/s] | yaw rate [rad/s] | position drift [m] | 2 s position drift [m] |
|---|---|---|---|---|---|---|
| physical model | grip | 0.060 ± 0.033 | 0.041 ± 0.018 | 0.117 ± 0.033 | 0.172 ± 0.042 | 0.409 ± 0.084 |
| + residual net | grip | 0.053 ± 0.025 | 0.042 ± 0.020 | 0.113 ± 0.029 | 0.162 ± 0.035 | 0.378 ± 0.067 |
| physical model | slip | 0.261 ± 0.161 | 0.201 ± 0.093 | 0.360 ± 0.181 | 0.262 ± 0.112 | 0.786 ± 0.351 |
| + residual net | slip | 0.213 ± 0.116 | 0.176 ± 0.080 | 0.309 ± 0.138 | 0.224 ± 0.087 | 0.648 ± 0.237 |

So up to 12 % of the remaining error on grip laps and 12-18 % on slip runs is a static function of the instantaneous
state that the physical model misses. The rest is not: unmodelled states, run-to-run changes (steering zero),
ground-truth error, and the divergence of two nearby trajectories in a spin. The residual network is not part of
the export; `out/final/pac_cmd_res.pt` is kept for reference.

### Figures (`out/fig/`)

* `overlay_fast_normal_2.png` (grip) and `overlay_spin_2.png` (slip): real vs current simulator vs kinematic vs fitted
  model, 2 s rollouts restarted from the measured state. More: `overlay_slow_normal_2`, `overlay_fast_2`,
  `overlay_very_fast_normal_2`, `overlay_overshoot_slick_2`, `overlay_donut_slick_2`, `overlay_donut_normal_2`.
* `openloop_launch_2.png`, `openloop_launch_normal_2.png`, `openloop_launch_slick_2.png`, `openloop_fast_normal_2.png`:
  **one** 8 s simulation from commands only (launch, wheel spin, braking with locked wheels, the motor current).
* `error_vs_horizon.png`, `tire_curves.png`, `steering.png`.

### Replay of the recorded commands with resets (`replay_real_commands.py`, 2026-11-14)

The recorded VESC commands of the held-out runs drive the model, which is reset to the measured state every T seconds.
Results: `$SIM2REAL_RESULTS/2026-11-14-replay-real-commands/`.
* End-of-window position error, mean (p90): T = 2 s grip 0.41 m (0.73), slip 0.79 m (1.63); T = 5 s grip 1.31 m (2.48),
  slip 3.47 m (7.19). A whole grip lap fully open loop: 1.1 m after 5 s, 3.5 m after 10 s, 10.9 m after 45 s.
* 5 ms steps (the simulator) and 10 ms steps (the fit) give the same errors.
* A per-run steering zero, fitted on the first 20 % of a run and scored on the rest, only works on the three slow laps
  (enough quasi-kinematic samples): 5 s error 1.22 -> 0.48 m. Fast laps and slip runs do not give a credible zero
  from 20 % of the run.
* The run-to-run trims do not follow the turning direction (correlation with the mean yaw rate -0.19; donuts move the
  zero to the left whichever way they turn), so this data does not show the hysteresis expected from linkage play.

### Slip detection from the motor current and wheel speed (`slip_from_current.py`, 2026-11-14)

Apparent mass seen by the motor, `m_app = eta * F_A * i_acc / a_w` (VESC only; ground truth only to score).
Results: `$SIM2REAL_RESULTS/2026-11-14-slip-from-current/`.
* Physically `m_app ~ k m + m a_x / a_w`: it sees slip *growing* (wheel accelerating faster than the body), not the
  slip state. Driving-side AUC 0.53 against |v_w - v_x| > 0.3 m/s, 0.73 against "slip growing".
* Launch wheel spin is caught with a causal filter: taped tires 10/10 at 4 kg with no delay, slick +0.09 s; normal tires
  do not spin past the VESC setpoint ramp (25,100 ERPM/s), which caps m_app at about 2.6 kg (taped) / 4.4 kg (slick).
* Usable bandwidth about 2 Hz (50 Hz VESC, tire relaxation). Braking side: many false alarms in corners (cornering
  drag without brake current). Grip-lap driving-side firings: 3.1/min at 2.5 kg, all shorter than 0.15 s.

## 7. Export

* `out/vehicle_params.yaml` (same content in `.json`):
  * `f1tenth_gym`: one block per condition with the keys of `stack_master/config/SIM/dynamics.yaml`. That model has
    linear tires, so `mu * C_S` is set to the fitted small-slip stiffness and `mu` to the mean peak friction; it
    cannot saturate, whatever the numbers. `ackermann_command_to_real` gives the correction of the commands that is
    needed in addition (steering scale and offset, speed scale).
  * `model`: the full set (geometry, IMU lever arm, steering, tires per condition, ERPM per m/s, drivetrain) with SI
    units, read by `single_track_model.py`.
  * `actuator_analysis`, `uncertainty` (bootstrap over runs), `meta`.
* `single_track_model.py`: `SingleTrackModel(path, condition).step(state, (cmd_erpm, servo), dt)`; state is a dict
  (documented in the file), works for N cars in parallel with numpy arrays. `from_ackermann(speed, steer)` applies the
  car's `vesc.yaml` gains. `imu_velocity()` / `imu_pose()` give the output in the frame of the dataset's ground truth.
  It reproduces the PyTorch rollouts: max difference over 1.5 s windows is below 0.0006 m/s (vx, vy, wheel speed)
  and 0.002 rad/s (yaw rate), checked by `export.py`. Step it at 10 ms or a multiple of it (the step of the
  identification; 20 ms is bit-identical). Smaller steps are sub-stepped as given and change the stiff controller /
  wheel loop slightly: up to 0.08 m/s at 5 ms and 0.13 m/s at 2.5 ms in a launch-steer-brake test.
* Not exported: the per-run steering trims and the residual network.

## 8. What the data cannot tell, and assumptions

* **CG position, CG height, wheelbase**: not measured and not identifiable from motion. Assumed: L = 0.33 m,
  lf / lr = 0.1587 / 0.1713 m (f1tenth). h is an effective value.
* **Mass**: not identifiable from motion; estimated 4.8 kg from the motor current. **Confirmed on 2026-11-12: the
  user stated that the car weighs 4.8 kg.**
* **Conditions**: **stated by the user on 2026-11-12: the three conditions are three tire sets.**

  | key in the files | run names | tire | peak lateral acceleration found here |
  |---|---|---|---|
  | `normal` | `*_normal_*` | the tires with the best grip | 1.0-1.2 g |
  | `slick` | `*_slick_*` | slippery, but more grip than the taped tires | 0.6 g |
  | `unsuffixed` (alias `taped`) | no suffix | tires covered with paper tape to make them as slippery as possible | 0.38 g |

  Not known: which tire the tape was put on (the taped set rolls 3.8 % further per motor revolution than `normal`: 3059 against 3176 ERPM per m/s),
  and whether the floor was the same for the three blocks.
* **IMU position**: identified 0.27 m ahead of the rear axle and 0.03 m to the right, given the assumed lr.
* **Front / rear friction split** on the high-grip set: model dependent (section 5).
* **High-grip drifting**: single track + one patch term; yaw-rate error 1.7x that of the other slip groups on
  average (0.53 vs 0.30-0.31 rad/s at 1 s), `donut_normal_2` 2.7x.
* **Low-speed transients on the low-grip set**: yaw-rate swings after quick steering reversals are under-predicted
  (seen in `slow_2` at 2.9 m/s: measured -0.68 rad/s, model and kinematics -0.3 rad/s). Relaxation length does not
  explain it. Steering compliance or roll dynamics were not modelled.
* **Steering zero** moves by 0.3 deg (std) between runs; a simulator has one.
* **Braking limits of the VESC** (P limit when braking, battery regen limit) are poorly determined: ± 11 A in the
  open-loop analysis, 77-104 A / 7-15 A across the command-mode refits. The minimum ERPM (950) and the start value of
  the regen limit (15 A) were set by hand from the open-loop analysis (989 ± 27 ERPM; regen limit anywhere from 8 A
  to not active) and stay there in the final fit (the threshold has no gradient, the limit is rarely active).
* **Above 7.7 m/s, above 100 A**: no data; reverse driving only in a few short segments. `v_switch` and `v_max` in
  the gym block are extrapolated from the back-EMF constant, not measured.
* **Ground truth** uses the same IMU as the gyro signal here, and is unverified in spins. The yaw rate is the raw
  gyro, so it is independent of GLIM; vx and vy are not.
* **Slopes, bumps, tire wear and temperature, battery voltage** (14.5-16.7 V in the data): not modelled.
* The fit used all three conditions in one loss; a simulator must be told which tire set it is.

## 9. How others do it, and why this approach

Checked sources (abstract or the cited section read; "search summary" = only a search-engine summary was read):

* **ForzaETH race stack** ([arXiv:2403.11784](https://arxiv.org/abs/2403.11784), section 7.3.1 read): mass by scale,
  lf/lr by balancing, CG height, Izz by bifilar pendulum; per-axle Pacejka from **steady-state cornering** (constant
  3/4/5 m/s, steering ramp 0.02 rad/s), nonlinear least squares with outlier rejection. Needs a 10 m x 5 m free area
  and a dedicated experiment; no transient, no combined slip, no actuator model.
* **On-track system identification in under a minute** ([arXiv:2411.17508](https://arxiv.org/abs/2411.17508), abstract
  read; code `ForzaETH/On-Track-SysID`): a neural network learns the error of a nominal model from ~30 s of lap data,
  the corrected model generates virtual steady-state data, Pacejka parameters are fitted to those, iterated.
  One-step prediction RMSE 3.3x lower than nonlinear least squares under noise.
* **Vision-augmented on-track identification** ([arXiv:2603.09399](https://arxiv.org/abs/2603.09399), abstract read):
  camera friction prior + sequence-model residual + derivative-free (Nelder-Mead) Pacejka extraction; CarSim data.
* **Deep Dynamics** ([arXiv:2312.04374](https://arxiv.org/abs/2312.04374), RA-L 2024; search summary): a network
  outputs the coefficients of a physical single-track model (Pacejka, drivetrain) inside bounds ("physics guard");
  full-scale Indy car data.
* **BayesRace** ([arXiv:2005.04755](https://arxiv.org/abs/2005.04755), CoRL 2020; search summary): Gaussian processes
  learn the mismatch between a simple nominal model and the car from on-board data.
* **Drifting with 3 minutes of data** ([arXiv:2306.06330](https://arxiv.org/abs/2306.06330); search summary): neural-ODE
  tire force models with a physics-respecting parameterisation replace a brush model in NMPC, full-size car.
* **Actuator network** (Hwangbo et al., [arXiv:1901.08652](https://arxiv.org/abs/1901.08652), Science Robotics 2019;
  search summary): learn the actuator (command history -> torque) from the real robot and put it into the simulator.
* **Differentiable-physics identification of an Ackermann (F1TENTH) car**
  ([arXiv:2308.03898](https://arxiv.org/abs/2308.03898)) and **multi-step prediction-error identification by
  backpropagation through the rollout** ([arXiv:2310.20567](https://arxiv.org/abs/2310.20567)); both only as search
  summaries, not read.

Why this approach here. The dataset is not steady-state (laps, launches, spins, donuts), so the ForzaETH cornering
fit does not apply, but it excites saturation and combined slip, which that fit never sees. One-step regression on
accelerations (the usual on-track route) would need the second derivative of a 10 Hz pose; a rollout loss only needs
velocities and is what a simulator is judged by. A residual network corrects a model but cannot be handed to another
simulator as parameters, so the physical parameters are fitted directly through the rollout (as in the
differentiable-simulation line of work) and a residual network is used only as a diagnostic of what is left.
The actuator chain is identified like an actuator network would be, but as a small physical model, because the VESC
reports its own current and ERPM, which makes each block (ramp, PI, current limits, thrust, wheel inertia) checkable.
