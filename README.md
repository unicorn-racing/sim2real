<!-- ur-header:start -->
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/unicorn-racing/.github/main/profile/assets/logo-dark.png">
    <img src="https://raw.githubusercontent.com/unicorn-racing/.github/main/profile/assets/logo-light.png" alt="UNICORN Racing" width="150">
  </picture>
</p>

<h1 align="center">sim2real</h1>

<p align="center"><b>Fitting the simulator to the real car: system identification, validation, and the hall twin pipeline</b></p>

<p align="center">
  <img alt="license: MIT" src="https://img.shields.io/badge/license-MIT-2ED47A?style=flat-square">
  <img alt="python: 3.12" src="https://img.shields.io/badge/python-3.12-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="PyTorch: fit" src="https://img.shields.io/badge/PyTorch-fit-EE4C2C?style=flat-square&logo=pytorch&logoColor=white">
  <img alt="status: research tools" src="https://img.shields.io/badge/status-research%20tools-FFD166?style=flat-square">
</p>

<p align="center"><b>English</b> · <a href="README.ko.md">한국어</a></p>

<p align="center"><sub><a href="https://github.com/unicorn-racing/racestack">racestack</a> · <a href="https://github.com/unicorn-racing/pitwall">pitwall</a> · <a href="https://github.com/unicorn-racing/lidar2d-slam">lidar2d-slam</a> · <a href="https://github.com/unicorn-racing/ur-isaac">ur-isaac</a> · <a href="https://github.com/unicorn-racing/sim-assets">sim-assets</a> · <b>sim2real</b> · <a href="https://github.com/unicorn-racing/docs">docs</a></sub></p>

<p align="center">
  <img src="docs/img/sysid.gif" alt="real car vs simulator models" width="100%">
</p>

<p align="center"><sub>black: the real car. Coloured: simulator models restarted from the measured state every 2 s. The fitted Pacejka models follow it; the old model does not.</sub></p>

<table>
<tr>
<td width="33%" valign="top">

**📈 System identification**<br>
Tire, drivetrain and steering models fitted to real driving (command → motion).

</td>
<td width="33%" valign="top">

**🎯 Same ruler**<br>
Every simulator backend is scored against the real car with the same commands and initial state.

</td>
<td width="33%" valign="top">

**🎥 Video → twin**<br>
Lidar map + phone video → the hall's geometry and textures (Blender, COLMAP).

</td>
</tr>
</table>

<!-- ur-header:end -->


Tools used to fit the simulator (`sim`) to the real car. You do not need them to run the simulator. No data is included.
Version 0.1.1-beta (split from the lab's original repository at 0.1.0-beta; the old history is in that repository; `CHANGELOG.md`).

| Folder | Contents |
|---|---|
| `sysid/` | Code that fits the vehicle models to real-car records (command → motion), and its results (`sysid/out/`). The resulting `vehicle_params*.yaml` are published to `sim`'s `ur_isaac/params/` with `python sysid/publish_params.py <sim>` (`--check` checks that they are the same) |
| `scripts/validate/` | Validation harness: scores the simulator backends (numpy model, PhysX, O3) against the real car with the same ruler, using the same commands and the same initial state |
| `scripts/closedloop/` | Compares runs in the hall, closed-loop with the stack, against the real car |
| `scripts/sensors/` | Tools that extract sensor height, mounting angle and floor returns from real-car bags |
| `scripts/scene/`, `scripts/video/`, `blender/` | Pipeline that builds the hall twin from the lidar map and phone video (Blender, COLMAP) |
| `scripts/slip/`, `compare_scan_real.py`, `fit_floor_returns.py`, `check_steer_zero.py`, `check_sensor_frames.py` | Checks of slip, scans, steering zero and sensor frames |
| `docs/validation.md`, `docs/video_pipeline.md` | Records of the methods and results |

## Result folders (`SIM2REAL_RESULTS`)

Files that are not in git (result folders of earlier runs, fitted models, prepared data) are looked up in two folders. The
environment variable comes first; if it is not set, the config file (`$SIM2REAL_CONFIG`, or else `~/.config/sim2real/paths.env`);
if that is missing, the default. The config file format is `paths.env.example` (`KEY=VALUE`; you can also `source` it in a
shell). The code is `s2r_paths.py`.

| Variable | Contents | Default |
|---|---|---|
| `SIM2REAL_RESULTS` | This project's dated result folders (`<YYYY-MM-DD>-<name>/`) | `~/sim2real_results` |
| `SIM2REAL_LOC_RESULTS` | Result folders of the 2D localization work (indoor map `2026-11-14-real-room-map/numbers.json`) | `~/localization_results` |
| `SIM2REAL_PREP` | `sysid/out/prep` of another checkout (validation harness) | none |

```bash
mkdir -p ~/.config/sim2real && cp paths.env.example ~/.config/sim2real/paths.env   # then edit it
export SIM2REAL_RESULTS=/data/sim2real_results                                      # or, to change it just once
```

The command examples in the docs (`R=$SIM2REAL_RESULTS/...`) assume this variable is in the shell
(`source ~/.config/sim2real/paths.env`). YAML files (the provenance fields of `sysid/out/vehicle_params_v2.yaml`, `prep` in
`scripts/validate/sessions/*.yaml`) write it as `${SIM2REAL_RESULTS}/<folder>`.

## Install and run

Needs UR-Isaac (repository `ur-isaac`, formerly `sim`) **0.2.0 or later**: the scripts import `ur_isaac`. The conda env of older installs (`racing-sim`) keeps working.

### With an agent

Paste this into a coding agent (Claude Code, Codex, Gemini CLI, ...):

```text
Clone https://github.com/unicorn-racing/sim2real, read README.md, and set it up on this machine following "Install and run → By hand".
Also create ~/.config/sim2real/paths.env as described in "Result folders (SIM2REAL_RESULTS)".
Then check it with: python sysid/publish_params.py <path to your sim checkout> --check
Ask before using sudo.
```

The agent gets `sim` and `sim-assets`, builds the environment with `sim`'s `install.sh`, creates the result-folder config file,
and runs the check. The check prints `same` or `DIFFERENT` for each of the two `vehicle_params*.yaml` files. All should be `same`.
The real-car data is only on the lab server, so the agent cannot fetch it.

### By hand

- `sim` (package `ur_isaac`: RacingSim, car and sensor configs, single-track model, O3 tire module, hall and duct worlds) and its asset bundle (`sim-assets`). Run in the environment built by `sim`'s `install.sh`
- The fitting code uses a PyTorch environment; the video pipeline uses a separate Blender 5.2 and COLMAP environment
- The real-car data (ROS 1 bags, converted npz) is only on the lab server

## Notes (to clean up before publishing)

- The scripts' default data locations are relative to the user folder (`~`, `os.path.expanduser`). Real-car data (`~/Dataset/...`, `~/imu_odometry/...`) is not included; pass your own locations as options. Keep this as a private repository only.
- The single-track model exists only once, in `sim`'s `ur_isaac/sim/single_track_model.py`. `sysid/single_track_model.py` re-exports it.
