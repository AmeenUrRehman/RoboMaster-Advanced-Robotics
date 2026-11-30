# Assignment 4 (Project Phase 4): EKF localization with odometry and the bearing to a tag

Platform: DJI RoboMaster EP Core, Ubuntu 24.04, DJI `robomaster` Python SDK over USB (RNDIS), OpenCV 4.6 (AprilTag `tag36h11` from `cv2.aruco`).

## What it does
The robot drives **1.50 m in a straight line** past an upright AprilTag (Tag 3, 15 cm) standing at a known place beside the path, ahead of the robot and to its left. An extended Kalman filter estimates its position and heading:

| Step | Equation | Source |
|---|---|---|
| State | `x = [px, py, θ, v, ω]`, world frame: origin = chassis centre at the start, x along the path, y left | 11A |
| Predict mean | `μ̄ = f(μ, u)`: unicycle Euler step, `u` = commanded acceleration | 11A |
| Predict covariance | `P̄ = F P Fᵀ + Q` | **13B.3** |
| Wheel reading | `z = [v_odom, ω_odom]` from the 4 ESC speeds, `H = [0 0 0 1 0; 0 0 0 0 1]` | 11B |
| Bearing reading | `φ = atan2(my − cy, mx − cx) − θ` (camera `c` ahead of the centre), `H_φ = [Δy/q, −Δx/q, −1 − c(…)/q, 0, 0]` | 12A |
| Innovation | `e = wrap(z − h(μ̄))` | 12B |
| Gain | `S = H P̄ Hᵀ + R`,  `K = P̄ Hᵀ S⁻¹` | **13A.4** |
| Correction | `μ = μ̄ + K e`,  `P = P̄ − K H P̄` (no shrink factor) | **13A.5** |

**Odometry alone** (the comparison method) integrates the same wheel `(v, ω)` with the same unicycle, without the camera.

`Q` and `R` (in `config/experiment.json`, justified in the report, section 3):
`Q`: slip along / across the heading `1.5e-4` / `4e-5` m² per m, heading random walk `3e-4` rad² per m + `1e-5` rad²/s, pose floor `1e-6` m²/s, command noise σa = σα = 0.5. `R`: bearing σ = 0.5°, wheel σv = 0.01 m/s, σω = 0.02 rad/s.

## Results (9 valid trials, 28 Nov 2026)
Taped layout: tag 235 cm past the start line and 60 cm left of the floor line; robot 35 cm long, camera 9.5 cm ahead of the chassis centre. Trial 6 was declared invalid (tag moved after trial 5 and the room dark; kept in `logs/trials_invalid/`).

| | EKF | Odometry only |
|---|---|---|
| Mean position error | 4.6 cm | 4.5 cm |
| Mean \|e_x\| / \|e_y\| | 1.6 / 3.9 cm | 1.6 / 3.8 cm |
| Heading vs IMU (mean abs.) | 1.1° | 4.1° |
| Errors inside 1σ (x / y) | 8/9 / 3/9 | – |

The bearing correction removes the odometry heading drift (best case trial 7: EKF 1.2 cm vs odometry 9.2 cm), but small systematic errors in the tag position / start pose (start checks of about −2° in trials 8–10) leave a sideways bias that `P` does not contain, so `σ_y` is over-confident. With the tag where the filter expects it (start check ≈ 0°, trials 1–5, 7) the EKF beats odometry (4.4 vs 4.9 cm); an offline replay of trials 8–10 with the tag where their start bearings place it drops their EKF errors from ~5 cm to 0.2–2.5 cm (diagnostic only, not in the results table). Full discussion, Q/R choice and the optional no-propagation study: `report/report.pdf`.

Video: submitted to the official course channel.

## Layout
| Path | Purpose |
|---|---|
| `rm_ekf/models.py` | f, F, G, H_odom, h, H_φ (with the camera lever arm), wrap |
| `rm_ekf/ekf.py` | `EKF5`: predict (13B.3), updates (13A.4, 13A.5), Q, R; dead reckoning |
| `rm_ekf/tag.py` | AprilTag detection, PnP, bearing |
| `rm_ekf/robot_io.py` | `SdkIO` (real robot: camera, ESC, IMU, gimbal locked to the chassis), `SimIO` (simulator, code tests only) |
| `rm_ekf/trial.py` | one trial: WAIT → DRIVE → BRAKE → SETTLE, CSV log of every filter cycle + annotated camera video |
| `rm_ekf/replay.py` | the filter again from the logged inputs (optional study: without covariance propagation) |
| `rm_ekf/tape.py` | tape readings → true final pose in the world frame |
| `run_trials.py` | session driver: `geometry`, `check`, `odomcal`, `trials`, `tape`, `invalid`, `sim`, `report`, `session` |
| `scripts/analyze.py` | tables, statistics, figures, optional study → `report/` and `figures/` |
| `tests/` | 16 tests: the worked numbers of Lectures 11A–13B, tape geometry, Q rate independence, replay = online |
| `logs/` | **real robot data only**: `trials.csv`, `trials/trial_NN.csv` + `.mp4`, `session/` terminal logs |
| `sim_out/` | simulator output (never used in the report) |

## Floor setup (once)
1. **Floor line**: a straight tape line on the floor along the path, at least 2.2 m long.
2. **Start line**: a short tape across it. The robot starts with its **front armour face on the start line**.
3. **Centre marks**: a small mark at the middle of the front armour and of the rear armour (the chassis centre line). At the start both marks are exactly over the floor line, so the start pose is (0, 0, 0).
4. **Tag**: Tag 3 (`Assets/Tag3_A4_print.pdf`) upright on its stand, centre roughly at camera height, about **2.04 m past the start line and 0.40 m to the LEFT of the floor line**, turned to face the middle of the path. Do not move it during the trials.
5. Tape these and type them in with `python run_trials.py geometry` (cm):
   - chassis centre → front armour face (half the front-to-rear armour length), and → rear face
   - camera lens ahead of the front armour face (negative if behind it)
   - start line → tag centre, along the floor line
   - floor line → tag centre, sideways (left positive)

## After each trial (do not touch the robot), three tape readings in cm
- `xf`: start line → front armour centre mark, along the floor line (about 150)
- `yf`: front centre mark **left** of the floor line (right = negative)
- `yr`: rear centre mark **left** of the floor line (right = negative)

## Run
```bash
source ~/rm_setup.sh && cd ~/robomasters/assignment4
./go.sh                               # USB cable: geometry -> check -> odomcal -> 10 trials -> report, all in one
python run_trials.py tape 4 150.2 0.8 -0.3   # fix / enter tape values later (cm)
python run_trials.py invalid 4 "tag knocked" # discard a bad trial, the number is reused
python run_trials.py report           # rebuild tables, figures and report/report.pdf
python run_trials.py sim --n 6        # simulator check of the code (sim_out/)
python -m pytest -q tests
```
The session skips finished steps, so after an interruption run `./go.sh` again.

## Live demonstration
`./demo.sh` (USB): check -> one live run -> plot; `./demo.sh again` for another run. Demo runs are saved in `logs/demo/`, never in the graded `logs/trials/`. Guide with setup checklist, talking points and Q&A: `demo/demo_guide.pdf`.
