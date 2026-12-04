# Project Phase 5: Mapping Three Tags Using Bearing and Range

SCE 672 Advanced Robotics, KFUPM. Ameen Ur Rehman (202527430). Instructor: Prof. Aamer Iqbal Bhatti.

A DJI RoboMaster EP Core estimates the positions of three tags on one board, and the three tag-to-tag
distances, from:
- camera bearings taken at the start and at halfway;
- one time-of-flight (ToF) range to the board;
- the odometry of a straight drive by half of that range.

The estimator is the four-state Kalman filter of the brief, `x = (D, s, y2, y3)`, written step by step
(K6 to K29).

## Session of 2026-12-04/05: what was different

- **Range from the camera.** The ToF module was not detected (all four slots read 0), so `range_source` is `camera`:
  r = α · 0.150 m / (Tag 1 width in pixels), at the lens (Δx = 0). See `rm_map/robot_io.py: CameraRange`.
- **Auto-aim.** Before each trial the robot turns on the spot until Tag 1 is within 0.4° of the picture centre (`run5.py: aim_at_tag1`).
- **Layout as built.** Tags on separate furniture at one taped distance, D = 2.40 m; tape after the trials: d12 = 46, d13 = 60, d23 = 106 cm.
- **Results (5 trials).** Mean signed errors: d12 +27 mm, d13 −30 mm, d23 −3 mm. The report discusses why (Section 7.2).
- **Changes after the session:** one stale picture removed from N3 (σ_rel = √2/α); N6 linear range fit rejected (no correction, σ_r = 5 %).
  Both are explained in the report.

## Layout

```
                                         |  Tag 2   (y2 = +0.60 m, left)
 camera at the start (0,0) ---- halfway ---- Tag 1   (D = 2.40 m ahead)
                                         |  Tag 3   (y3 = -0.45 m, right)
```

- Tags: AprilTag `tag36h11`, IDs 1, 2 and 3, with a 150 mm black square. The print files are in
  `../Assets/Tag{1,2,3}_A4_print.pdf`.
- Board: one flat, matt board at least 1.2 m wide, square to the path.
- Frame (K1): the origin is the camera lens at the start, +x points through Tag 1 and +y to the left.
- Range: the ToF sensor sits Δx ahead of the camera, so `D_r = r + Δx` (K2).

## Run on the robot

```bash
./go.sh          # USB cable (default); ./go.sh wifi for the robot's access point
```

`run5.py session` runs the steps in order. Each step can also be run alone with `python run5.py <step>`.

| step | what it does |
|---|---|
| `geometry` | taped robot offsets: sensor ahead of the camera, sensor height (the beam hits the floor at 5.7 × height) |
| `check` | robot at the start: all three tags identified, Tag 1 bearing within ±3°, ToF reading |
| `alpha` | measures the camera constant α by turning the robot ±12° (IMU) in front of Tag 1 |
| `noise-bearing` | N3–N5: robot parked at halfway, 220 pictures, σ_rel = max sd(β_i − β_1), at least √2/α |
| `noise-range` | N6: three taped sensor-to-board distances, 50 readings each, bias removed, σ_r = largest error left |
| `noise-travel` | N7: three taped drives of D/2, σ_s = RMS(odometry − tape), better of SDK / wheel odometry |
| `trial` | start burst + 50 ranges, drive D_r/2 with heading hold, halfway burst, estimate (repeat 5×) |
| `tape` | tag-to-tag tape distances, entered only after all trials and never given to the filter |
| `report` | estimates, errors, figures, `report/report.pdf` |

## Offline

```bash
python -m pytest                 # the worked example of the brief, reproduced number by number (10 tests)
python run5.py sim               # the whole session on the simulator -> sim_out/ (test only)
python scripts/sensitivity.py    # effect of a turned board, sideways drift, wrong alpha, range bias ...
python run5.py report            # rebuild the report from logs/
```

## Files

- `rm_map/kf.py`: the filter. `initialise` (K7–K10), `predict` (K11), `update` (K12–K24), `pairwise` (K25–K26),
  `summary` (K27–K28) and `ellipse_95` (K29).
- `tests/test_worked_example.py`: reproduces every number of the brief's worked example, including the
  1/10/100-pass table.
- `rm_map/tags.py`: AprilTag identification and the bearing `β = arctan((u0 − u)/α)`, where u is the centre of
  the square (the intersection of its diagonals).
- `rm_map/robot_io.py`: SDK interface (camera, ToF, IMU, SDK position, wheel speeds, DJI marker recognition)
  and the simulator.
- `rm_map/actions.py`: bursts, range readings, the straight half-distance drive and the annotated video.
- `run5.py`: the session. `scripts/analyze.py` builds the report numbers and figures; `scripts/sensitivity.py`
  computes the model-assumption effects.
- `logs/`: raw data of every calibration run and trial (pixel columns, ranges, odometry, videos).
- `report/`: the LaTeX report.
- `guide/setup_guide.pdf`: floor layout and session checklist.
