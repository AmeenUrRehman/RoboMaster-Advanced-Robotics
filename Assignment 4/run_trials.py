#!/usr/bin/env python3
"""Phase 4 robot session driver.  Every number written to logs/ comes from the robot and the tape measure.

    source ~/rm_setup.sh && cd ~/robomasters/assignment4
    python run_trials.py geometry         # type in the taped layout (tag position, robot dimensions)
    python run_trials.py check            # link, battery, camera, gimbal, live bearing vs the expected one (no motion)
    python run_trials.py odomcal          # wheel-encoder signs + omega scale: short drive forward and a small turn
    python run_trials.py trials --n 10    # the measured trials (logs/trials/ + logs/trials.csv)
    python run_trials.py tape 4 150.2 0.8 -0.3   # final pose of trial 4: xf, yf, yr in cm (see rm_ekf/tape.py)
    python run_trials.py invalid 4 "tag knocked"  # move a bad trial to logs/trials_invalid/
    python run_trials.py sim --n 10       # the same code on the simulator (sim_out/, never logs/)
    python run_trials.py report           # analysis, figures, optional study, report PDF from the real logs
    python run_trials.py session          # everything above in order, skipping finished steps

Connection: --conn rndis (USB cable, robot 192.168.42.2, default) or --conn ap (robot Wi-Fi).
"""
import argparse
import csv
import datetime
import json
import math
import os
import shutil
import statistics
import sys
import time

import numpy as np

from rm_ekf import CONFIG_DIR, ROOT, load_config
from rm_ekf.models import h_bearing
from rm_ekf.tag import TagDetector
from rm_ekf.tape import true_pose
from rm_ekf.trial import run_trial

LOGS = os.path.join(ROOT, 'logs')
TRIALS_CSV = os.path.join(LOGS, 'trials.csv')
TRIAL_DIR = os.path.join(LOGS, 'trials')     # demo mode: logs/demo/ (never mixed with the graded trials)
FIELDS = ['trial', 'time', 'ok', 'reason', 'ekf_x', 'ekf_y', 'ekf_th_deg', 'sigma_x', 'sigma_y', 'sigma_th_deg',
          'odo_x', 'odo_y', 'odo_th_deg', 'xf_cm', 'yf_cm', 'yr_cm', 'true_x', 'true_y', 'true_th_deg',
          'err_ekf_x', 'err_ekf_y', 'err_ekf', 'err_odo_x', 'err_odo_y', 'err_odo', 'n_bearing', 'n_reject', 'n_odom',
          'mean_nis', 'duration_s', 'loop_hz', 'detect_rate_moving', 'pitch_deg', 'battery_pct']


def say(msg, colour='33'):
    print(f'\033[1;{colour}m{msg}\033[0m', flush=True)


def ask(prompt, default=''):
    try:
        return input(prompt)
    except EOFError:
        print()
        return default


def ask_cm(prompt, lo, hi):
    """A number in cm.  Blank = later (None)."""
    while True:
        raw = ask(f'  {prompt} [cm]: ').strip().replace(',', '.').replace('cm', '')
        if not raw:
            return None
        try:
            v = float(raw)
        except ValueError:
            print('  not a number, try again')
            continue
        if not lo <= v <= hi:
            print(f'  {v} cm is outside {lo}..{hi} cm, try again')
            continue
        return v


# ---------------------------------------------------------------------------------------------- robot connection
_SHARED = {}


def open_robot(args, cfg):
    """Connect once; in a session every step reuses the same connection."""
    if _SHARED.get('io') is not None:
        return _SHARED['io']
    from rm_ekf.robot_io import SdkIO
    n_try = 6
    for attempt in range(1, n_try + 1):
        say(f'connecting to the robot ({args.conn}) ...' + (f' attempt {attempt}/{n_try}' if attempt > 1 else ''), '36')
        try:
            io = SdkIO(cfg, args.conn, cfg['resolution'])
            break
        except Exception as e:  # noqa: BLE001
            say(f'  robot did not answer yet ({type(e).__name__}) - waiting 8 s and trying again', '33')
            if attempt == n_try:
                say('Robot not reachable. Check the USB cable / robot power, then run ./go.sh usb again.\n'
                    'Finished trials are kept.', '31')
                os._exit(1)
            time.sleep(8)
    time.sleep(1.5)
    print(f'  connected, battery {io.battery()} %, gimbal (pitch, yaw) {io.gimbal_deg()} deg')
    if getattr(args, 'keep_conn', False):
        _SHARED['io'] = io
    return io


def close_robot(args, io):
    if getattr(args, 'keep_conn', False):
        io.stop()
    else:
        io.close()


def detector(cfg):
    return TagDetector(cfg['tag_family'], cfg['tag_id'], cfg['tag_size_m'])


def save_json(name, data):
    p = os.path.join(CONFIG_DIR, name)
    old = json.load(open(p)) if os.path.exists(p) else {}
    old.update(data)
    json.dump(old, open(p, 'w'), indent=2)
    return p


# ---------------------------------------------------------------------------------------------- geometry
GEOM_ITEMS = [
    ('front_from_centre_m', 'chassis centre -> front armour face (half the front-to-rear armour length)', 10, 25),
    ('rear_from_centre_m', 'chassis centre -> rear armour face', 10, 25),
    ('lens_from_front_m', 'camera lens AHEAD of the front armour face (negative = behind it)', -20, 10),
    ('tag_along_from_start_line_m', 'start line -> tag centre, along the floor line', 100, 400),
    ('tag_left_of_path_m', 'floor line -> tag centre, sideways (LEFT positive)', -100, 100),
]


def cmd_geometry(args, cfg):
    say('Tape the layout once (cm). ENTER keeps the value shown.', '36')
    g = json.load(open(os.path.join(CONFIG_DIR, 'geometry.json')))
    for key, text, lo, hi in GEOM_ITEMS:
        cur = 100 * g[key]
        v = ask_cm(f'{text}  (now {cur:.1f})', lo, hi)
        if v is not None:
            g[key] = round(v / 100.0, 4)
    g['_measured'] = True
    g['_measured_on'] = datetime.datetime.now().isoformat(timespec='seconds')
    json.dump(g, open(os.path.join(CONFIG_DIR, 'geometry.json'), 'w'), indent=2)
    cfg = load_config()
    print_layout(cfg)


def print_layout(cfg):
    th0 = math.degrees(h_bearing([0, 0, 0, 0, 0], (cfg['tag_x_m'], cfg['tag_y_m']), cfg['cam_fwd_m']))
    th1 = math.degrees(h_bearing([cfg['path_length_m'], 0, 0, 0, 0], (cfg['tag_x_m'], cfg['tag_y_m']), cfg['cam_fwd_m']))
    print(f'  world frame: tag at ({cfg["tag_x_m"]:.3f}, {cfg["tag_y_m"]:+.3f}) m, camera {cfg["cam_fwd_m"]:.3f} m ahead '
          f'of the chassis centre, path 0 -> {cfg["path_length_m"]:.2f} m')
    print(f'  expected bearing to the tag: {th0:+.1f} deg at the start, {th1:+.1f} deg at the end (left positive)')
    if not cfg.get('_measured_flag', True):
        say('  geometry.json still holds the PLANNED layout - run "python run_trials.py geometry" after taping', '31')


# ---------------------------------------------------------------------------------------------- check
def cmd_check(args, cfg):
    io = open_robot(args, cfg)
    det = detector(cfg)
    exp = math.degrees(h_bearing([0, 0, 0, 0, 0], (cfg['tag_x_m'], cfg['tag_y_m']), cfg['cam_fwd_m']))
    try:
        t0, n, zs, tag_pitch, gp, rng, sides, vs, ws = time.monotonic(), 0, [], [], [], [], [], [], []
        while time.monotonic() - t0 < args.seconds:
            fr = io.next_frame(1.0)
            if fr is None:
                continue
            n += 1
            d = det.detect(fr[1], cfg['K'])
            g = io.gimbal_deg()
            gp.append(g[0])
            _, _, v, w = io.odom()
            vs.append(v), ws.append(w)
            if d is not None:
                zs.append(math.degrees(d.bearing_rad(math.radians(cfg['camera_pitch_deg']))))
                tag_pitch.append(math.degrees(d.pitch_rad))
                rng.append(d.range), sides.append(d.side_px)
                if len(zs) % 15 == 1:
                    print(f'  frame {n:4d}: bearing {zs[-1]:+6.2f} deg (expected {exp:+.2f})  range {d.range:.3f} m  '
                          f'side {d.side_px:.0f} px  tag-pitch {tag_pitch[-1]:+.1f}  gimbal {g[0]:+.1f}/{g[1]:+.1f} deg')
        dt = time.monotonic() - t0
        ok = n > 0 and len(zs) > 0.8 * n
        print(f'  {n} frames in {dt:.1f} s ({n / dt:.1f} fps), tag in {len(zs)} frames, fallback detector {det.n_fallback}x')
        print(f'  wheel odometry at rest: v {np.mean(vs):+.4f} m/s, omega {np.mean(ws):+.4f} rad/s; battery {io.battery()} %')
        if zs:
            med = statistics.median(zs)
            print(f'  bearing median {med:+.2f} deg, std {statistics.pstdev(zs):.3f} deg, expected {exp:+.2f} deg '
                  f'-> difference {med - exp:+.2f} deg')
            gpm = float(np.nanmedian(gp)) if np.isfinite(gp).any() else float('nan')
            tpm = statistics.median(tag_pitch)
            print(f'  camera pitch: gimbal says {gpm:+.1f} deg (up +), the tag says {tpm:+.1f} deg down')
            if math.isfinite(gpm):
                p = save_json('camera.json', {'camera_pitch_deg': round(-gpm, 2), '_source': 'gimbal pitch at check',
                                              'bearing_std_deg_at_rest': round(statistics.pstdev(zs), 4),
                                              'bearing_minus_expected_deg': round(med - exp, 3)})
                print(f'  saved {os.path.relpath(p, ROOT)}')
            if abs(med - exp) > cfg['start_check_deg']:
                say(f'  WARNING: bearing differs from the layout by {med - exp:+.1f} deg - check the robot on the '
                    f'start mark, the tag position and geometry.json', '31')
        say('CHECK OK' if ok else 'CHECK: tag not seen reliably - check light, aim and tag ID', '32' if ok else '31')
        return ok
    finally:
        close_robot(args, io)


# ---------------------------------------------------------------------------------------------- odometry calibration
def cmd_odomcal(args, cfg):
    """Identify which way each ESC counts and which side it is on, from a 0.3 m forward drive and a small turn,
    and scale the wheel omega to the gyro.  The robot moves: give it 50 cm of free floor ahead."""
    io = open_robot(args, cfg)
    say('ODOMETRY CHECK: the robot drives 0.3 m forward, turns 30 deg left and 30 deg back.', '36')
    ask('  Free floor ahead? ENTER = go ')

    def record(vx, wz_dps, secs):
        """Drive for secs, then stand 1 s.  Returns the steady-state rpm samples, all (t, rpm) samples, the IMU
        yaw change (SDK: clockwise positive) and the SDK position change over the whole record."""
        steady, allr, t0 = [], [], time.monotonic()
        yaw0, pos0 = io.yaw_deg(), io.sdk_xy()
        while time.monotonic() - t0 < secs + 1.0:
            moving = time.monotonic() - t0 < secs
            if moving:
                io.ep.chassis.drive_speed(x=vx, y=0.0, z=wz_dps, timeout=0.5)
            else:
                io.stop()
            time.sleep(0.05)
            t = time.monotonic() - t0
            allr.append((t, io.rpm()))
            if 0.6 < t < secs:                        # skip the start-up transient
                steady.append(io.rpm())
        pos1 = io.sdk_xy()
        return np.array(steady, float), allr, io.yaw_deg() - yaw0, (pos1[0] - pos0[0], pos1[1] - pos0[1])

    from rm_ekf.robot_io import wheel_body_rates
    try:
        fwd, _, _, dpos = record(0.15, 0.0, 2.0)
        # SDK z positive = clockwise; -15 deg/s = anticlockwise (left)
        left, left_all, dyaw, _ = record(0.0, -15.0, 2.0)
        record(0.0, 15.0, 2.0)
    finally:
        io.stop()
    mf, ml = fwd.mean(0), left.mean(0)
    sign = [int(np.sign(x)) or 1 for x in mf]
    # turning left (anticlockwise): right wheels roll forward
    side = [1 if np.sign(ml[i]) * sign[i] > 0 else -1 for i in range(4)]
    print(f'  ESC rpm, forward 0.15 m/s: {np.round(mf, 1)}   turning left: {np.round(ml, 1)}')
    print(f'  esc_sign {sign} (config had {cfg["esc_sign"]}),  esc_side {side} (config had {cfg["esc_side"]})')
    c2 = dict(cfg, esc_sign=sign, esc_side=side, omega_scale=1.0, rpm_scale=1.0, rpm_deadband=0)
    v_f = wheel_body_rates(list(mf), c2)[0]
    rpm_scale = 1.0
    if not 0.6 < v_f / 0.15 < 1.6:
        rpm_scale = 0.15 / v_f
        say(f'  wheel speed {v_f:.4f} m/s for a 0.15 m/s command - the ESC unit is not wheel rpm; '
            f'rpm_scale = {rpm_scale:.4f}', '33')
    c2['rpm_scale'] = rpm_scale
    # wheel omega integrated over the whole left turn (start-up and stop included) against the IMU yaw change
    ang_wheel, tp = 0.0, 0.0
    for t, rpm in left_all:
        ang_wheel += wheel_body_rates(rpm, c2)[1] * (t - tp)
        tp = t
    ang_imu = -math.radians(dyaw)
    k_w = ang_imu / ang_wheel if abs(ang_wheel) > 1e-3 else 1.0
    print(f'  forward: wheel v {rpm_scale * v_f:.4f} m/s (command 0.15), SDK moved {math.hypot(*dpos):.3f} m in 2 s')
    print(f'  left turn: wheels say {math.degrees(ang_wheel):+.1f} deg, IMU {math.degrees(ang_imu):+.1f} deg -> omega_scale {k_w:.3f}')
    if not 0.6 < k_w < 1.6:
        say('  omega_scale far from 1 - not saved; check the turn ran freely', '31')
        k_w = 1.0
    p = save_json('odom.json', {'esc_sign': sign, 'esc_side': side, 'omega_scale': round(k_w, 4),
                                'rpm_scale': round(rpm_scale, 5),
                                '_source': f'odomcal {datetime.datetime.now().isoformat(timespec="seconds")}',
                                '_rpm_forward': [round(x, 2) for x in mf], '_rpm_left': [round(x, 2) for x in ml],
                                '_imu_dyaw_deg': round(dyaw, 2)})
    say(f'  saved {os.path.relpath(p, ROOT)}', '32')
    close_robot(args, io)


# ---------------------------------------------------------------------------------------------- trials
def load_rows():
    return list(csv.DictReader(open(TRIALS_CSV))) if os.path.exists(TRIALS_CSV) else []


def save_rows(rows):
    os.makedirs(LOGS, exist_ok=True)
    with open(TRIALS_CSV, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in sorted(rows, key=lambda r: r['trial']):
            w.writerow({k: r.get(k, '') for k in FIELDS})


def fill_errors(r, cfg):
    if r.get('xf_cm') in (None, ''):
        return r
    tx, ty, tth = true_pose(float(r['xf_cm']), float(r['yf_cm']), float(r['yr_cm']), cfg)
    r.update(true_x=f'{tx:.4f}', true_y=f'{ty:.4f}', true_th_deg=f'{math.degrees(tth):.2f}')
    for k in ('ekf', 'odo'):
        ex, ey = float(r[f'{k}_x']) - tx, float(r[f'{k}_y']) - ty
        r.update({f'err_{k}_x': f'{ex:.4f}', f'err_{k}_y': f'{ey:.4f}', f'err_{k}': f'{math.hypot(ex, ey):.4f}'})
    return r


def print_errors(r):
    if r.get('err_ekf'):
        print(f'  true centre ({float(r["true_x"]):.3f}, {float(r["true_y"]):+.3f}) m, heading {float(r["true_th_deg"]):+.1f} deg')
        print(f'  error EKF   x {100 * float(r["err_ekf_x"]):+.1f}  y {100 * float(r["err_ekf_y"]):+.1f}  |e| '
              f'{100 * float(r["err_ekf"]):.1f} cm   (1-sigma x {100 * float(r["sigma_x"]):.1f}, y {100 * float(r["sigma_y"]):.1f} cm)')
        print(f'  error odom  x {100 * float(r["err_odo_x"]):+.1f}  y {100 * float(r["err_odo_y"]):+.1f}  |e| '
              f'{100 * float(r["err_odo"]):.1f} cm')


def ask_tape(cfg):
    say('  Do NOT move the robot. Tape the final pose (cm), see the README:')
    xf = ask_cm('xf  start line -> front armour face, along the floor line', 50, 300)
    if xf is None:
        return None
    yf = ask_cm('yf  front armour centre mark LEFT of the floor line (right = negative)', -30, 30)
    yr = ask_cm('yr  rear armour centre mark LEFT of the floor line (right = negative)', -30, 30) if yf is not None else None
    if yr is None:
        return None
    if ask(f'  xf {xf} cm, yf {yf:+} cm, yr {yr:+} cm. Correct? [Y/n]: ', 'y').strip().lower() not in ('', 'y', 'yes'):
        return ask_tape(cfg)
    return xf, yf, yr


def run_series(args, cfg):
    if not cfg.get('_measured_flag', True):
        say('WARNING: geometry.json is the planned layout, not taped. Run "python run_trials.py geometry" first.', '31')
        if ask('  continue anyway? [y/N]: ', 'n').strip().lower() != 'y':
            return
    out_dir = TRIAL_DIR
    rows = load_rows()
    first = args.start or (max([int(r['trial'][-2:]) for r in rows] + [0]) + 1)
    io = open_robot(args, cfg)
    det = detector(cfg)
    print_layout(cfg)
    try:
        for i in range(first, first + args.n):
            name = f'trial_{i:02d}'
            say(f'\n=== {name} ===')
            ask('  Robot on the START mark (front face on the start line, both centre marks over the floor line). '
                'Phone video running. ENTER = go, Ctrl-C = quit ')
            res = run_trial(io, cfg, det, out_dir, name, video=True, echo=print)
            res['time'] = datetime.datetime.now().isoformat(timespec='seconds')
            res['battery_pct'] = io.battery()
            print(f'  result: {"OK" if res["ok"] else "ABORTED"} {res["reason"]}')
            print(f'  EKF   ({res["ekf_x"]:.4f}, {res["ekf_y"]:+.4f}) m, th {res["ekf_th_deg"]:+.2f} deg, 1-sigma x '
                  f'{100 * res["sigma_x"]:.2f} y {100 * res["sigma_y"]:.2f} cm | {res["n_bearing"]} bearings used, '
                  f'{res["n_reject"]} gated, NIS mean {res["mean_nis"]:.2f}')
            print(f'  odom  ({res["odo_x"]:.4f}, {res["odo_y"]:+.4f}) m, th {res["odo_th_deg"]:+.2f} deg | '
                  f'{res["loop_hz"]:.1f} Hz loop, tag seen in {100 * res["detect_rate_moving"]:.0f}% of moving frames')
            if not res['ok']:
                for ext in ('.csv', '.mp4'):
                    src = os.path.join(out_dir, name + ext)
                    if os.path.exists(src):
                        os.makedirs(os.path.join(LOGS, 'trials_aborted'), exist_ok=True)
                        os.replace(src, os.path.join(LOGS, 'trials_aborted', f'{name}_{int(time.time())}{ext}'))
                say('  not counted - fix the cause and run it again', '31')
                break
            r = {k: (f'{v:.6f}' if isinstance(v, float) else v) for k, v in res.items()}
            tp = ask_tape(cfg)
            if tp is not None:
                r.update(xf_cm=tp[0], yf_cm=tp[1], yr_cm=tp[2])
            r = fill_errors(r, cfg)
            rows = [x for x in rows if x['trial'] != name] + [r]
            save_rows(rows)
            print_errors(r)
            if tp is None:
                say(f'  tape later with:  python run_trials.py tape {i} XF YF YR   (cm)', '33')
    except KeyboardInterrupt:
        print('\n  stopped by user')
    finally:
        close_robot(args, io)


def cmd_tape(args, cfg):
    rows = load_rows()
    name = f'trial_{int(args.trial):02d}'
    for r in rows:
        if r['trial'] == name:
            r.update(xf_cm=args.vals[0], yf_cm=args.vals[1], yr_cm=args.vals[2])
            fill_errors(r, cfg)
            save_rows(rows)
            print(f'{name}: xf {args.vals[0]} yf {args.vals[1]:+} yr {args.vals[2]:+} cm')
            print_errors(r)
            return
    print(f'{name} not found in {TRIALS_CSV}')


def cmd_invalid(args, cfg):
    rows = load_rows()
    name = f'trial_{int(args.trial):02d}'
    keep = [r for r in rows if r['trial'] != name]
    if len(keep) == len(rows):
        print(f'{name} not found')
        return
    d = os.path.join(LOGS, 'trials_invalid')
    os.makedirs(d, exist_ok=True)
    stamp = int(time.time())
    for ext in ('.csv', '.mp4'):
        src = os.path.join(TRIAL_DIR, name + ext)
        if os.path.exists(src):
            shutil.move(src, os.path.join(d, f'{name}_{stamp}{ext}'))
    bad = [r for r in rows if r['trial'] == name][0]
    with open(os.path.join(d, 'invalid.csv'), 'a', newline='') as fh:
        csv.writer(fh).writerow([name, stamp, args.reason or '', json.dumps(bad)])
    save_rows(keep)
    print(f'{name} moved to logs/trials_invalid/ ({args.reason}); the next "trials" run reuses the number')


# ---------------------------------------------------------------------------------------------- sim and report
def cmd_sim(args, cfg):
    from rm_ekf.robot_io import SimIO
    out_dir = os.path.join(ROOT, 'sim_out')
    det = detector(cfg)
    rows = []
    for i in range(1, args.n + 1):
        io = SimIO(cfg, seed=i)
        res = run_trial(io, cfg, det, out_dir, f'sim_{i:02d}', video=False, echo=lambda *_: None)
        tx, ty, _ = io.true_pose()
        ee = math.hypot(res['ekf_x'] - tx, res['ekf_y'] - ty)
        eo = math.hypot(res['odo_x'] - tx, res['odo_y'] - ty)
        rows.append((ee, eo))
        print(f'SIM {i:02d}: {"OK" if res["ok"] else res["reason"]:<4} true ({tx:.3f},{ty:+.3f})  EKF err {100 * ee:4.1f} cm '
              f'(sx {100 * res["sigma_x"]:.1f}, sy {100 * res["sigma_y"]:.1f})  odom err {100 * eo:4.1f} cm  '
              f'{res["n_bearing"]} bearings, NIS {res["mean_nis"]:.2f}')
    print(f'SIMULATION ONLY: mean EKF {100 * statistics.mean(r[0] for r in rows):.2f} cm, odom '
          f'{100 * statistics.mean(r[1] for r in rows):.2f} cm over {len(rows)} runs -> {out_dir}')


def cmd_report(args, cfg):
    py, sc = sys.executable, os.path.join(ROOT, 'scripts')
    rc = os.system(f'{py} {sc}/analyze.py')
    tect = os.path.expanduser('~/tools/tectonic/tectonic')
    rep = os.path.join(ROOT, 'report')
    if os.system(f'cd "{rep}" && {tect} -X compile --only-cached report.tex > /dev/null 2>&1') != 0:
        os.system(f'cd "{rep}" && {tect} -X compile report.tex 2>&1 | grep -E "error|Writing"')
    say('report/report.pdf rebuilt' if rc == 0 else 'analysis failed - see above', '32' if rc == 0 else '31')


def cmd_session(args, cfg):
    say('STEP 1/5  layout (tape measure)', '36')
    if not cfg.get('_measured_flag', True) or ask('  geometry taped already. Re-enter it? [y/N]: ', 'n').strip().lower() == 'y':
        cmd_geometry(args, cfg)
        cfg = load_config()
    say('STEP 2/5  check (robot does not move)', '36')
    args.seconds = 8.0
    if not cmd_check(args, cfg):
        if ask('  tag not reliable. Continue anyway? [y/N]: ', 'n').strip().lower() != 'y':
            return
    cfg = load_config()
    say('STEP 3/5  wheel odometry check (robot moves 0.3 m and turns)', '36')
    if not os.path.exists(os.path.join(CONFIG_DIR, 'odom.json')) or \
            ask('  odom.json exists. Redo it? [y/N]: ', 'n').strip().lower() == 'y':
        cmd_odomcal(args, cfg)
        cfg = load_config()
    say('STEP 4/5  measured trials', '36')
    done = len([r for r in load_rows() if r.get('xf_cm')])
    if done < args.target:
        args.n, args.start = args.target - len(load_rows()), None
        if args.n > 0:
            run_series(args, cfg)
    say('STEP 5/5  analysis and report', '36')
    if _SHARED.get('io') is not None:
        _SHARED.pop('io').close()
    cmd_report(args, cfg)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['geometry', 'check', 'odomcal', 'trials', 'tape', 'invalid', 'sim', 'report',
                                     'session', 'layout', 'demo', 'demotape'])
    ap.add_argument('trial', nargs='?', help='tape / invalid: trial number')
    ap.add_argument('vals', nargs='*', help='tape: xf yf yr in cm; invalid: reason')
    ap.add_argument('--conn', default='rndis', choices=['rndis', 'ap', 'sta'])
    ap.add_argument('--n', type=int, default=None)
    ap.add_argument('--target', type=int, default=10, help='session: number of trials')
    ap.add_argument('--start', type=int, default=None, help='first trial number (default: next free)')
    ap.add_argument('--seconds', type=float, default=8.0, help='check mode duration')
    args = ap.parse_args()
    if args.mode in ('tape', 'demotape'):
        args.vals = [float(v) for v in args.vals]
        if len(args.vals) != 3:
            ap.error('tape needs: trial xf yf yr (cm)')
    if args.mode == 'invalid':
        args.reason = ' '.join(args.vals)
    if args.mode in ('demo', 'demotape'):
        # live demonstration: same code, separate folder, so the graded logs/trials stay untouched
        global TRIALS_CSV, TRIAL_DIR
        TRIAL_DIR = os.path.join(LOGS, 'demo')
        TRIALS_CSV = os.path.join(TRIAL_DIR, 'demo_runs.csv')
        args.mode = {'demo': 'trials', 'demotape': 'tape'}[args.mode]
        if args.mode == 'trials' and args.n is None:
            args.n = 1
    cfg = load_config()
    args.keep_conn = args.mode == 'session'
    if args.n is None:
        args.n = {'trials': 10, 'sim': 10}.get(args.mode, 1)
    {'geometry': cmd_geometry, 'check': cmd_check, 'odomcal': cmd_odomcal, 'trials': run_series, 'tape': cmd_tape,
     'invalid': cmd_invalid, 'sim': cmd_sim, 'report': cmd_report, 'session': cmd_session,
     'layout': lambda a, c: print_layout(c)}[args.mode](args, cfg)


if __name__ == '__main__':
    code = 0
    try:
        main()
    except Exception as e:  # noqa: BLE001
        if type(e).__name__ != 'RobotLinkLost':
            import traceback
            traceback.print_exc()
            code = 1
        else:
            say(f'\nLINK TO THE ROBOT LOST ({e}). The robot stops by itself. Check the cable and run ./go.sh usb again.\n'
                'Finished trials are kept and skipped.', '31')
            code = 3
    finally:
        # the SDK leaves non-daemon threads behind; without this the program can hang after an error
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
