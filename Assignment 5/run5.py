#!/usr/bin/env python3
"""SCE 672 Project Phase 5 - mapping three tags with bearings and one range.  Everything the session needs.

  python run5.py session            guided session, all steps in order (what ./go.sh runs)

single steps (robot):
  geometry        enter the taped robot offsets (sensor ahead of the camera, sensor height)
  check           robot at the start: are all three tags identified, what does the distance sensor read?
  alpha           measure the camera's alpha (pixels) by turning the robot in front of Tag 1 (IMU)    [optional]
  noise-bearing   N3-N5: robot parked at halfway, 220 pictures -> sigma_rel
  noise-range     N6: robot at three taped distances from the board, 50 readings each -> bias, sigma_r
  noise-travel    N7: three straight drives of about D/2, taped -> sigma_s
  trial           one trial (K1-K29): start burst + range, drive half, halfway burst, estimate
  tape            enter the tape-measured tag-to-tag distances (only after all five trials)
offline:
  report          estimates, errors, figures, report/report.pdf
  sim             the whole session on the simulator (writes sim_out/ only) - tests the code end to end
"""
import argparse
import datetime
import json
import math
import os
import shutil
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from rm_map import kf                                        # noqa: E402
from rm_map.actions import VideoLog, burst, drive_straight, tof_burst   # noqa: E402
from rm_map.analysis import corrected_range, estimate, relative_bearing_stats, sigma_rel_from   # noqa: E402
from rm_map.tags import TagDetector                          # noqa: E402

CFG_DIR = os.path.join(ROOT, 'config')
PATHS = {}


def set_base(base):
    PATHS['base'] = base
    PATHS['logs'] = os.path.join(base, 'logs')
    PATHS['calib'] = os.path.join(base, 'logs', 'calib')
    PATHS['trials'] = os.path.join(base, 'logs', 'trials')
    PATHS['noise'] = os.path.join(base, 'config', 'noise.json')
    PATHS['tape'] = os.path.join(base, 'logs', 'tape.json')
    for k in ('calib', 'trials'):
        os.makedirs(PATHS[k], exist_ok=True)
    os.makedirs(os.path.dirname(PATHS['noise']), exist_ok=True)


# ------------------------------------------------------------------------------------------------ small helpers
def say(msg, colour='33'):
    print(f'\033[{colour}m{msg}\033[0m', flush=True)


def load(path, default=None):
    return json.load(open(path)) if os.path.exists(path) else ({} if default is None else default)


def save(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(data, fh, indent=1, default=float)
    os.replace(tmp, path)
    return path


def load_cfg():
    cfg = load(os.path.join(CFG_DIR, 'experiment.json'))
    geom = load(os.path.join(CFG_DIR, 'geometry.json'))
    if PATHS.get('base', ROOT) != ROOT:                 # the simulator has its own copy of geometry
        geom = load(os.path.join(PATHS['base'], 'config', 'geometry.json'), geom)
    noise = load(PATHS['noise'])
    if cfg.get('range_source') == 'camera':             # the range is measured at the camera lens itself
        geom['tof_ahead_of_camera_m'] = 0.0
    cfg['tof_ahead_of_camera_m'] = geom['tof_ahead_of_camera_m']      # the simulator needs it
    if noise.get('travel_source'):
        cfg['travel_source'] = noise['travel_source']
    alpha = load(os.path.join(PATHS['calib'], 'alpha.json'))
    if alpha.get('use'):
        cfg['alpha_px'], cfg['u0_px'], cfg['_alpha_source'] = alpha['alpha_px'], alpha['u0_px'], 'measured (run5.py alpha)'
    return cfg, geom, noise


def stamp():
    return datetime.datetime.now().isoformat(timespec='seconds')


class Human:
    """The person at the robot.  ask_cm repeats the value back (typos happen)."""
    sim = False

    def enter(self, prompt):
        input(f'\033[36m{prompt}\033[0m')

    def yes(self, prompt, default=False):
        a = input(f'\033[36m{prompt} [{"Y/n" if default else "y/N"}]: \033[0m').strip().lower()
        return default if not a else a.startswith('y')

    def cm(self, prompt, lo, hi, key=None):
        while True:
            a = input(f'\033[36m{prompt} (cm): \033[0m').strip().replace(',', '.')
            try:
                v = float(a)
            except ValueError:
                say('  a number please'); continue
            if not lo <= v <= hi:
                say(f'  {v} cm is outside {lo}-{hi} cm - check and type again'); continue
            if self.yes(f'  {v:.1f} cm - correct?', True):
                return v


def open_robot(args, cfg, **sim_kw):
    if args.sim:
        from rm_map.robot_io import SimIO
        return SimIO(cfg, args.truth, seed=sim_kw.pop('seed', 0), **sim_kw)
    from rm_map.robot_io import SdkIO
    say(f'connecting to the robot ({args.conn}) ...', '36')
    io = SdkIO(cfg, conn=args.conn)
    say(f'  connected, battery {io.battery()} %', '32')
    return io


def robot(args, cfg, **sim_kw):
    """One SDK connection for the whole session (reconnecting costs about 10 s); a fresh simulator each time.
    With range_source = camera the range comes from Tag 1's width in the picture (robot_io.CameraRange)."""
    def wrap(io):
        if cfg.get('range_source') == 'camera':
            from rm_map.robot_io import CameraRange
            return CameraRange(io, detector(cfg), cfg)
        return io
    if args.sim:
        return wrap(open_robot(args, cfg, **sim_kw))
    if args.io is None:
        args.io = wrap(open_robot(args, cfg))
    return args.io


def detector(cfg):
    return TagDetector(cfg['tag_ids'], cfg['tag_family'])


# ------------------------------------------------------------------------------------------------ geometry
def cmd_geometry(args, cfg, geom, noise, who):
    say('GEOMETRY - tape on the robot (robot standing on the floor)', '36')
    print('  Bearings are measured at the camera, so the camera lens is the origin.  The distance sensor reads from')
    print('  its own front face.  Measure along the robot\'s forward direction:')
    if cfg.get('range_source') == 'camera':
        say('  RANGE FROM THE CAMERA (Tag 1 width in the picture): measured at the lens, no sensor offset.', '33')
        dx, h = 0.0, geom.get('tof_height_m', 0.10)
    else:
        dx = who.cm('  sensor front face AHEAD of the camera lens (negative if behind)', -30, 40) / 100
        h = who.cm('  height of the sensor centre above the floor', 1, 40) / 100
    cam = who.cm('  camera lens ahead of the robot centre', -10, 30) / 100
    D = who.cm('  planned D: camera lens at the start to the board (tag line)', 160, 260) / 100
    floor_hit = 5.7 * h
    geom.update({'_measured': True, '_when': stamp(), 'tof_ahead_of_camera_m': dx, 'tof_height_m': h,
                 'camera_ahead_of_centre_m': cam, 'planned_D_m': D})
    save(os.path.join(PATHS['base'], 'config', 'geometry.json') if args.sim else os.path.join(CFG_DIR, 'geometry.json'), geom)
    say(f'  saved.  The lower edge of the sensor beam meets the floor about 5.7 x {100 * h:.0f} cm = {floor_hit:.2f} m ahead.', '32')
    if floor_hit < D - dx and cfg.get('range_source') != 'camera':
        say(f'  WARNING: that is closer than the board ({D - dx:.2f} m from the sensor). The sensor may read the FLOOR.\n'
            '  Check in `check`: the reading must match the taped distance to the board.', '31')
    return geom


# ------------------------------------------------------------------------------------------------ check
def cmd_check(args, cfg, geom, noise, who, seconds=8.0):
    say('CHECK - robot on the start mark facing Tag 1; nothing moves', '36')
    io = robot(args, cfg)
    det = detector(cfg)
    rows, n, seen = [], 0, {1: 0, 2: 0, 3: 0}
    t0 = io.now()
    vid = VideoLog(os.path.join(PATHS['calib'], 'check.mp4'))
    shot = None
    while io.now() - t0 < seconds:
        fr = io.next_frame(0.3)
        if fr is None:
            continue
        n += 1
        d = det.detect(fr[1])
        for k in d:
            seen[k] += 1
        if all(k in d for k in (1, 2, 3)):
            from rm_map.tags import bearing
            rows.append({f'b{k}': bearing(d[k].u, cfg['alpha_px'], cfg['u0_px']) for k in (1, 2, 3)}
                        | {f'u{k}': d[k].u for k in (1, 2, 3)} | {f'side{k}': d[k].side_px for k in (1, 2, 3)})
        vid.add(fr, d, ['CHECK at the start', f'tags seen: {sorted(d)}'])
        if shot is None and fr[2] is not None and len(d) == 3:
            import cv2
            shot = os.path.join(PATHS['calib'], 'check_start.jpg'); cv2.imwrite(shot, fr[2])
    vid.close()
    tof = tof_burst(io, 30)
    print(f'  pictures {n}:  Tag 1 in {seen[1]}, Tag 2 in {seen[2]}, Tag 3 in {seen[3]}, all three in {len(rows)}')
    out = {'when': stamp(), 'frames': n, 'seen': seen, 'all3': len(rows), 'tof_m': tof}
    ok = len(rows) >= 0.8 * max(n, 1) and n > 10
    if rows:
        b = {k: math.degrees(np.median([r[f'b{k}'] for r in rows])) for k in (1, 2, 3)}
        side = {k: np.median([r[f'side{k}'] for r in rows]) for k in (1, 2, 3)}
        print(f'  bearings: Tag 1 {b[1]:+.2f}, Tag 2 {b[2]:+.2f}, Tag 3 {b[3]:+.2f} deg   (tag size in the picture '
              f'{side[1]:.0f}/{side[2]:.0f}/{side[3]:.0f} px)')
        D, y2, y3 = geom['planned_D_m'], geom['planned_y2_m'], geom['planned_y3_m']
        print(f'  planned layout would give about Tag 2 {math.degrees(math.atan2(y2, D)):+.1f}, '
              f'Tag 3 {math.degrees(math.atan2(y3, D)):+.1f} deg')
        if abs(b[1]) > cfg['start_beta1_max_deg']:
            say(f'  Tag 1 is {b[1]:+.1f} deg off centre: turn the robot to face Tag 1 (left = +).', '31')
            ok = False
        out['bearing_deg'] = b
    if tof:
        r = float(np.mean(tof))
        D_r = r + geom['tof_ahead_of_camera_m']
        print(f'  distance sensor: {r:.3f} m (sd {1000 * np.std(tof):.1f} mm over {len(tof)}) -> D_r = {D_r:.3f} m at the camera')
        if not args.sim:
            print(f'  all four sensor slots (mm): {io.tof_all_mm()}  (tof_index = {cfg["tof_index"]})')
        out['D_r'] = D_r
    else:
        say('  NO distance-sensor readings: is the ToF sensor plugged in? (tof_index in config/experiment.json)', '31')
        ok = False
    save(os.path.join(PATHS['calib'], 'check.json'), out)
    if args.dji and not args.sim:
        import time
        io.dji_markers(True)
        time.sleep(3)
        t, m = io.dji_markers()
        print(f'  DJI marker recognition: {m}')
    say('  CHECK OK' if ok else '  CHECK NOT OK - fix the above before the trials', '32' if ok else '31')
    return ok


# ------------------------------------------------------------------------------------------------ alpha (optional)
def cmd_alpha(args, cfg, geom, noise, who):
    """Turn the robot on the spot by IMU-measured angles in front of Tag 1 and fit the pinhole column model.

    The camera sits c ahead of the turning centre, so turning by psi (anticlockwise) also moves it sideways.
    With Tag 1 at distance D straight ahead of the camera at psi = 0, the true bearing of Tag 1 is
        beta(psi) = atan2(-c sin psi, D + c - c cos psi) - psi - g(psi) + b0
    (g = gimbal yaw relative to the chassis, b0 = small start offset) and the column is u = u0 - alpha tan(beta).
    D comes from the distance sensor, so no tag-to-tag tape is used."""
    say('ALPHA - the robot turns on the spot: -12 ... +12 deg, looking at Tag 1 (about 60 s)', '36')
    if args.sim:
        say('  (simulator: alpha is known; skipped)'); return None
    io = robot(args, cfg)
    det = detector(cfg)
    who.enter('  Robot at the start facing Tag 1, free to turn. ENTER = go ')
    import time
    tof = tof_burst(io, 30)
    D = (float(np.mean(tof)) if tof else geom['planned_D_m'] - geom['tof_ahead_of_camera_m']) + geom['tof_ahead_of_camera_m']
    c = geom['camera_ahead_of_centre_m']
    yaw0 = io.yaw_deg()
    pts = []
    for target in (0, -12, -8, -4, 0, 4, 8, 12, 0):
        t0 = time.monotonic()
        while time.monotonic() - t0 < 6:                 # small P loop on the IMU yaw (SDK: clockwise positive)
            err = -target - (io.yaw_deg() - yaw0)
            if abs(err) < 0.15:
                break
            io.drive(0.0, float(np.clip(1.5 * err, -8, 8)))
            time.sleep(0.05)
        io.stop(); time.sleep(2.0)                      # the gimbal follows the chassis: let it settle
        us = []
        for _ in range(40):
            fr = io.next_frame(0.3)
            d = det.detect(fr[1]) if fr is not None else {}
            if 1 in d:
                us.append(d[1].u)
        psi = -(io.yaw_deg() - yaw0)                     # anticlockwise turn, degrees
        g = io.gimbal_deg()[1]
        g = 0.0 if g != g else g
        if us:
            pts.append((math.radians(psi), math.radians(g), float(np.median(us))))
            print(f'  turned {psi:+6.2f} deg, gimbal {g:+5.2f} deg   Tag 1 at column {np.median(us):7.1f} px')
    io.stop()
    if len(pts) < 5:
        say('  not enough points; alpha unchanged', '31'); return None
    from scipy.optimize import least_squares
    A = np.array(pts)
    psi, gy, u = A[:, 0], A[:, 1], A[:, 2]
    # the SDK's sign convention for the gimbal yaw is not documented: try none / + / - and keep the best fit
    fits = []
    for gs in (0.0, 1.0, -1.0):
        beta_geo = np.arctan2(-c * np.sin(psi), D + c - c * np.cos(psi)) - psi + gs * gy
        r = least_squares(lambda p: p[1] - p[0] * np.tan(beta_geo + p[2]) - u, [cfg['alpha_px'], 640.0, 0.0])
        fits.append((float(np.sqrt(np.mean(r.fun ** 2))), gs, r.x))
        print(f'  gimbal term {gs:+.0f}: alpha {r.x[0]:.1f} px, u0 {r.x[1]:.1f} px, rms {fits[-1][0]:.2f} px')
    rms, gs, (a, u0, b0) = min(fits, key=lambda f: f[0])
    out = {'when': stamp(), 'alpha_px': float(a), 'u0_px': float(u0), 'beta0_deg': math.degrees(b0), 'rms_px': rms,
           'D_m': D, 'c_m': c, 'gimbal_sign': gs, 'points': pts, 'use': False}
    print(f'  fit: alpha = {a:.1f} px, u0 = {u0:.1f} px, start offset {math.degrees(b0):+.2f} deg (rms {rms:.2f} px)')
    print('  for comparison: brief 905 px; Phase 4 intrinsic matrix 634 px')
    out['use'] = rms < 3.0 and who.yes('  use this alpha for the bearings?', True)
    save(os.path.join(PATHS['calib'], 'alpha.json'), out)
    return out


# ------------------------------------------------------------------------------------------------ noise
def cmd_noise_bearing(args, cfg, geom, noise, who):
    say('N3-N5 BEARING NOISE - robot parked at HALFWAY, facing Tag 1, still', '36')
    io = robot(args, cfg, seed=11, start_x=geom['planned_D_m'] / 2)
    who.enter('  Robot at halfway (about D/2 from the start, on the path), all three tags in view. ENTER = record ')
    vid = VideoLog(os.path.join(PATHS['calib'], 'noise_bearing.mp4'))
    frames, seen = burst(io, detector(cfg), cfg, cfg['noise_frames'], 'N3 bearing noise', vid, echo=say)
    vid.close()
    if len(frames) < 200:
        say(f'  only {len(frames)} pictures with all three tags (need 200)', '31')
        if not frames:
            return None
    s, s2, s3, floor = sigma_rel_from(frames, cfg['alpha_px'])
    _, _, m2, m3 = relative_bearing_stats(frames)
    noise.update({'sigma_rel_rad': s, 'sigma_rel_tag2_rad': s2, 'sigma_rel_tag3_rad': s3, 'sigma_rel_floor_rad': floor,
                  'n_bearing_frames': len(frames), 'alpha_px_used': cfg['alpha_px'], '_bearing_when': stamp()})
    save(os.path.join(PATHS['calib'], 'bearing_noise.json'), {'frames': frames, 'seen': seen, 'alpha_px': cfg['alpha_px'],
                                                               'u0_px': cfg['u0_px'], 'mean_z2': m2, 'mean_z3': m3})
    save(PATHS['noise'], noise)
    print(f'  {len(frames)} pictures:  sd(z2) = {s2:.6f} rad ({math.degrees(s2):.4f} deg),  sd(z3) = {s3:.6f} rad')
    print(f'  floor sqrt(2)/alpha = {floor:.6f} rad  ->  sigma_rel = {s:.6f} rad,  R = {s * s:.3e}')
    return s


def cmd_noise_range(args, cfg, geom, noise, who):
    say('N6 RANGE NOISE - the board at three tape-measured distances from the SENSOR face, 50 readings each', '36')
    D = geom['planned_D_m']
    plan = [round(D / 2 - 0.1, 2), round(0.75 * D, 2), round(D + 0.2, 2)]
    print(f'  Suggested sensor-to-board distances spanning D: {plan[0]:.2f}, {plan[1]:.2f}, {plan[2]:.2f} m.')
    print('  Easiest: move the ROBOT (not the board), facing the board squarely, and tape from the sensor face.')
    if cfg.get('range_source') == 'camera':
        say('  CAMERA RANGE: tape from the CAMERA LENS to the board (wherever it says "sensor").', '33')
    rows = []
    for k, d_plan in enumerate(plan):
        io = robot(args, cfg, seed=20 + k, start_x=D - geom['tof_ahead_of_camera_m'] - d_plan)
        tape = who.cm(f'  [{k + 1}/3] place the robot about {d_plan:.2f} m from the board. Taped sensor-to-board distance',
                      30, 400, key=('range', k, d_plan)) / 100
        vals = tof_burst(io, cfg['tof_readings'])
        if not vals:
            say('  no readings - is the sensor connected?', '31'); return None
        m = float(np.mean(vals))
        rows.append({'tape_m': tape, 'mean_m': m, 'sd_m': float(np.std(vals)), 'n': len(vals), 'readings': vals})
        print(f'      mean reading {m:.4f} m  (sd {1000 * np.std(vals):.1f} mm)  bias {1000 * (m - tape):+.1f} mm  '
              f'({100 * (m - tape) / tape:+.1f} %)')
    bias = np.array([r['mean_m'] - r['tape_m'] for r in rows])
    rd = np.array([r['mean_m'] for r in rows])
    floor = 0.010                                     # tape reading, placing the robot, sensor drift: 10 mm
    # constant bias, or a bias growing with the reading (a sensor tilted up/down reads the slant distance)
    b0 = float(bias.mean())
    res_c = bias - b0
    k1, k0 = np.polyfit(rd, bias, 1)
    res_l = bias - (k0 + k1 * rd)
    linear = abs(k1) * np.ptp(rd) > 0.010 and np.max(np.abs(res_l)) < np.max(np.abs(res_c))
    use = 'linear' if linear else 'offset'
    resid = res_l if linear else res_c
    sigma_corr = float(np.max(np.abs(resid)))
    sigma_r = max(sigma_corr, floor)
    noise.update({'range_correction': use, 'range_bias_m': b0, 'range_bias_k0_m': float(k0), 'range_bias_k1': float(k1),
                  'sigma_r_m': sigma_r, 'sigma_r_frac': 0.05,
                  'range_biases_m': bias.tolist(), 'range_resid_max_m': sigma_corr, '_range_when': stamp()})
    save(os.path.join(PATHS['calib'], 'range_noise.json'), {'rows': rows, 'bias_mean_m': b0, 'k0': float(k0), 'k1': float(k1),
                                                            'model': use, 'resid_m': resid.tolist()})
    save(PATHS['noise'], noise)
    model = (f'a constant {1000 * b0:+.1f} mm' if use == 'offset'
             else f'{1000 * k0:+.1f} mm {100 * k1:+.2f} % of the reading')
    print(f'  bias corrected as {model}; largest error left {1000 * sigma_corr:.1f} mm '
          f'-> sigma_r = {1000 * sigma_r:.1f} mm (DJI figure would be 5 % = {50 * D:.0f} mm at D)')
    if np.ptp(bias) > 0.03:
        say('  the bias changes a lot with distance (a scale error?): check the sensor sees the board, not the floor', '31')
    return sigma_r


def cmd_noise_travel(args, cfg, geom, noise, who):
    say('N7 TRAVEL NOISE - three straight drives of about D/2, each taped', '36')
    D = geom['planned_D_m']
    rows = []
    for k in range(3):
        io = robot(args, cfg, seed=30 + k)
        who.enter(f'  [{k + 1}/3] robot on the start mark (mark the floor at the FRONT armour centre). ENTER = drive {D / 2:.2f} m ')
        res = drive_straight(io, cfg, D / 2, echo=say)
        truth = io.s_true if args.sim else None
        tape = who.cm('      taped travel (front mark before -> after)', 30, 300, key=('travel', truth)) / 100
        rows.append({'tape_m': tape, 's_sdk': res['s_sdk'], 's_wheel': res['s_wheel'], 'dyaw_deg': res['dyaw_deg'],
                     'y_sdk': res['y_sdk']})
        print(f'      odometry: SDK {res["s_sdk"]:.4f} m ({1000 * (res["s_sdk"] - tape):+.1f} mm),  wheels {res["s_wheel"]:.4f} m '
              f'({1000 * (res["s_wheel"] - tape):+.1f} mm),  heading change {res["dyaw_deg"]:+.2f} deg')
    rms = {k: float(math.sqrt(np.mean([(r[f's_{k}'] - r['tape_m']) ** 2 for r in rows]))) for k in ('sdk', 'wheel')}
    src = min(rms, key=rms.get)
    noise.update({'sigma_s_m': rms[src], 'travel_source': src, 'travel_rms_m': rms, '_travel_when': stamp()})
    save(os.path.join(PATHS['calib'], 'travel_noise.json'), {'rows': rows, 'rms_m': rms})
    save(PATHS['noise'], noise)
    print(f'  RMS of (odometry - tape): SDK {1000 * rms["sdk"]:.1f} mm, wheels {1000 * rms["wheel"]:.1f} mm '
          f'-> use {src}, sigma_s = {1000 * rms[src]:.1f} mm')
    return rms[src]


# ------------------------------------------------------------------------------------------------ trial
def trial_path(n):
    return os.path.join(PATHS['trials'], f'trial{n:02d}.json')


def done_trials():
    return sorted(int(f[5:7]) for f in os.listdir(PATHS['trials']) if f.startswith('trial') and f.endswith('.json'))


def aim_at_tag1(io, det, cfg, tol_deg=0.4, tries=12):
    """Turn on the spot (IMU-free, by the picture) until Tag 1 is within tol_deg of the picture centre.
    The camera lens is over the turning centre (geometry: 0 cm ahead), so the start position does not change."""
    import time
    from rm_map.tags import bearing
    b = None
    for _ in range(tries):
        v = []
        for _ in range(25):
            fr = io.next_frame(0.3)
            d = det.detect(fr[1]) if fr is not None else {}
            if 1 in d:
                v.append(math.degrees(bearing(d[1].u, cfg['alpha_px'], cfg['u0_px'])))
        if not v:
            say('  aim: Tag 1 not seen', '31'); return None
        b = float(np.median(v))
        if abs(b) < tol_deg:
            break
        z = float(np.clip(-3.0 * b, -10, 10))           # SDK z clockwise positive; left-positive bearing
        io.drive(0.0, z); time.sleep(min(abs(b) / max(abs(z), 1e-3), 2.0)); io.stop(); time.sleep(1.5)
    print(f'  aimed at Tag 1: {b:+.2f} deg')
    return b


def cmd_trial(args, cfg, geom, noise, who, n=None):
    for k in ('sigma_rel_rad', 'sigma_r_m', 'sigma_s_m'):
        if k not in noise:
            say(f'  {k} not measured yet - run the noise steps first (the brief wants them before the trials)', '31')
            return None
    n = n or (max(done_trials(), default=0) + 1)
    say(f'TRIAL {n}', '36')
    io = robot(args, cfg, seed=100 + n, heading_deg=None)
    det = detector(cfg)
    who.enter('  Robot on the start mark, facing Tag 1, path clear. ENTER = start ')
    if not args.sim:
        aim_at_tag1(io, det, cfg)
    vid = VideoLog(os.path.join(PATHS['trials'], f'trial{n:02d}.mp4'))
    # 1. look and measure from the start
    start, _ = burst(io, det, cfg, cfg['burst_frames'], f'TRIAL {n} start', vid, echo=say)
    tof = tof_burst(io, cfg['tof_readings'])
    if len(start) < 10 or not tof:
        say(f'  ABORT before moving: {len(start)} start pictures with all three tags, {len(tof)} range readings', '31')
        vid.close(); return None
    b1 = math.degrees(np.median([f['b1'] for f in start]))
    if abs(b1) > cfg['start_beta1_max_deg']:
        say(f'  ABORT before moving: Tag 1 is {b1:+.1f} deg off centre - the robot is not facing Tag 1', '31')
        vid.close(); return None
    r = float(np.mean(tof))
    r_corr = corrected_range(r, noise)[0]
    D_r = r_corr + geom['tof_ahead_of_camera_m']
    target = D_r / 2
    print(f'  start: {len(start)} pictures, Tag 1 at {b1:+.2f} deg;  range {r:.4f} m -> corrected {r_corr:.4f} m '
          f'-> D_r = {D_r:.4f} m at the camera;  drive {target:.4f} m')
    # 2. drive half of the measured distance
    drv = drive_straight(io, cfg, target, video=vid, det=det, echo=say)
    print(f'  stopped: odometry {drv["s_o"]:.4f} m ({cfg["travel_source"]}); SDK {drv["s_sdk"]:.4f}, wheels {drv["s_wheel"]:.4f} m; '
          f'heading change {drv["dyaw_deg"]:+.2f} deg')
    # 3. look again from halfway
    half, _ = burst(io, det, cfg, cfg['burst_frames'], f'TRIAL {n} halfway', vid, echo=say)
    tof_half = tof_burst(io, 20)
    if len(half) < 10:
        say(f'  only {len(half)} halfway pictures with all three tags - trial not usable', '31')
    trial = {'trial': n, 'when': stamp(), 'sim': bool(args.sim), 'start_frames': start, 'half_frames': half,
             'tof_m': tof, 'tof_half_m': tof_half, 'r_mean_m': r, 'r_corr_m': r_corr, 'D_r_m': D_r, 'target_m': target,
             'drive': drv, 'alpha_px': cfg['alpha_px'], 'u0_px': cfg['u0_px'], 'beta1_start_deg': b1,
             'true_travel_m': getattr(io, 's_true', None), 'noise_used': dict(noise), 'geometry_used': dict(geom)}
    save(trial_path(n), trial)
    if len(half) >= 10:
        est, x, P, hist = estimate(trial, geom, noise, cfg)
        vid_lines = [f'TRIAL {n} estimate', f'D {est["D"]:.3f} m (range said {D_r:.3f})  s {est["s"]:.3f} m (odometry {drv["s_o"]:.3f})',
                     f'd12 {100 * est["d12"]:.1f}  d13 {100 * est["d13"]:.1f}  d23 {100 * est["d23"]:.1f} cm']
        for _ in range(60):
            fr = io.next_frame(0.3)
            vid.add(fr, det.detect(fr[1]) if fr is not None else {}, vid_lines)
        say(f'  ESTIMATE: D = {est["D"]:.4f} +- {est["sD"]:.4f} m,  s = {est["s"]:.4f} m,  y2 = {est["y2"]:+.4f},  y3 = {est["y3"]:+.4f} m', '32')
        say(f'            d12 = {100 * est["d12"]:.1f} +- {100 * est["sd12"]:.1f} cm,  d13 = {100 * est["d13"]:.1f} +- {100 * est["sd13"]:.1f} cm,'
            f'  d23 = {100 * est["d23"]:.1f} +- {100 * est["sd23"]:.1f} cm   (mean d2 {est["mean_d2"]:.2f}, rejected {est["n_rej"]})', '32')
    vid.close()
    # the tape of what really happened (never given to the filter)
    truth = trial['true_travel_m']
    t = who.cm('  taped travel of this trial (front mark before -> after)', 30, 300, key=('travel', truth)) / 100
    trial['tape_travel_m'] = t
    save(trial_path(n), trial)
    return trial


def cmd_tape(args, cfg, geom, noise, who):
    say('TAPE - the three centre-to-centre distances, and the start-to-board distance (never given to the filter)', '36')
    tr = args.truth if args.sim else {}
    tape = load(PATHS['tape'])
    tape.update({'d12_m': who.cm('  Tag 1 centre to Tag 2 centre', 5, 200, key=('d', abs(tr.get('y2', 0)))) / 100,
                 'd13_m': who.cm('  Tag 1 centre to Tag 3 centre', 5, 200, key=('d', abs(tr.get('y3', 0)))) / 100,
                 'd23_m': who.cm('  Tag 2 centre to Tag 3 centre', 5, 300, key=('d', abs(tr.get('y2', 0) - tr.get('y3', 0)))) / 100,
                 'D_m': who.cm('  camera lens at the start to the board (along the path)', 100, 300, key=('d', tr.get('D', 0))) / 100,
                 'when': stamp()})
    save(PATHS['tape'], tape)
    return tape


# ------------------------------------------------------------------------------------------------ report
def cmd_report(args, cfg, geom, noise, who):
    out = os.path.join(PATHS['base'], 'report_test') if args.sim else os.path.join(ROOT, 'report')
    figs = os.path.join(out, 'figures') if args.sim else os.path.join(ROOT, 'figures')
    cmd = [sys.executable, os.path.join(ROOT, 'scripts', 'analyze.py'), '--base', PATHS['base'], '--out', out, '--figs', figs]
    print(' '.join(cmd))
    if subprocess.call(cmd) != 0:
        say('  analysis failed', '31'); return False
    subprocess.call([sys.executable, os.path.join(ROOT, 'scripts', 'sensitivity.py'), out], stdout=subprocess.DEVNULL)
    with open(os.path.join(out, 'pytest_output.txt'), 'w') as fh:
        subprocess.call([sys.executable, '-m', 'pytest', '-v', '-p', 'no:cacheprovider', 'tests/test_worked_example.py'],
                        cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
    if args.sim:
        shutil.copy(os.path.join(ROOT, 'report', 'report.tex'), os.path.join(out, 'report.tex'))
    tect = os.path.expanduser('~/tools/tectonic/tectonic')
    rc = subprocess.call([tect, '-X', 'compile', 'report.tex'], cwd=out, stdout=subprocess.DEVNULL)
    say(f'  report: {os.path.join(out, "report.pdf")}' if rc == 0 else '  LaTeX failed', '32' if rc == 0 else '31')
    return rc == 0


# ------------------------------------------------------------------------------------------------ session / sim
STEPS = ['geometry', 'check', 'alpha', 'noise-bearing', 'noise-range', 'noise-travel', 'trials', 'tape', 'report']


def cmd_session(args, cfg, geom, noise, who):
    n_target = args.n
    say('PHASE 5 SESSION - every step in order; finished steps can be skipped', '35')
    if not geom.get('_measured') or who.yes('STEP 1/8 geometry is already taped. Re-enter it?'):
        geom = cmd_geometry(args, cfg, geom, noise, who)
    say('STEP 2/8 check', '35')
    for attempt in range(5):
        if cmd_check(args, cfg, geom, noise, who) or not who.yes('  fix it and check again?', not who.sim):
            break
    say('STEP 3/8 alpha (optional, 1 minute)', '35')
    if not args.sim and who.yes('  measure alpha by turning the robot?', True):
        cmd_alpha(args, cfg, geom, noise, who)
    cfg, geom, noise = load_cfg()
    for i, (k, fn, label) in enumerate((('sigma_rel_rad', cmd_noise_bearing, 'bearing noise'),
                                        ('sigma_r_m', cmd_noise_range, 'range noise'),
                                        ('sigma_s_m', cmd_noise_travel, 'travel noise'))):
        say(f'STEP {4 + i}/8 {label}', '35')
        if k not in noise or who.yes(f'  {label} already measured. Redo it?'):
            fn(args, cfg, geom, noise, who)
            cfg, geom, noise = load_cfg()
    say('STEP 7/8 trials', '35')
    while len(done_trials()) < n_target:
        cmd_trial(args, cfg, geom, noise, who)
    say('STEP 8/8 tape and report', '35')
    if not os.path.exists(PATHS['tape']) or who.yes('  tape distances already entered. Re-enter them?'):
        cmd_tape(args, cfg, geom, noise, who)
    cmd_report(args, cfg, geom, noise, who)


class SimHuman(Human):
    """Answers like a careful person with a tape (truth + a millimetre or two)."""
    sim = True

    def __init__(self, truth, geom, seed=5):
        self.truth, self.geom, self.rng = truth, geom, np.random.default_rng(seed)

    def enter(self, prompt):
        print(prompt + '[sim]')

    def yes(self, prompt, default=False):
        ans = default if 'Re-enter' not in prompt and 'Redo' not in prompt else False
        print(f'{prompt} -> {ans} [sim]')
        return ans

    def cm(self, prompt, lo, hi, key=None):
        g = self.geom
        if key is None:
            v = {'sensor front face': 100 * g['tof_ahead_of_camera_m'], 'height of the sensor': 100 * g['tof_height_m'],
                 'camera lens ahead': 100 * g['camera_ahead_of_centre_m'], 'planned D': 100 * self.truth['D']}
            v = next(val for k, val in v.items() if k in prompt)
        elif key[0] == 'range':
            v = 100 * key[2]
        else:
            v = 100 * key[1]
        v = round(v + self.rng.normal(0, 0.1), 1)
        print(f'{prompt}: {v} [sim]')
        return v


def cmd_sim(args, cfg, geom, noise, who):
    base = os.path.join(ROOT, 'sim_out')
    if os.path.exists(base):
        shutil.rmtree(base)
    set_base(base)
    g = dict(geom, _measured=False)
    save(os.path.join(base, 'config', 'geometry.json'), g)
    args.sim = True
    args.truth = {'D': g['planned_D_m'], 'y2': g['planned_y2_m'], 'y3': g['planned_y3_m']}
    cfg, geom, noise = load_cfg()
    cmd_session(args, cfg, geom, noise, SimHuman(args.truth, geom))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=STEPS[:-3] + ['trial', 'tape', 'report', 'session', 'sim'])
    ap.add_argument('--conn', default='rndis', help='rndis (USB, default) or ap (robot Wi-Fi)')
    ap.add_argument('--n', type=int, default=5, help='number of trials in the session')
    ap.add_argument('--dji', action='store_true', help='check: also show DJI marker recognition')
    args = ap.parse_args()
    args.sim, args.io, args.truth = False, None, None
    set_base(ROOT)
    cfg, geom, noise = load_cfg()
    who = Human()
    fn = {'geometry': cmd_geometry, 'check': cmd_check, 'alpha': cmd_alpha, 'noise-bearing': cmd_noise_bearing,
          'noise-range': cmd_noise_range, 'noise-travel': cmd_noise_travel, 'trial': cmd_trial, 'tape': cmd_tape,
          'report': cmd_report, 'session': cmd_session, 'sim': cmd_sim}[args.step]
    try:
        fn(args, cfg, geom, noise, who)
    except KeyboardInterrupt:
        say('\nstopped', '31')
    finally:
        if args.io is not None:
            args.io.close()


if __name__ == '__main__':
    main()
