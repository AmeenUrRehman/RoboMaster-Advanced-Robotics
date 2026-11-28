"""One trial: WAIT -> DRIVE -> BRAKE -> SETTLE, with the EKF and odometry-alone running side by side.

WAIT    robot at rest on the start mark (known pose (0, 0, 0)); the filter already runs (predict, wheel reading
        v = omega = 0, bearings).  Aborts before moving if the tag is not seen or if the bearing disagrees with the
        known start pose by more than `start_check_deg` (robot or tag not where the filter is told).
DRIVE   straight line, commanded omega = 0, speed ramped to v_max at `accel_mps2`.
BRAKE   ramp down at `decel_mps2`; braking starts when the EKF says  px >= L - v^2/(2 a_dec) - v t_lead.
SETTLE  robot halted; the filter keeps running for `settle_s` and its final value is the EKF estimate.

Every loop writes one row of <trial>.csv: the raw inputs of that filter cycle (dt, commanded a, wheel reading,
bearing) and the filter state after it.  `replay.py` re-runs the filter from those inputs alone.
"""
import csv
import math
import os

import cv2
import numpy as np

from .ekf import EKF5, DeadReckoning, initial_P, step
from .models import IX, IY, ITH, IV, IW, h_bearing, wrap

NAN = float('nan')
INPUT_COLS = ['t', 'dt', 'phase', 'a_u', 'alpha_u', 'v_cmd', 'odom_new', 'odom_seq', 'v_odom', 'w_odom',
              'detected', 'z_bearing', 'use_bearing']
STATE_COLS = ['px', 'py', 'th', 'v', 'w', 'Pxx', 'Pyy', 'Ptt', 'Pxy', 'Pvv', 'zhat', 'innov', 'S', 'nis', 'accepted',
              'K_px', 'K_py', 'K_th', 'odo_x', 'odo_y', 'odo_th', 'pitch_deg', 'side_px', 'range_m', 'yaw_imu_deg',
              'sdk_x', 'sdk_y', 'gimbal_pitch_deg', 'gimbal_yaw_deg', 'rpm0', 'rpm1', 'rpm2', 'rpm3', 'true_x', 'true_y', 'true_th']
COLS = INPUT_COLS + STATE_COLS


def _annotate(bgr_or_gray, det, row, name):
    img = bgr_or_gray if bgr_or_gray.ndim == 3 else cv2.cvtColor(bgr_or_gray, cv2.COLOR_GRAY2BGR)
    img = img.copy()
    if det is not None:
        cv2.polylines(img, [det.corners.astype(int).reshape(-1, 1, 2)], True, (0, 255, 0), 3)
    lines = [f'{name}  {row["phase"]}  t={row["t"]:.2f}s',
             f'EKF  x={row["px"]:.3f}  y={row["py"]:+.3f} m  th={math.degrees(row["th"]):+.1f} deg',
             f'     sx={100 * math.sqrt(row["Pxx"]):.1f} sy={100 * math.sqrt(row["Pyy"]):.1f} cm',
             f'odom x={row["odo_x"]:.3f}  y={row["odo_y"]:+.3f} m',
             'bearing ' + ('---' if not row['detected'] else f'{math.degrees(row["z_bearing"]):+.1f} deg')]
    for i, txt in enumerate(lines):
        cv2.putText(img, txt, (20, 45 + 40 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(img, txt, (20, 45 + 40 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2, cv2.LINE_AA)
    return cv2.resize(img, (640, 360))


def fmt(v):
    if isinstance(v, (bool, np.bool_)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return f'{float(v):.6g}'
    return v


def run_trial(io, cfg, detector, out_dir, name, video=True, echo=print):
    os.makedirs(out_dir, exist_ok=True)
    K = cfg['K']
    pitch = math.radians(cfg['camera_pitch_deg'])
    ekf = EKF5([0, 0, 0, 0, 0], initial_P(cfg), cfg)
    odo = DeadReckoning()
    L, vmax = cfg['path_length_m'], cfg['v_max_mps']
    acc, dec, lead = cfg['accel_mps2'], cfg['decel_mps2'], cfg['stop_lead_s']
    t0 = io.now()
    t_prev, v_cmd, v_cmd_prev_sent = 0.0, 0.0, 0.0
    last_seq = io.odom()[0]
    phase, t_phase, reason, n_seen = 'WAIT', 0.0, '', 0
    start_innov, rows, writer = [], [], None
    fh = open(os.path.join(out_dir, f'{name}.csv'), 'w', newline='')
    w = csv.DictWriter(fh, fieldnames=COLS)
    w.writeheader()
    first = True
    try:
        while True:
            fr = io.next_frame(0.3)
            t = io.now() - t0
            dt = 0.0 if first else max(t - t_prev, 0.0)
            first = False
            # the commanded acceleration over the interval that just ended (the profile is piecewise linear)
            a_u = (v_cmd - v_cmd_prev_sent) / dt if dt > 0 else 0.0
            v_cmd_prev_sent = v_cmd
            seq, t_od, v_od, w_od = io.odom()
            odom_new = seq != last_seq
            last_seq = seq
            det = None
            z = NAN
            if fr is not None:
                det = detector.detect(fr[1], K)
                if det is not None:
                    z = det.bearing_rad(pitch)
            ev = {'t': t, 'dt': dt, 'phase': phase, 'a_u': a_u, 'alpha_u': 0.0, 'v_cmd': v_cmd,
                  'odom_new': int(odom_new), 'odom_seq': seq, 'v_odom': v_od, 'w_odom': w_od,
                  'detected': int(det is not None), 'z_bearing': z, 'use_bearing': 1}
            out = step(ekf, ev)
            odo.step(v_od, w_od, dt)
            b = out.get('bearing')

            # ---- phase logic and the next command
            if phase == 'WAIT':
                n_seen += det is not None
                if det is not None:   # bearing against the known start pose (median below ignores a stale frame)
                    start_innov.append(math.degrees(wrap(z - h_bearing([0, 0, 0, 0, 0], ekf.tag, ekf.cam_fwd))))
                # the video stream needs a moment after connecting: wait until 10 tag frames, at most 6 s more
                if t >= cfg['wait_s'] and (n_seen >= 10 or t >= cfg['wait_s'] + 6.0):
                    if n_seen < 10:
                        reason = f'tag seen in only {n_seen} frames while waiting'
                        echo(f'  ABORT: {reason} - robot did not move')
                        break
                    med = float(np.median(start_innov))
                    if abs(med) > cfg['start_check_deg']:
                        reason = (f'bearing at the start differs from the expected {math.degrees(h_bearing([0, 0, 0, 0, 0], ekf.tag, ekf.cam_fwd)):+.1f} deg '
                                  f'by {med:+.1f} deg - robot not on the start mark, or tag moved')
                        echo(f'  ABORT: {reason}')
                        break
                    echo(f'  tag seen in {n_seen} frames, start bearing check {med:+.2f} deg -> drive')
                    phase, t_phase = 'DRIVE', t
            elif phase == 'DRIVE':
                v_brake = ekf.x[IX] >= L - v_cmd * v_cmd / (2 * dec) - v_cmd * lead
                safety = odo.x > L + cfg['max_extra_travel_m'] or t - t_phase > cfg['drive_timeout_s']
                if v_brake or safety:
                    reason = 'safety limit' if safety and not v_brake else 'EKF reached the braking point'
                    phase, t_phase = 'BRAKE', t
                    echo(f'  brake at t={t:.2f}s: EKF x={ekf.x[IX]:.3f} m, odometry x={odo.x:.3f} m ({reason})')
                else:
                    v_cmd = min(vmax, v_cmd + acc * dt)
            if phase == 'BRAKE':
                v_cmd = max(0.0, v_cmd - dec * dt)
                if v_cmd == 0.0:
                    io.stop()
                    phase, t_phase = 'SETTLE', t
            elif phase == 'SETTLE':
                if t - t_phase >= cfg['settle_s']:
                    break
            if phase in ('DRIVE', 'BRAKE'):
                io.drive(v_cmd, 0.0)

            P = ekf.P
            true = io.true_pose() if hasattr(io, 'true_pose') else (NAN, NAN, NAN)
            rpm = io.rpm()
            sx, sy = io.sdk_xy()
            gp, gy = io.gimbal_deg()
            row = {**ev, 'px': ekf.x[IX], 'py': ekf.x[IY], 'th': ekf.x[ITH], 'v': ekf.x[IV], 'w': ekf.x[IW],
                   'Pxx': P[0, 0], 'Pyy': P[1, 1], 'Ptt': P[2, 2], 'Pxy': P[0, 1], 'Pvv': P[3, 3],
                   'zhat': b['zhat'] if b else NAN, 'innov': b['e'] if b else NAN, 'S': b['S'] if b else NAN,
                   'nis': b['nis'] if b else NAN, 'accepted': int(b['accepted']) if b else '',
                   'K_px': b['K'][0] if b else NAN, 'K_py': b['K'][1] if b else NAN, 'K_th': b['K'][2] if b else NAN,
                   'odo_x': odo.x, 'odo_y': odo.y, 'odo_th': odo.th,
                   'pitch_deg': math.degrees(det.pitch_rad) if det else NAN, 'side_px': det.side_px if det else NAN,
                   'range_m': det.range if det else NAN, 'yaw_imu_deg': io.yaw_deg(), 'sdk_x': sx, 'sdk_y': sy,
                   'gimbal_pitch_deg': gp, 'gimbal_yaw_deg': gy,
                   'rpm0': rpm[0], 'rpm1': rpm[1], 'rpm2': rpm[2], 'rpm3': rpm[3],
                   'true_x': true[0], 'true_y': true[1], 'true_th': true[2]}
            row['phase'] = phase
            w.writerow({k: fmt(v) for k, v in row.items()})
            rows.append(row)
            t_prev = t
            if video and fr is not None and fr[2] is not None:
                frame = _annotate(fr[2], det, row, name)
                if writer is None:
                    writer = cv2.VideoWriter(os.path.join(out_dir, f'{name}.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                                             25, (640, 360))
                writer.write(frame)
    finally:
        io.stop()
        fh.close()
        if writer is not None:
            writer.release()

    sx, sy = ekf.sigma_xy
    nis = [r['nis'] for r in rows if r['detected'] and r['phase'] != 'WAIT' and not math.isnan(r['nis'])]
    duration = rows[-1]['t'] if rows else 0.0
    return {
        'trial': name, 'ok': phase == 'SETTLE', 'reason': reason,
        'ekf_x': ekf.x[IX], 'ekf_y': ekf.x[IY], 'ekf_th_deg': math.degrees(ekf.x[ITH]), 'sigma_x': sx, 'sigma_y': sy,
        'sigma_th_deg': math.degrees(math.sqrt(ekf.P[2, 2])),
        'odo_x': odo.x, 'odo_y': odo.y, 'odo_th_deg': math.degrees(odo.th),
        'n_bearing': ekf.n_bearing, 'n_reject': ekf.n_reject, 'n_odom': ekf.n_odom,
        'mean_nis': float(np.mean(nis)) if nis else NAN, 'duration_s': duration,
        'loop_hz': len(rows) / max(duration, 1e-3),
        'detect_rate_moving': (sum(r['detected'] for r in rows if r['phase'] in ('DRIVE', 'BRAKE')) /
                               max(1, sum(1 for r in rows if r['phase'] in ('DRIVE', 'BRAKE')))),
        'pitch_deg': float(np.nanmedian([r['pitch_deg'] for r in rows])) if rows else NAN,
    }
