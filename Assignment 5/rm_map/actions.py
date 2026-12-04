"""What the robot does in a trial or a calibration run: look (bursts of pictures), measure the range, drive straight.

Everything returned is raw data (pixel columns, sensor readings, odometry); the filter runs afterwards on the saved
log, so every number in the report can be recomputed from logs/.
"""
import math
import os
import time

import cv2
import numpy as np

from .tags import bearing


class VideoLog:
    """Annotated 640x360 video of what the camera saw (for the submission video)."""

    def __init__(self, path):
        self.path, self.w = path, None

    def add(self, frame, dets, lines):
        if frame is None:
            return
        img = frame[2] if frame[2] is not None else cv2.cvtColor(frame[1], cv2.COLOR_GRAY2BGR)
        img = img.copy()
        for n, d in dets.items():
            cv2.polylines(img, [d.corners.astype(int).reshape(-1, 1, 2)], True, (0, 255, 0), 4)
            cv2.putText(img, f'Tag {n}', (int(d.u) - 50, int(d.v) - int(d.side_px) // 2 - 15), cv2.FONT_HERSHEY_SIMPLEX,
                        1.3, (0, 255, 0), 3, cv2.LINE_AA)
        for i, txt in enumerate(lines):
            for col, th in (((0, 0, 0), 6), ((0, 255, 255), 2)):
                cv2.putText(img, txt, (20, 50 + 45 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.1, col, th, cv2.LINE_AA)
        img = cv2.resize(img, (640, 360))
        if self.w is None:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            self.w = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*'mp4v'), 20, (640, 360))
        self.w.write(img)

    def close(self):
        if self.w is not None:
            self.w.release()


def burst(io, det, cfg, n_frames, label='', video=None, timeout_s=None, echo=print):
    """Collect n_frames pictures in which all three tags are identified.  Returns a list of dicts
    {t, u1, u2, u3, b1, b2, b3, side1, side2, side3} and the number of pictures looked at."""
    alpha, u0 = cfg['alpha_px'], cfg['u0_px']
    out, seen, t0 = [], 0, io.now()
    timeout_s = timeout_s or max(20.0, n_frames / 5.0)
    while len(out) < n_frames and io.now() - t0 < timeout_s:
        fr = io.next_frame(0.3)
        if fr is None:
            continue
        seen += 1
        d = det.detect(fr[1])
        row = None
        if all(k in d for k in (1, 2, 3)):
            row = {'t': fr[0] - t0}
            for k in (1, 2, 3):
                row[f'u{k}'] = d[k].u
                row[f'b{k}'] = bearing(d[k].u, alpha, u0)
                row[f'side{k}'] = d[k].side_px
            out.append(row)
        if video is not None:
            txt = [f'{label}: {len(out)}/{n_frames} frames with all three tags']
            if row:
                txt.append('beta1 %+.2f  beta2 %+.2f  beta3 %+.2f deg' % tuple(math.degrees(row[f'b{k}']) for k in (1, 2, 3)))
            video.add(fr, d, txt)
    if len(out) < n_frames:
        echo(f'  only {len(out)} of {n_frames} pictures showed all three tags ({seen} looked at)')
    return out, seen


def tof_burst(io, n, timeout_s=10.0):
    """n new distance-sensor readings (m)."""
    vals, last, t0 = [], io.tof_m()[0], time.monotonic()
    while len(vals) < n and time.monotonic() - t0 < timeout_s:
        seq, r = io.tof_m()
        if seq != last and r == r:
            vals.append(r)
            last = seq
        else:
            time.sleep(0.005)
    return vals


def drive_straight(io, cfg, target_m, video=None, det=None, echo=print):
    """Drive forward by target_m measured by the chosen odometry, holding the IMU heading of the start.
    Speed ramps up at accel, holds v_max, and brakes so that it comes to rest at the target.
    Returns the log of the drive and the final travel figures once the robot stands still."""
    src = cfg['travel_source']
    vmax, acc, dec, lead, kh = cfg['v_max_mps'], cfg['accel_mps2'], cfg['decel_mps2'], cfg['stop_lead_s'], cfg['yaw_hold_dps_per_deg']
    io.reset_travel()
    yaw0 = io.yaw_deg()
    track, v, phase, t0, tp = [], 0.0, 'DRIVE', io.now(), io.now()
    while True:
        fr = io.next_frame(0.1) if video is not None else None
        if fr is None:
            io.wait(0.02)
        t = io.now()
        dt = max(t - tp, 0.0)
        tp = t
        tr = io.travel()
        s = tr[src]
        yaw = io.yaw_deg()
        dyaw = (yaw - yaw0) if yaw == yaw and yaw0 == yaw0 else 0.0
        if phase == 'DRIVE':
            if s >= target_m - v * v / (2 * dec) - v * lead or t - t0 > cfg['drive_timeout_s']:
                phase = 'BRAKE'
            else:
                v = min(vmax, v + acc * dt)
        if phase == 'BRAKE':
            v = max(0.0, v - dec * dt)
        z = float(np.clip(-kh * dyaw, -10, 10))      # SDK z clockwise positive: turn back toward yaw0
        if v > 0:
            io.drive(v, z)
        else:
            io.stop()
        track.append({'t': t - t0, 'v_cmd': v, 's_sdk': tr['sdk'], 's_wheel': tr['wheel'], 'y_sdk': tr.get('sdk_y', float('nan')),
                      'yaw_deg': yaw, 'z_dps': z})
        if video is not None and fr is not None:
            d = det.detect(fr[1]) if det is not None else {}
            video.add(fr, d, [f'DRIVE to {target_m:.3f} m ({src} odometry)', f'travel {s:.3f} m   v {v:.2f} m/s',
                              f'heading change {dyaw:+.2f} deg'])
        if phase == 'BRAKE' and v == 0.0:
            break
    io.stop()
    t_end = io.now()
    while io.now() - t_end < cfg['settle_s']:
        fr = io.next_frame(0.1) if video is not None else None
        if fr is None:
            io.wait(0.02)
        elif video is not None:
            video.add(fr, det.detect(fr[1]) if det is not None else {}, ['SETTLE', f'travel {io.travel()[src]:.3f} m'])
    tr = io.travel()
    yaw = io.yaw_deg()
    return {'track': track, 'target_m': target_m, 'travel_source': src, 's_sdk': tr['sdk'], 's_wheel': tr['wheel'],
            's_o': tr[src], 'y_sdk': tr.get('sdk_y', float('nan')), 'yaw0_deg': yaw0, 'yaw_end_deg': yaw,
            'dyaw_deg': (yaw - yaw0) if yaw == yaw and yaw0 == yaw0 else float('nan'), 'duration_s': t_end - t0}
