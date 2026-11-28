"""Robot interface used by the trial runner.

SdkIO  - the real RoboMaster EP through the DJI `robomaster` Python SDK (USB rndis or Wi-Fi AP).
SimIO  - an offline simulator with the same interface (true pose, wheel encoders with a scale error, a slowly
         drifting heading, camera frames RENDERED from the true pose of a tag beside the path).  It exists only to
         test the code; its numbers are never written to logs/ or used in the report.

Wheel odometry (Lecture 11B): the four ESC speeds (rpm) give the body rates.  For each wheel i, s_i = +1 or -1
turns the raw rpm into "forward-positive", and side_i = +1 (right) or -1 (left):

        v     = r_w / 4                 * sum_i  s_i w_i
        omega = r_w / (4 (lx + ly)) * k_w * sum_i  side_i s_i w_i        (w_i in rad/s, omega anticlockwise)

s_i and side_i are identified on the robot by `run_trials.py odomcal`; k_w scales omega to the gyro once.

Interface:  now(), odom() -> (seq, t, v, omega), next_frame(timeout) -> (t_rx, gray, bgr) | None,
            drive(v, omega), stop(), battery(), yaw_deg(), sdk_xy(), close()
"""
import math
import threading
import time
from collections import deque

import numpy as np

RPM = 2 * math.pi / 60.0


def wheel_body_rates(rpm, cfg):
    k, db = cfg.get('rpm_scale', 1.0), cfg.get('rpm_deadband', 0)
    # the ESCs report about +-9 rpm of jitter with the wheels standing still: when ALL four are inside the deadband
    # the robot is standing and reads exactly 0 (a single slow wheel in a turn is kept)
    if all(abs(x) <= db for x in rpm):
        return 0.0, 0.0
    w = [k * RPM * cfg['esc_sign'][i] * rpm[i] for i in range(4)]
    v = cfg['wheel_radius_m'] / 4.0 * sum(w)
    om = cfg['wheel_radius_m'] / (4.0 * cfg['lx_plus_ly_m']) * sum(cfg['esc_side'][i] * w[i] for i in range(4))
    return v, om * cfg.get('omega_scale', 1.0)


class RobotLinkLost(RuntimeError):
    """No camera frame for LINK_TIMEOUT_S seconds: the link to the robot is gone."""


class SdkIO:
    LINK_TIMEOUT_S = 6.0

    def __init__(self, cfg, conn='rndis', resolution='720p'):
        from robomaster import robot
        self.cfg = cfg
        self.ep = robot.Robot()
        if self.ep.initialize(conn_type=conn) is False:
            raise ConnectionError('the robot did not answer')
        self._lock = threading.Lock()
        self._last_frame = time.monotonic()
        self._odom = (0, time.monotonic(), 0.0, 0.0)
        self._rpm = [0, 0, 0, 0]
        self._yaw = float('nan')
        self._pos = (0.0, 0.0)
        self._batt = float('nan')
        self._gimbal = (float('nan'), float('nan'))
        # camera fixed to the chassis: gimbal follows the chassis yaw, pointed straight ahead and level
        try:
            self.ep.set_robot_mode(mode=robot.CHASSIS_LEAD)
            self.ep.gimbal.recenter(pitch_speed=60, yaw_speed=60).wait_for_completed(timeout=5)
        except Exception:  # noqa: BLE001
            pass
        try:
            self.ep.gimbal.sub_angle(freq=20, callback=self._on_gimbal)
        except Exception:  # noqa: BLE001
            pass
        self.ep.battery.sub_battery_info(freq=1, callback=self._on_batt)
        self.ep.chassis.sub_attitude(freq=20, callback=self._on_att)
        self.ep.chassis.sub_esc(freq=cfg['odom_hz'], callback=self._on_esc)
        self.ep.chassis.sub_position(cs=0, freq=20, callback=self._on_pos)
        self.ep.camera.start_video_stream(display=False, resolution=resolution)

    def _on_esc(self, info):
        rpm = list(info[0])
        v, w = wheel_body_rates(rpm, self.cfg)
        with self._lock:
            self._odom = (self._odom[0] + 1, time.monotonic(), v, w)
            self._rpm = rpm

    def _on_att(self, info):
        with self._lock:
            self._yaw = float(info[0])

    def _on_pos(self, info):
        with self._lock:
            self._pos = (float(info[0]), float(info[1]))

    def _on_gimbal(self, info):
        with self._lock:
            self._gimbal = (float(info[0]), float(info[1]))   # pitch, yaw relative to the chassis (deg)

    def gimbal_deg(self):
        """(pitch, yaw) of the gimbal relative to the chassis, as the SDK reports them.  Logged only."""
        with self._lock:
            return self._gimbal

    def _on_batt(self, p):
        self._batt = p

    def now(self):
        return time.monotonic()

    def odom(self):
        with self._lock:
            return self._odom

    def rpm(self):
        with self._lock:
            return list(self._rpm)

    def yaw_deg(self):
        """IMU yaw (SDK: clockwise positive).  Logged for reference only, never fed to the filter (11B A7)."""
        with self._lock:
            return self._yaw

    def sdk_xy(self):
        with self._lock:
            return self._pos

    def next_frame(self, timeout=0.3):
        try:
            bgr = self.ep.camera.read_cv2_image(timeout=timeout, strategy='newest')
        except Exception:  # noqa: BLE001
            bgr = None
        if bgr is None:
            if time.monotonic() - self._last_frame > self.LINK_TIMEOUT_S:
                raise RobotLinkLost(f'no camera frame for {self.LINK_TIMEOUT_S:.0f} s')
            return None
        self._last_frame = time.monotonic()
        import cv2
        return time.monotonic(), cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), bgr

    def drive(self, v, omega):
        # SDK z is deg/s clockwise; omega is rad/s anticlockwise.  The chassis stops by itself after 0.5 s
        self.ep.chassis.drive_speed(x=float(v), y=0.0, z=-math.degrees(omega), timeout=0.5)

    def stop(self):
        for _ in range(3):
            try:
                self.ep.chassis.drive_speed(x=0.0, y=0.0, z=0.0)
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.02)

    def battery(self):
        return self._batt

    def close(self):
        self.stop()
        for fn in (self.ep.gimbal.unsub_angle, self.ep.chassis.unsub_esc, self.ep.chassis.unsub_position, self.ep.chassis.unsub_attitude,
                   self.ep.battery.unsub_battery_info, self.ep.camera.stop_video_stream, self.ep.close):
            try:
                fn()
            except Exception:  # noqa: BLE001
                pass


class SimIO:
    """Simulated EP driving along +x past a tag at (mx, my).  All randomness comes from `seed`."""

    def __init__(self, cfg, seed=0, fps=30.0, latency_s=0.08, tau_s=0.15, wheel_scale_err=None, yaw_rate_bias=None,
                 start_err_xy=0.004, start_err_deg=0.7, pixel_noise=3.0, cam_height_above_tag_m=0.10,
                 pitch_deg=None, tag_err_m=0.0, size_wh=(1280, 720)):
        from .tag import make_tag_image
        self.cfg, self.rng = cfg, np.random.default_rng(seed)
        self.K, self.size_wh, self.fps, self.L, self.tau = np.asarray(cfg['K'], float), size_wh, fps, latency_s, tau_s
        self.tag_img = make_tag_image(cfg['tag_id'])
        self.scale = 1.0 + (self.rng.normal(0, 0.02) if wheel_scale_err is None else wheel_scale_err)
        self.w_bias = self.rng.normal(0, 0.006) if yaw_rate_bias is None else yaw_rate_bias
        self.pitch = math.radians(cfg.get('camera_pitch_deg', 20.0) if pitch_deg is None else pitch_deg)
        self.cam_up = cam_height_above_tag_m
        self.pixel_noise = pixel_noise
        # the tag really stands here; the filter is told cfg's (surveyed) position
        self.tag = (cfg['tag_x_m'] + self.rng.normal(0, tag_err_m), cfg['tag_y_m'] + self.rng.normal(0, tag_err_m))
        ang = math.atan2(-self.tag[1], cfg['tag_face_x_m'] - self.tag[0])  # tag faces this point on the path
        self.tag_normal = (math.cos(ang), math.sin(ang))
        self.x = self.rng.normal(0, start_err_xy)
        self.y = self.rng.normal(0, start_err_xy)
        self.th = math.radians(self.rng.normal(0, start_err_deg))
        self.v = self.w = 0.0
        self.t = 0.0
        self.cmd = (0.0, 0.0)
        self.seq = 0
        self._odom = (0, 0.0, 0.0, 0.0)
        self._next_odom = 0.0
        self.hist = deque(maxlen=200)
        self.hist.append((self.t, self.x, self.y, self.th))

    def true_pose(self):
        return self.x, self.y, self.th

    def now(self):
        return self.t

    def odom(self):
        return self._odom

    def rpm(self):
        return [0, 0, 0, 0]

    def yaw_deg(self):
        return -math.degrees(self.th)

    def sdk_xy(self):
        return float('nan'), float('nan')

    def gimbal_deg(self):
        return float('nan'), float('nan')

    def drive(self, v, omega):
        self.cmd = (v, omega)

    def stop(self):
        self.cmd = (0.0, 0.0)

    def battery(self):
        return 100

    def close(self):
        pass

    def _step(self, dt):
        vc, wc = self.cmd
        k = 1.0 - math.exp(-dt / self.tau)
        self.v += (vc - self.v) * k
        self.w += (wc - self.w) * k
        w_true = self.w + (self.w_bias if abs(self.v) > 0.01 else 0.0)
        self.x += self.v * math.cos(self.th) * dt
        self.y += self.v * math.sin(self.th) * dt
        self.th += w_true * dt
        self.t += dt
        self.hist.append((self.t, self.x, self.y, self.th))
        if self.t >= self._next_odom:
            self._next_odom += 1.0 / self.cfg['odom_hz']
            # the encoders read the wheels (with a scale error), not the floor; omega_true includes the drift
            v_m = self.scale * self.v + self.rng.normal(0, 0.002)
            w_m = self.scale * self.w + self.rng.normal(0, 0.004)
            self.seq += 1
            self._odom = (self.seq, self.t, v_m, w_m)

    def _pose_at(self, t):
        best = self.hist[0]
        for p in self.hist:
            if p[0] <= t:
                best = p
        return best

    def _render(self, pose):
        from .tag import render_tag
        _, x, y, th = pose
        c = self.cfg['cam_fwd_m']
        cx, cy = x + c * math.cos(th), y + c * math.sin(th)
        ct, st = math.cos(th), math.sin(th)

        def to_opt(vw):  # world vector -> robot (x fwd, y left, z up) -> level optical -> pitched optical
            xr, yr = ct * vw[0] + st * vw[1], -st * vw[0] + ct * vw[1]
            lvl = np.array([-yr, -vw[2], xr])
            p = self.pitch
            Rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
            return Rx @ lvl

        n = np.array([self.tag_normal[0], self.tag_normal[1], 0.0])
        up = np.array([0.0, 0.0, 1.0])
        x_tag = np.cross(up, n)
        R_ct = np.column_stack([to_opt(x_tag), to_opt(up), to_opt(n)])
        t_ct = to_opt(np.array([self.tag[0] - cx, self.tag[1] - cy, -self.cam_up]))
        if t_ct[2] <= 0.05:
            return np.full((self.size_wh[1], self.size_wh[0]), 150, np.uint8)
        img = render_tag(self.K, self.size_wh, self.tag_img, self.cfg['tag_size_m'], R_ct, t_ct)
        if self.pixel_noise:
            img = np.clip(img + self.rng.normal(0, self.pixel_noise, img.shape), 0, 255).astype(np.uint8)
        return img

    def next_frame(self, timeout=0.3):
        period = 1.0 / self.fps
        for _ in range(3):
            self._step(period / 3)
        return self.t, self._render(self._pose_at(self.t - self.L)), None
