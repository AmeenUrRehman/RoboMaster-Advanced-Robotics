"""Robot interface.

SdkIO - the real RoboMaster EP Core through DJI's `robomaster` SDK (USB rndis by default, or the robot's Wi-Fi AP).
SimIO - an offline stand-in with the same interface, used only to test the code end to end before the session
        (pictures rendered from a known layout, a distance sensor with a bias, odometry with a scale error, a robot
        that drifts sideways).  Its numbers never go into logs/ or the report.

Interface used by the runner:
    now()                    monotonic seconds
    next_frame(timeout)      (t, gray, bgr) or None
    tof_m()                  (seq, metres) of the latest distance-sensor reading
    travel()                 dict of the travel since reset_travel(): 'sdk' (DJI chassis position x), 'wheel'
                             (our ESC integration, Phase 4 calibration)
    reset_travel()
    yaw_deg()                IMU yaw, SDK convention (clockwise positive)
    drive(vx, z_dps), stop(), battery(), close()
"""
import math
import threading
import time

import numpy as np

RPM = 2 * math.pi / 60.0


def wheel_speed(rpm, cfg):
    """Forward speed from the four ESC readings (Phase 4, Lecture 11B): v = r_w/4 * sum s_i w_i."""
    if all(abs(x) <= cfg.get('rpm_deadband', 0) for x in rpm):
        return 0.0
    return cfg['wheel_radius_m'] / 4.0 * sum(cfg.get('rpm_scale', 1.0) * RPM * cfg['esc_sign'][i] * rpm[i] for i in range(4))


class RobotLinkLost(RuntimeError):
    pass


class SdkIO:
    LINK_TIMEOUT_S = 6.0

    def __init__(self, cfg, conn='rndis'):
        from robomaster import robot
        self.cfg = cfg
        self.ep = robot.Robot()
        if self.ep.initialize(conn_type=conn) is False:
            raise ConnectionError('the robot did not answer')
        self._lock = threading.Lock()
        self._last_frame = time.monotonic()
        self._yaw, self._pos, self._batt = float('nan'), (0.0, 0.0), float('nan')
        self._tof = (0, float('nan'), [float('nan')] * 4)
        self._wheel_s, self._t_esc, self._rpm = 0.0, None, [0, 0, 0, 0]
        self._pos0 = (0.0, 0.0)
        self._markers = (0, [])
        self._gimbal = (float('nan'), float('nan'))
        # the camera is fixed to the chassis: gimbal follows the chassis, pointed straight ahead and level
        try:
            self.ep.set_robot_mode(mode=robot.CHASSIS_LEAD)
            self.ep.gimbal.recenter(pitch_speed=60, yaw_speed=60).wait_for_completed(timeout=5)
        except Exception:  # noqa: BLE001
            pass
        try:
            self.ep.gimbal.sub_angle(freq=20, callback=self._on_gimbal)
        except Exception:  # noqa: BLE001
            pass
        self.ep.battery.sub_battery_info(freq=1, callback=lambda p: setattr(self, '_batt', p))
        self.ep.chassis.sub_attitude(freq=20, callback=self._on_att)
        self.ep.chassis.sub_esc(freq=cfg.get('odom_hz', 10), callback=self._on_esc)
        self.ep.chassis.sub_position(cs=1, freq=20, callback=self._on_pos)
        self.ep.sensor.sub_distance(freq=cfg.get('tof_hz', 20), callback=self._on_tof)
        self.ep.camera.start_video_stream(display=False, resolution='720p')
        self.dji_on = False

    # ---- callbacks
    def _on_att(self, info):
        with self._lock:
            self._yaw = float(info[0])

    def _on_pos(self, info):
        with self._lock:
            self._pos = (float(info[0]), float(info[1]))

    def _on_esc(self, info):
        rpm = list(info[0])
        t = time.monotonic()
        with self._lock:
            if self._t_esc is not None:
                self._wheel_s += wheel_speed(rpm, self.cfg) * (t - self._t_esc)
            self._t_esc, self._rpm = t, rpm

    def _on_tof(self, dist):
        with self._lock:
            d = [float(x) for x in dist]
            self._tof = (self._tof[0] + 1, d[self.cfg.get('tof_index', 0)] / 1000.0, d)

    def _on_gimbal(self, info):
        with self._lock:
            self._gimbal = (float(info[0]), float(info[1]))      # pitch, yaw relative to the chassis (deg)

    def gimbal_deg(self):
        with self._lock:
            return self._gimbal

    def _on_markers(self, info):
        with self._lock:
            self._markers = (time.monotonic(), list(info))

    # ---- interface
    def now(self):
        return time.monotonic()

    def wait(self, dt):
        time.sleep(dt)

    def tof_m(self):
        with self._lock:
            return self._tof[0], self._tof[1]

    def tof_all_mm(self):
        with self._lock:
            return list(self._tof[2])

    def reset_travel(self):
        with self._lock:
            self._pos0 = self._pos
            self._wheel_s = 0.0

    def travel(self):
        with self._lock:
            dx, dy = self._pos[0] - self._pos0[0], self._pos[1] - self._pos0[1]
            # straight forward drive: the distance moved in the plane; the sideways part is kept separately
            # (the SDK frame is the robot's frame when the subscription started, not this trial's start)
            return {'sdk': math.hypot(dx, dy), 'sdk_dx': dx, 'sdk_y': dy, 'wheel': self._wheel_s}

    def yaw_deg(self):
        with self._lock:
            return self._yaw

    def rpm(self):
        with self._lock:
            return list(self._rpm)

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

    def dji_markers(self, enable=True):
        """DJI's marker recognition (red official vision markers): latest list of (x, y, w, h, name), x in 0-1."""
        if enable and not self.dji_on:
            self.ep.vision.sub_detect_info(name='marker', color='red', callback=self._on_markers)
            self.dji_on = True
        with self._lock:
            return self._markers

    def drive(self, vx, z_dps=0.0):
        self.ep.chassis.drive_speed(x=float(vx), y=0.0, z=float(z_dps), timeout=0.5)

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
        fns = [self.ep.gimbal.unsub_angle, self.ep.chassis.unsub_esc, self.ep.chassis.unsub_position, self.ep.chassis.unsub_attitude,
               self.ep.sensor.unsub_distance, self.ep.battery.unsub_battery_info, self.ep.camera.stop_video_stream]
        if self.dji_on:
            fns.insert(0, lambda: self.ep.vision.unsub_detect_info(name='marker'))
        for fn in fns + [self.ep.close]:
            try:
                fn()
            except Exception:  # noqa: BLE001
                pass


class SimIO:
    """Simulated EP facing a board with three tags.  World frame = the brief's K1 frame (camera at the start)."""

    def __init__(self, cfg, truth, seed=0, fps=25.0, tof_scale=1.03, tof_noise_m=0.004, odo_scale=None,
                 drift_per_m=0.02, heading_deg=None, pixel_noise=2.0, board_angle_deg=0.0, start_x=0.0):
        from .tags import make_tag_image
        self.cfg, self.truth, self.rng = cfg, truth, np.random.default_rng(seed)
        self.K = np.array(cfg['K_sim'], float)
        self.fps, self.pixel_noise = fps, pixel_noise
        self.tof_scale, self.tof_noise = tof_scale, tof_noise_m
        self.odo_scale = 1.0 + (self.rng.normal(0, 0.015) if odo_scale is None else odo_scale)
        self.drift = self.rng.normal(0, drift_per_m) if drift_per_m else 0.0
        self.th = math.radians(self.rng.normal(0, 0.8) if heading_deg is None else heading_deg)
        self.board_angle = math.radians(board_angle_deg)
        self.imgs = {n: make_tag_image(i) for n, i in zip((1, 2, 3), cfg['tag_ids'])}
        self.x, self.y = float(start_x), 0.0     # camera position in the world frame
        self.v = 0.0
        self.cmd = 0.0
        self.t = 0.0
        self.s_true = 0.0
        self._s0 = 0.0
        self._tof_seq = 0

    # tags in the world: on the line x = D (rotated by board_angle about Tag 1), z = 0 (camera height)
    def _tag_world(self, n):
        D = self.truth['D']
        y = {1: 0.0, 2: self.truth['y2'], 3: self.truth['y3']}[n]
        return D - y * math.sin(self.board_angle), y * math.cos(self.board_angle)

    def now(self):
        return self.t

    def wait(self, dt):
        """Let time pass without taking a picture."""
        self._advance(dt)

    def _advance(self, dt):
        k = 1.0 - math.exp(-dt / 0.15)
        self.v += (self.cmd - self.v) * k
        ds = self.v * dt
        self.x += ds * math.cos(self.th)
        self.y += ds * math.sin(self.th) + abs(ds) * self.drift
        self.s_true += ds
        self.t += dt

    def next_frame(self, timeout=0.3):
        from .tags import render_tags
        self._advance(1.0 / self.fps)
        half = self.cfg['tag_size_m'] * (8 + 2 * 2) / 8 / 2.0
        ct, st = math.cos(self.th), math.sin(self.th)
        nb = (-math.cos(self.board_angle), -math.sin(self.board_angle))   # board faces back toward the start
        tb = (nb[1], -nb[0])                                               # along the board, to the left (+y)
        items = []
        for n in (1, 2, 3):
            tx, ty = self._tag_world(n)
            cs = []
            for a, b in ((-1, 1), (1, 1), (1, -1), (-1, -1)):    # left/right (as seen), up/down
                # seen from the camera, "right" on the sheet is toward -y (the robot's right)
                wx = tx - a * half * tb[0]
                wy = ty - a * half * tb[1]
                rx, ry = wx - self.x, wy - self.y
                fwd, left = ct * rx + st * ry, -st * rx + ct * ry
                cs.append([-left, -b * half, fwd])
            items.append((self.imgs[n], cs))
        img = render_tags(self.K, (1280, 720), items)
        if self.pixel_noise:
            img = np.clip(img + self.rng.normal(0, self.pixel_noise, img.shape), 0, 255).astype(np.uint8)
        return self.t, img, None

    def tof_m(self):
        self._tof_seq += 1
        # the sensor sits dx ahead of the camera and measures the board straight ahead
        r_true = (self.truth['D'] - self.x) - self.cfg['tof_ahead_of_camera_m']
        return self._tof_seq, self.tof_scale * r_true + self.rng.normal(0, self.tof_noise)

    def tof_all_mm(self):
        return [1000 * self.tof_m()[1], 0, 0, 0]

    def reset_travel(self):
        self._s0 = self.s_true

    def travel(self):
        s = self.s_true - self._s0
        return {'sdk': self.odo_scale * s, 'sdk_y': 0.0, 'wheel': self.odo_scale * s * 1.01}

    def yaw_deg(self):
        return -math.degrees(self.th)

    def rpm(self):
        return [0, 0, 0, 0]

    def drive(self, vx, z_dps=0.0):
        self.cmd = vx

    def stop(self):
        self.cmd = 0.0

    def battery(self):
        return 100

    def dji_markers(self, enable=True):
        return 0, []

    def gimbal_deg(self):
        return 0.0, 0.0

    def close(self):
        pass


# ------------------------------------------------------------------------------------------------ camera range
class CameraRange:
    """The range D_r from the camera instead of the ToF sensor (used when the ToF module is not detected).

    Tag 1's black square is a known width w_m (150 mm).  For a square facing the camera (the board is square to the
    path), its horizontal width in the picture is alpha * w_m / Z wherever it sits across the picture, so
        r = alpha * w_m / w_px,
    with w_px the mean length of the square's top and bottom edges and Z the depth from the camera lens to the board.
    The reading is at the camera, so the sensor offset is zero.  N6 calibrates it against the tape like the ToF;
    its scale correction absorbs an error in alpha or in the printed size.

    Wraps any IO object: tof_m() reads the next camera frame; everything else passes through."""

    def __init__(self, io, det, cfg):
        self._io, self._det, self.cfg = io, det, cfg
        self._seq, self._last = 0, float('nan')

    def __getattr__(self, name):
        return getattr(self._io, name)

    def tof_m(self):
        fr = self._io.next_frame(0.3)
        if fr is None:
            return self._seq, float('nan')
        d = self._det.detect(fr[1])
        if 1 not in d:
            return self._seq, float('nan')
        c = d[1].corners
        w_px = 0.5 * (np.linalg.norm(c[1] - c[0]) + np.linalg.norm(c[2] - c[3]))
        self._seq += 1
        self._last = self.cfg['alpha_px'] * self.cfg['tag_size_m'] / w_px
        return self._seq, self._last

    def tof_all_mm(self):
        return [1000 * self._last, 0, 0, 0]
