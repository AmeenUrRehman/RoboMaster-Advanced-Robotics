"""Extended Kalman filter for the five-state EP model, in the course's notation.

    predict   mu_bar = f(mu, u)                              (11A)
              P_bar  = F P F^T + Q                           (13B.3)   [skipped when propagate=False]
    correct   S = H P_bar H^T + R,   K = P_bar H^T S^-1      (13A.4)
              mu = mu_bar + K e,     P = P_bar - K H P_bar   (13A.5)
              e = z - h(mu_bar), wrapped for the bearing     (12B.4)

Q is the motion noise and R the sensor noise (the course's convention; Chapter 14 of the notes swaps the letters).

Q per step (the robot leaving its model, 13B slide 9).  Every term is a rate (per metre driven or per second), so
Q does not depend on how fast the loop runs:
    pose:  slip along the heading q_along |ds| and across it q_cross |ds|  (m^2 per m, ds = v dt),
           rotated into W by theta, plus q_pose dt (m^2/s) so P keeps growing slowly while the robot stands
    theta: q_theta_m |ds| + q_theta_s dt   (rad^2 per m driven, rad^2 per s)
    v, omega: the command not delivered exactly, G Qu G^T with Qu = diag(sigma_a^2, sigma_alpha^2)  (13B slide 12)

`propagate=False` keeps the mean prediction but leaves P unchanged in the time update (the optional investigation).
"""
import math

import numpy as np

from .models import (F_jac, G_jac, H_ODOM, H_bearing, ITH, IV, IX, IY, N, f, h_bearing, wrap)


class EKF5:
    def __init__(self, x0, P0, cfg, propagate=True):
        self.x = np.asarray(x0, float).copy()
        self.P = np.asarray(P0, float).copy()
        self.cfg = cfg
        self.propagate = propagate
        self.tag = (cfg['tag_x_m'], cfg['tag_y_m'])
        self.cam_fwd = cfg['cam_fwd_m']
        self.n_bearing = self.n_reject = self.n_odom = 0
        self.last = {}

    # ---------------------------------------------------------------- noise models
    def Q(self, dt):
        c = self.cfg
        ds, th = abs(self.x[IV]) * dt, self.x[ITH]
        Rt = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        Qp = Rt @ np.diag([c['q_along'] * ds, c['q_cross'] * ds]) @ Rt.T + np.eye(2) * c['q_pose'] * dt
        G = G_jac(dt)
        Qu = np.diag([c['sigma_a'] ** 2, c['sigma_alpha'] ** 2])
        Q = G @ Qu @ G.T
        Q[:2, :2] += Qp
        Q[ITH, ITH] += c['q_theta_m'] * ds + c['q_theta_s'] * dt
        return Q

    def R_odom(self):
        return np.diag([self.cfg['sigma_odom_v'] ** 2, self.cfg['sigma_odom_w'] ** 2])

    def R_bearing(self):
        return math.radians(self.cfg['sigma_bearing_deg']) ** 2

    # ---------------------------------------------------------------- steps
    def predict(self, u, dt):
        if dt <= 0:
            return
        F = F_jac(self.x, dt)                 # evaluated at the old mean, before it moves
        Q = self.Q(dt)
        self.x = f(self.x, u, dt)
        self.x[ITH] = wrap(self.x[ITH])
        if self.propagate:
            self.P = F @ self.P @ F.T + Q     # (13B.3)
        self.P = 0.5 * (self.P + self.P.T)

    def _correct(self, e, H, R):
        """(13A.4) and (13A.5).  e is the (already wrapped) innovation."""
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ e
        self.x[ITH] = wrap(self.x[ITH])
        self.P = self.P - K @ H @ self.P
        self.P = 0.5 * (self.P + self.P.T)
        return S, K

    def update_odom(self, v_meas, w_meas):
        H = H_ODOM
        e = np.array([v_meas - self.x[IV], w_meas - self.x[4]])
        S, K = self._correct(e, H, self.R_odom())
        self.n_odom += 1
        return {'e': e, 'S': S, 'K': K}

    def update_bearing(self, z):
        H = H_bearing(self.x, self.tag, self.cam_fwd)
        zhat = h_bearing(self.x, self.tag, self.cam_fwd)
        e = wrap(z - zhat)                    # (12B.4)
        R = self.R_bearing()
        S = float((H @ self.P @ H.T)[0, 0]) + R
        nis = e * e / S
        gate = self.cfg.get('gate_nis', 16.0)
        info = {'z': z, 'zhat': zhat, 'e': e, 'S': S, 'nis': nis, 'accepted': nis <= gate,
                'K': np.full(N, np.nan), 'H': H.ravel()}
        if nis > gate:
            self.n_reject += 1
            return info
        _, K = self._correct(np.array([e]), H, np.array([[R]]))
        info['K'] = K.ravel()
        self.n_bearing += 1
        return info

    @property
    def sigma_xy(self):
        return math.sqrt(self.P[IX, IX]), math.sqrt(self.P[IY, IY])


def initial_P(cfg):
    return np.diag([cfg['sigma0_xy_m'] ** 2, cfg['sigma0_xy_m'] ** 2, math.radians(cfg['sigma0_theta_deg']) ** 2,
                    cfg['sigma0_v'] ** 2, cfg['sigma0_w'] ** 2])


def step(ekf, ev):
    """One filter cycle from one logged event (the same code runs online and in the offline replay):
    predict over dt with the commanded (a, alpha), then the wheel reading if a new one arrived, then the bearing."""
    out = {}
    ekf.predict((ev['a_u'], ev['alpha_u']), ev['dt'])
    out['x_pred'] = ekf.x.copy()
    out['P_pred'] = ekf.P.copy()
    if ev['odom_new']:
        ekf.update_odom(ev['v_odom'], ev['w_odom'])
    # WAIT: the start pose is KNOWN (brief), so waiting bearings only feed the start check, not the filter.
    # (Trial 4 showed why: a stale first frame, 5 deg off, was fused and tilted the heading for the whole run.)
    if ev['detected'] and ev.get('use_bearing', 1) and ev.get('phase') != 'WAIT':
        out['bearing'] = ekf.update_bearing(ev['z_bearing'])
    return out


class DeadReckoning:
    """Odometry alone: the wheel (v, omega) integrated with the same unicycle, no camera, no filter."""

    def __init__(self, x0=(0.0, 0.0, 0.0)):
        self.x, self.y, self.th = x0

    def step(self, v, w, dt):
        if dt <= 0:
            return
        self.x += v * math.cos(self.th) * dt
        self.y += v * math.sin(self.th) * dt
        self.th = wrap(self.th + w * dt)
