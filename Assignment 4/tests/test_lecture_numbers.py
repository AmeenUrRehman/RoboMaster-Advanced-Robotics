"""The filter checked against the worked numbers printed in Lectures 11A, 11B, 12A, 12B, 13A and 13B."""
import math

import numpy as np
import pytest

from rm_ekf.ekf import EKF5
from rm_ekf.models import F_jac, H_bearing, f, h_bearing, numerical_jacobian, wrap

# 12A slide 'Step 4': tag (3, 1), predicted pose (1.00, 0.40, 0.10), prior P (13A A12 adds the v, omega block)
TAG = (3.0, 1.0)
X12A = np.array([1.0, 0.4, 0.1, 0.8, 0.3])
P12A = np.zeros((5, 5))
P12A[0, 0], P12A[0, 1], P12A[1, 1], P12A[2, 2] = 0.09, 0.02, 0.06, 0.01
P12A[1, 0] = 0.02
P12A[3, 3], P12A[0, 3], P12A[3, 0], P12A[4, 4] = 0.32, 0.08, 0.08, 0.05


def cfg_for(r_phiphi):
    return {'tag_x_m': TAG[0], 'tag_y_m': TAG[1], 'cam_fwd_m': 0.0, 'sigma_bearing_deg': math.degrees(math.sqrt(r_phiphi)),
            'gate_nis': 1e9, 'sigma_odom_v': 0.2, 'sigma_odom_w': 0.1}


def test_11A_F_entries():
    F = F_jac(np.array([0, 0, 0.6, 0.8, 0]), 0.1)
    assert F[0, 2] == pytest.approx(-0.0452, abs=5e-5)
    assert F[1, 2] == pytest.approx(0.0660, abs=5e-5)
    assert F[0, 3] == pytest.approx(0.0825, abs=5e-5)
    assert F[1, 3] == pytest.approx(0.0565, abs=5e-5)
    assert F[2, 4] == pytest.approx(0.1)
    assert np.linalg.det(F) == pytest.approx(1.0)


def test_11A_F_against_slope():
    x = np.array([1.0, 2.0, 0.6, 0.8, 0.3])
    Fn = numerical_jacobian(lambda s: f(s, (0.2, 0.1), 0.1), x)
    assert np.max(np.abs(Fn - F_jac(x, 0.1))) < 1e-7


def test_11B_wheel_update_moves_px_444():
    ekf = EKF5([1.0, 2.0, 0.6, 0.8, 0.3], P12A, {**cfg_for(0.01), 'sigma_odom_v': 0.2, 'sigma_odom_w': 1e3})
    ekf.P = np.diag([0.09, 0.06, 0.01, 0.32, 0.05])
    ekf.P[0, 3] = ekf.P[3, 0] = 0.08
    ekf.update_odom(0.6, 0.3)
    assert ekf.x[0] == pytest.approx(0.9556, abs=5e-5)     # px moved -4.44 cm
    assert ekf.x[3] == pytest.approx(0.6222, abs=5e-5)


def test_12A_bearing_row_and_gain():
    H = H_bearing(X12A, TAG)
    assert H[0, :3] == pytest.approx([0.1376, -0.4587, -1.0], abs=5e-5)
    assert h_bearing(X12A, TAG) == pytest.approx(0.1915, abs=5e-5)
    ekf = EKF5(X12A, P12A, cfg_for(0.01))
    info = ekf.update_bearing(0.25)
    assert info['e'] == pytest.approx(0.0585, abs=5e-5)
    assert info['S'] == pytest.approx(0.03180, abs=5e-5)
    assert info['K'][1] == pytest.approx(-0.779, abs=5e-4)            # (12A.4)
    assert ekf.x[1] - X12A[1] == pytest.approx(-0.0456, abs=5e-5)     # py moves -4.56 cm


def test_13A_covariance_update():
    ekf = EKF5(X12A, P12A, cfg_for(0.01))
    ekf.update_bearing(0.25)
    d = np.diag(ekf.P)
    assert d == pytest.approx([0.08968, 0.04071, 0.00686, 0.31619, 0.05000], abs=5e-6)
    assert np.all(np.linalg.eigvalsh(ekf.P) >= -1e-12)


def test_13A_lemma():
    H = H_bearing(X12A, TAG)
    R = np.array([[0.01]])
    Pb = P12A.copy()
    lhs = np.linalg.inv(H.T @ np.linalg.inv(R) @ H + np.linalg.inv(Pb))
    S = H @ Pb @ H.T + R
    rhs = Pb - Pb @ H.T @ np.linalg.inv(S) @ H @ Pb
    assert np.max(np.abs(lhs - rhs)) < 1e-9


def test_13B_A7_frozen_gain_collapse():
    """Six corrections from the same tag with no predict: the y gain falls as printed in 13B A7."""
    ekf = EKF5(X12A, P12A, cfg_for(0.01))
    expected = [-0.7788, -0.4621, -0.3285, -0.2548, -0.2081, -0.1759]
    for k_exp in expected:
        x_before = ekf.x.copy()
        zhat = h_bearing(ekf.x, TAG)
        info = ekf.update_bearing(zhat)          # a reading equal to the prediction: x stays, only P moves
        assert info['K'][1] == pytest.approx(k_exp, abs=5e-4)
        assert np.allclose(ekf.x, x_before)
    assert ekf.P[1, 1] == pytest.approx(0.033858, abs=5e-6)


def test_13B_one_predict():
    """13B slide 14: Monday's posterior through F (theta = 0.6, v = 0.8, dt = 0.1) plus Q."""
    ekf = EKF5(X12A, P12A, cfg_for(0.01))
    ekf.update_bearing(0.25)
    F = F_jac(np.array([0, 0, 0.6, 0.8, 0]), 0.1)
    Q = np.diag([1e-4, 1e-4, 1e-4, 0.0025, 0.0025])
    Pb = F @ ekf.P @ F.T + Q
    assert np.diag(Pb) == pytest.approx([0.10485, 0.04181, 0.00746, 0.31869, 0.05250], abs=5e-6)


def test_12B_wrap():
    assert wrap(-6.2715) == pytest.approx(0.0117, abs=5e-5)
    assert wrap(3.1915 + 2 * math.pi) == pytest.approx(3.1915 - 2 * math.pi, abs=1e-12)


def test_12B_wrap_inside_update():
    """Tag dead astern (12B slide 5): the update must act on 0.0117 rad, not -6.27."""
    x = X12A.copy()
    x[2] = -2.90
    ekf = EKF5(x, P12A, cfg_for(0.01))
    info = ekf.update_bearing(-3.0800)
    assert info['e'] == pytest.approx(0.0117, abs=5e-4)
    assert abs(ekf.x[1] - x[1]) < 0.02


@pytest.mark.parametrize('c', [0.0, 0.12, -0.05])
def test_lever_arm_jacobian(c):
    for x in ([0.3, -0.05, 0.08, 0.2, 0.01], [1.4, 0.02, -0.3, 0.1, 0.0]):
        x = np.array(x)
        Hn = numerical_jacobian(lambda s: h_bearing(s, (2.2, 0.4), c), x)
        assert np.max(np.abs(Hn - H_bearing(x, (2.2, 0.4), c))) < 1e-7


# ---------------------------------------------------------------- project-specific checks (not lecture numbers)
def _proj_cfg():
    from rm_ekf import load_config
    return load_config()


def test_tape_pose_straight_and_turned():
    from rm_ekf.tape import true_pose
    cfg = dict(_proj_cfg(), front_from_centre_m=0.16, rear_from_centre_m=0.16)
    x, y, th = true_pose(150.0, 0.0, 0.0, cfg)
    assert (x, y, th) == pytest.approx((1.50, 0.0, 0.0))
    # front mark 2 cm left, rear mark 2 cm right: heading atan(4/32), centre on the line
    x, y, th = true_pose(150.0, 2.0, -2.0, cfg)
    assert th == pytest.approx(math.asin(0.04 / 0.32))
    assert y == pytest.approx(0.0, abs=1e-12)
    assert x == pytest.approx(0.16 + 1.50 - 0.16 * math.cos(th))


def test_Q_independent_of_loop_rate():
    """Driving 0.1 m in 1 step or in 10 steps adds the same Q (to first order)."""
    cfg = _proj_cfg()
    e = EKF5([0, 0, 0.3, 0.2, 0], np.zeros((5, 5)), dict(cfg, tag_x_m=2, tag_y_m=0.4, cam_fwd_m=0.1))
    q1 = e.Q(0.5)
    q10 = sum(e.Q(0.05) for _ in range(10))
    assert np.allclose(q1[:3, :3], q10[:3, :3], rtol=1e-9)


def test_replay_reproduces_online_filter():
    """The offline replay (optional study) runs the same step() on the logged inputs: same result."""
    import glob
    import csv as _csv
    from rm_ekf.replay import load_events, replay
    files = sorted(glob.glob('logs/trials/trial_*.csv')) or sorted(glob.glob('sim_out/sim_*.csv'))
    if not files:
        pytest.skip('no trial logs')
    cfg = _proj_cfg()
    last = list(_csv.DictReader(open(files[0])))[-1]
    ekf, _ = replay(load_events(files[0]), cfg)
    assert ekf.x[0] == pytest.approx(float(last['px']), abs=2e-4)
    assert ekf.x[1] == pytest.approx(float(last['py']), abs=2e-4)
