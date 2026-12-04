"""The K11-K24 function run on the brief's worked example: it must reproduce every number printed there.

Layout truth D = 2.400, y2 = +0.600, y3 = -0.450.  The distance sensor reads 5 % high (D_r = 2.520 m) and the robot
drives s_o = 1.260 m.  sigma_r = 0.126 m, sigma_s = 0.0252 m, sigma_rel = 0.0020 rad.
"""
import math

import numpy as np
import pytest

from rm_map import kf

DR, SO, SR, SS, SREL = 2.520, 1.260, 0.126, 0.0252, 0.0020
Z = {('start', 2): +0.244979, ('start', 3): -0.185348, ('half', 2): +0.484478, ('half', 3): -0.375961}
READINGS = [(Z['start', 2], 2, 'start'), (Z['start', 3], 3, 'start'), (Z['half', 2], 2, 'half'), (Z['half', 3], 3, 'half')]


def test_bearings_follow_from_the_layout():
    """The four noiseless bearings are the truth layout seen from the start (D = 2.4) and halfway (1.2 m on)."""
    for (where, tag), z in Z.items():
        a = 2.400 if where == 'start' else 2.400 - 1.260
        y = 0.600 if tag == 2 else -0.450
        assert math.atan2(y, a) == pytest.approx(z, abs=2e-6)


def test_initialise_K6_K10():
    x, P = kf.initialise(DR, SO, SR, SS, Z['half', 2], Z['half', 3])
    assert SREL ** 2 == pytest.approx(0.00000400)
    assert math.tan(Z['half', 2]) == pytest.approx(0.526316, abs=1e-6)
    assert math.tan(Z['half', 3]) == pytest.approx(-0.394737, abs=1e-6)
    assert x == pytest.approx([2.520, 1.260, 0.663158, -0.497368], abs=1e-6)
    assert np.diag(P) == pytest.approx([0.015876, 0.000635, 0.090, 0.090], abs=1e-6)
    assert np.count_nonzero(P - np.diag(np.diag(P))) == 0


def test_one_update_in_full_K11_K24():
    x, P = kf.initialise(DR, SO, SR, SS, Z['half', 2], Z['half', 3])
    xn, Pn, i = kf.update(x, P, Z['start', 2], 2, 'start', SREL ** 2)
    assert i['a'] == pytest.approx(2.520)                                  # K13
    assert i['q'] == pytest.approx(6.790178, abs=1e-6)                     # K14
    assert i['h'] == pytest.approx(0.257324, abs=1e-6)                     # K15
    assert i['e'] == pytest.approx(-0.012345, abs=1e-6)                    # K16
    assert i['H'] == pytest.approx([-0.097664, 0.0, 0.371124, 0.0], abs=1e-6)                     # K17
    assert i['g'] == pytest.approx([-0.00155052, 0.0, 0.03340118, 0.0], abs=1e-8)                 # K18
    assert i['S'] == pytest.approx(0.01255142, abs=1e-8)                   # K19
    assert i['S'] - SREL ** 2 == pytest.approx(0.01254742, abs=1e-8)
    assert round(i['d2'], 2) == 0.01 and i['accepted']                     # K20
    assert i['K'] == pytest.approx([-0.1235, 0.0, 2.6611, 0.0], abs=1e-4)   # K21
    assert xn == pytest.approx([2.5215, 1.2600, 0.6303, -0.4974], abs=1e-4)  # K22
    assert math.sqrt(P[0, 0]) == pytest.approx(0.1260, abs=1e-4)           # K24
    assert math.sqrt(Pn[0, 0]) == pytest.approx(0.1252, abs=1e-4)
    assert math.sqrt(P[2, 2]) == pytest.approx(0.3000, abs=1e-4)
    assert math.sqrt(Pn[2, 2]) == pytest.approx(0.0334, abs=1e-4)
    assert i['diag_ok'] and i['sym_ok']                                     # K24 check
    assert np.array_equal(Pn, Pn.T)                                         # K23: symmetric by construction
    # substitute back: the surprise at the new state
    assert kf.wrap(Z['start', 2] - math.atan2(xn[2], xn[0])) == pytest.approx(0.000028, abs=1e-6)


@pytest.mark.parametrize('passes, D, s, sD, d12, s12, d13, s13, d23, s23', [
    (1, 2.410, 1.270, 0.051, 0.602, 0.015, 0.450, 0.012, 1.053, 0.026),
    (10, 2.424, 1.273, 0.044, 0.606, 0.011, 0.454, 0.008, 1.060, 0.020),
    (100, 2.424, 1.273, 0.044, 0.606, 0.011, 0.455, 0.008, 1.061, 0.019),
])
def test_all_four_readings_again_and_again(passes, D, s, sD, d12, s12, d13, s13, d23, s23):
    x, P, hist = kf.run(DR, SO, SR, SS, SREL, READINGS, passes=passes)
    out = kf.summary(x, P, hist, DR, SO)
    got = [out['D'], out['s'], out['sD'], out['d12'], out['sd12'], out['d13'], out['sd13'], out['d23'], out['sd23']]
    assert [round(v, 3) for v in got] == pytest.approx([D, s, sD, d12, s12, d13, s13, d23, s23], abs=1.01e-3)
    assert out['P_ok'] and out['n_rej'] == 0


def test_start_row_of_the_table():
    x, P = kf.initialise(DR, SO, SR, SS, Z['half', 2], Z['half', 3])
    assert (x[0], x[1], math.sqrt(P[0, 0])) == pytest.approx((2.520, 1.260, 0.126))


def test_gate_rejects_and_leaves_state_unchanged():
    x, P = kf.initialise(DR, SO, SR, SS, Z['half', 2], Z['half', 3])
    xn, Pn, i = kf.update(x, P, Z['start', 2] + 0.5, 2, 'start', SREL ** 2)
    assert not i['accepted'] and i['d2'] > 3.84
    assert np.array_equal(xn, x) and np.array_equal(Pn, P)


def test_jacobian_matches_numerical_slope():
    x = np.array([2.45, 1.21, 0.58, -0.47])
    for tag, where in ((2, 'start'), (3, 'start'), (2, 'half'), (3, 'half')):
        _, _, i = kf.update(x, np.eye(4), 0.0, tag, where, 1.0, gate=1e9)
        j = 2 if tag == 2 else 3

        def h(v):
            a = v[0] if where == 'start' else v[0] - v[1]
            return math.atan2(v[j], a)
        num = [(h(x + 1e-7 * np.eye(4)[k]) - h(x - 1e-7 * np.eye(4)[k])) / 2e-7 for k in range(4)]
        assert i['H'] == pytest.approx(num, abs=1e-7)


def test_ellipse_semi_axes_use_2448():
    P = np.diag([0.04 ** 2, 0.01, 0.01 ** 2, 0.02 ** 2])
    a, b, _ = kf.ellipse_95(P, 2)
    assert a == pytest.approx(2.448 * 0.04, rel=1e-3) and b == pytest.approx(2.448 * 0.01, rel=1e-3)
