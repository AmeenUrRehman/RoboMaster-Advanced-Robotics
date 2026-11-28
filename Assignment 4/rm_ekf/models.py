"""Process and measurement models of the course (Lectures 11A, 11B, 12A, 12B), for one tag at a known place.

State   x = [px, py, theta, v, omega]        world frame W: origin = chassis centre at the start,
                                              x along the path, y to the left, theta anticlockwise from x
Input   u = [a, alpha]                        commanded acceleration and angular acceleration

Process (11A, Euler step of the extended unicycle)
    px'    = px + v cos(theta) dt             py' = py + v sin(theta) dt
    theta' = theta + omega dt                 v'  = v + a dt              omega' = omega + alpha dt
    F = df/dx  (5x5, unit diagonal, det F = 1)        G = df/du (5x2)

Wheel odometry (11B): the four wheel encoders give the body rates, z = [v, omega],  H_odom = [[0 0 0 1 0],[0 0 0 0 1]]

Tag bearing (12A, second row of (12A.1)), with the camera a distance c ahead of the chassis centre:
    camera  (cx, cy) = (px + c cos theta, py + c sin theta)
    dx = mx - cx,  dy = my - cy,  q = dx^2 + dy^2
    phi = atan2(dy, dx) - theta
    H_phi = [ dy/q,  -dx/q,  -1 - c (dx cos theta + dy sin theta)/q,  0,  0 ]
With c = 0 this is exactly (12A.2).  The extra theta term appears because turning the robot also moves the camera
sideways on its lever arm.

Angle wrap (12B.3): wrap(e) = atan2(sin e, cos e), applied to the bearing innovation and to theta after every step.
"""
import math

import numpy as np

N = 5
IX, IY, ITH, IV, IW = range(5)


def wrap(a):
    """(12B.3): the same direction, named in [-pi, pi]."""
    return math.atan2(math.sin(a), math.cos(a))


def f(x, u, dt):
    px, py, th, v, w = x
    a, al = u
    return np.array([px + v * math.cos(th) * dt, py + v * math.sin(th) * dt, th + w * dt, v + a * dt, w + al * dt])


def F_jac(x, dt):
    th, v = x[ITH], x[IV]
    c, s = math.cos(th), math.sin(th)
    F = np.eye(N)
    F[IX, ITH], F[IX, IV] = -v * s * dt, c * dt
    F[IY, ITH], F[IY, IV] = v * c * dt, s * dt
    F[ITH, IW] = dt
    return F


def G_jac(dt):
    G = np.zeros((N, 2))
    G[IV, 0] = dt
    G[IW, 1] = dt
    return G


H_ODOM = np.array([[0, 0, 0, 1, 0], [0, 0, 0, 0, 1]], dtype=float)


def camera_xy(x, cam_fwd):
    return x[IX] + cam_fwd * math.cos(x[ITH]), x[IY] + cam_fwd * math.sin(x[ITH])


def h_bearing(x, tag, cam_fwd=0.0):
    cx, cy = camera_xy(x, cam_fwd)
    return wrap(math.atan2(tag[1] - cy, tag[0] - cx) - x[ITH])


def H_bearing(x, tag, cam_fwd=0.0):
    th = x[ITH]
    cx, cy = camera_xy(x, cam_fwd)
    dx, dy = tag[0] - cx, tag[1] - cy
    q = dx * dx + dy * dy
    H = np.zeros((1, N))
    H[0, IX] = dy / q
    H[0, IY] = -dx / q
    H[0, ITH] = -1.0 - cam_fwd * (dx * math.cos(th) + dy * math.sin(th)) / q
    return H


def h_range(x, tag, cam_fwd=0.0):
    cx, cy = camera_xy(x, cam_fwd)
    return math.hypot(tag[0] - cx, tag[1] - cy)


def numerical_jacobian(fun, x, h=1e-6):
    """Central differences, as on Lecture 11A slide 'Checking it against the slope'."""
    x = np.asarray(x, float)
    y0 = np.atleast_1d(fun(x))
    J = np.zeros((y0.size, x.size))
    for j in range(x.size):
        e = np.zeros_like(x)
        e[j] = h
        J[:, j] = (np.atleast_1d(fun(x + e)) - np.atleast_1d(fun(x - e))) / (2 * h)
    return J
