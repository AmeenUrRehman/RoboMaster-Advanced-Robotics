"""The tape-measured final pose, in the same world frame W as the filter.

Floor layout: a straight tape line on the floor along the path, under the chassis centre line at the start, and a
start line across it that touches the front armour at the start.  W: origin = chassis centre at the start, x along
the line, y to the LEFT.

After a trial, three numbers are taped (all in cm):
    xf   distance along the line from the start line to the front armour face (centre mark)
    yf   sideways offset of the front armour centre mark from the floor line, LEFT positive
    yr   sideways offset of the rear armour centre mark from the floor line, LEFT positive

The two marks are front_from_centre and rear_from_centre from the chassis centre, on its centre line, so

    theta = asin((yf - yr) / (front + rear))     (the offsets are perpendicular to the line)
    centre = front mark - front (cos theta, sin theta)
           = (front_from_centre + xf - front cos theta,   yf - front sin theta)
"""
import math


def true_pose(xf_cm, yf_cm, yr_cm, cfg):
    a, b = cfg['front_from_centre_m'], cfg['rear_from_centre_m']
    xf, yf, yr = xf_cm / 100.0, yf_cm / 100.0, yr_cm / 100.0
    th = math.asin(max(-1.0, min(1.0, (yf - yr) / (a + b))))
    return a + xf - a * math.cos(th), yf - a * math.sin(th), th
