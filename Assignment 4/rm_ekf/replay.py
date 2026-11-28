"""Re-run the filter offline from the inputs logged in a trial CSV (dt, commanded a, wheel reading, bearing).

Used for the optional investigation (the same data with and without covariance propagation) and to check that
the offline filter reproduces the online one exactly.
"""
import csv
import math

import numpy as np

from .ekf import EKF5, initial_P, step


def load_events(path):
    evs = []
    for r in csv.DictReader(open(path)):
        evs.append({'t': float(r['t']), 'dt': float(r['dt']), 'phase': r['phase'], 'a_u': float(r['a_u']),
                    'alpha_u': float(r['alpha_u']), 'odom_new': int(r['odom_new']), 'v_odom': float(r['v_odom']),
                    'w_odom': float(r['w_odom']), 'detected': int(r['detected']),
                    'z_bearing': float(r['z_bearing']) if r['z_bearing'] not in ('', 'nan') else math.nan,
                    'use_bearing': int(r.get('use_bearing', 1) or 1)})
    return evs


def replay(events, cfg, propagate=True, use_bearing=True):
    """Returns one dict per cycle: state, P diagonal, and the gain of every accepted bearing reading."""
    ekf = EKF5([0, 0, 0, 0, 0], initial_P(cfg), cfg, propagate=propagate)
    hist, reading = [], 0
    for ev in events:
        ev = dict(ev, use_bearing=int(use_bearing))
        out = step(ekf, ev)
        b = out.get('bearing')
        rec = {'t': ev['t'], 'phase': ev['phase'], 'x': ekf.x.copy(), 'Pdiag': np.diag(ekf.P).copy(), 'P': ekf.P.copy(),
               'reading': None}
        if b is not None and b['accepted']:
            reading += 1
            rec.update(reading=reading, K=b['K'].copy(), e=b['e'], S=b['S'], nis=b['nis'],
                       HPHt=b['S'] - ekf.R_bearing())
        hist.append(rec)
    return ekf, hist
