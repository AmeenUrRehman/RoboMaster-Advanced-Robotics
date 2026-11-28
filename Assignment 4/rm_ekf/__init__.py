"""Phase 4: EKF localisation of the RoboMaster EP with wheel odometry and the bearing to one tag."""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(ROOT, 'config')


def load_config():
    cfg = json.load(open(os.path.join(CONFIG_DIR, 'experiment.json')))
    cfg = {k: v for k, v in cfg.items() if not k.startswith('_')}
    for name in ('geometry.json', 'odom.json', 'camera.json'):
        p = os.path.join(CONFIG_DIR, name)
        if os.path.exists(p):
            d = json.load(open(p))
            cfg.update({k: v for k, v in d.items() if not k.startswith('_')})
            if name == 'geometry.json':
                cfg['_measured_flag'] = bool(d.get('_measured', False))
    cfg['K'] = np.array(cfg['camera_matrix_720p'], dtype=float)
    # world frame W: origin = chassis centre at the start; the start line touches the front armour
    cfg['tag_x_m'] = cfg['front_from_centre_m'] + cfg['tag_along_from_start_line_m']
    cfg['tag_y_m'] = cfg['tag_left_of_path_m']
    cfg['cam_fwd_m'] = cfg['front_from_centre_m'] + cfg['lens_from_front_m']
    return cfg
