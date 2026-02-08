"""
threat_utils.py

Helper functions for geometric calculations and data discretization.
"""

import numpy as np


def compute_cpa(target_pos, target_vel, asset_pos):
    """Computes Closest Point of Approach (CPA)."""
    t = np.array(target_pos, dtype=float)
    v = np.array(target_vel, dtype=float)
    a = np.array(asset_pos, dtype=float)

    if np.linalg.norm(v) < 1e-6:
        return {'cpa': t, 'time_to_cpa': 0, 'range_at_cpa': np.linalg.norm(t - a)}

    t_cpa = np.dot(a - t, v) / np.dot(v, v)
    if t_cpa < 0:
        cpa = t
        t_cpa = 0
    else:
        cpa = t + t_cpa * v
    range_at_cpa = np.linalg.norm(cpa - a)
    return {'cpa': cpa, 'time_to_cpa': float(t_cpa), 'range_at_cpa': float(range_at_cpa)}


def compute_tbh(cpa_data, speed):
    """Computes Time Before Hit (TBH)."""
    if cpa_data is None or speed < 1e-6:
        return 1e9
    return cpa_data['time_to_cpa'] + cpa_data['range_at_cpa'] / max(speed, 1e-6)


def discretize_distance(dist):
    """Converts continuous distance to discrete levels."""
    if dist < 5000:
        return 'VeryClose'
    elif dist < 20000:
        return 'Close'
    elif dist < 50000:
        return 'Medium'
    elif dist < 100000:
        return 'Far'
    else:
        return 'VeryFar'


def discretize_tbh(tbh):
    """Converts continuous TBH to discrete levels."""
    if tbh < 30:
        return 'VeryShort'
    elif tbh < 120:
        return 'Short'
    elif tbh < 300:
        return 'Medium'
    elif tbh < 600:
        return 'Long'
    else:
        return 'VeryLong'
