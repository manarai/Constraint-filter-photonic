"""
signals.py
----------
Smooth interpolation signals for transitions between stages.
"""

import numpy as np


def step_signal(t, t_on, t_off, v_on, v_off):
    """Hard step: v_on during [t_on, t_off), v_off otherwise."""
    return v_on if t_on <= t < t_off else v_off


def ramp_signal(t, t_start, t_end, v_start, v_end):
    """Linear ramp from v_start to v_end over [t_start, t_end]."""
    if t <= t_start:
        return v_start
    if t >= t_end:
        return v_end
    alpha = (t - t_start) / (t_end - t_start)
    return v_start + alpha * (v_end - v_start)


def smooth_step(t, t_start, t_end, v_start, v_end):
    """Smooth (cubic Hermite) interpolation."""
    if t <= t_start:
        return v_start
    if t >= t_end:
        return v_end
    x = (t - t_start) / (t_end - t_start)
    s = 3 * x**2 - 2 * x**3
    return v_start + s * (v_end - v_start)
