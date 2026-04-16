"""
presets.py
----------
Pre-built schedule presets used in experiments.

Parameter rationale:
- curvature_bias=0.0 → no saddle-rich bias → lamellar or disordered
- curvature_bias=1.5 → strong saddle-rich bias → bicontinuous-like
- arrest=0.0 → pattern continues to evolve
- arrest=2.0 → strong arrest / deposition, freezes current topology
"""

from .schedule import ConstraintSchedule
from .stages import Stage


def static_control(t_end=5000):
    """
    Static control: all parameters fixed from t=0 at final values.
    Uses NO curvature bias and strong arrest → tends to produce lamellar.
    """
    return ConstraintSchedule([
        Stage("static", 0, t_end, curvature_bias=0.0, confinement=0.0, arrest=2.0)
    ])


def staged_network_lock(t_end=5000):
    """
    Three-stage: exploration → network_bias → lock_in.
    Starts with low bias, ramps up curvature bias, then arrests.
    Tends to produce bicontinuous.
    """
    t1 = t_end * 0.30
    t2 = t_end * 0.70
    return ConstraintSchedule([
        Stage("exploration",  0,  t1, curvature_bias=0.0, confinement=0.0, arrest=0.0),
        Stage("network_bias", t1, t2, curvature_bias=1.5, confinement=0.0, arrest=0.0),
        Stage("lock_in",      t2, t_end, curvature_bias=1.5, confinement=0.0, arrest=2.0),
    ])


def order_swap_A(t_end=5000):
    """exploration → network_bias → lock (canonical order)."""
    return staged_network_lock(t_end)


def order_swap_B(t_end=5000):
    """lock → network_bias → exploration (reversed)."""
    t1 = t_end * 0.30
    t2 = t_end * 0.70
    return ConstraintSchedule([
        Stage("lock_first",   0,  t1, curvature_bias=0.0, confinement=0.0, arrest=2.0),
        Stage("network_bias", t1, t2, curvature_bias=1.5, confinement=0.0, arrest=0.0),
        Stage("exploration",  t2, t_end, curvature_bias=0.0, confinement=0.0, arrest=0.0),
    ])


def order_swap_C(t_end=5000):
    """network_bias → exploration → lock."""
    t1 = t_end * 0.30
    t2 = t_end * 0.70
    return ConstraintSchedule([
        Stage("network_bias", 0,  t1, curvature_bias=1.5, confinement=0.0, arrest=0.0),
        Stage("exploration",  t1, t2, curvature_bias=0.0, confinement=0.0, arrest=0.0),
        Stage("lock_in",      t2, t_end, curvature_bias=0.0, confinement=0.0, arrest=2.0),
    ])


def no_lock(t_end=5000):
    """Staged but without arrest (lock term stays 0)."""
    t1 = t_end * 0.30
    t2 = t_end * 0.70
    return ConstraintSchedule([
        Stage("exploration",  0,  t1, curvature_bias=0.0, confinement=0.0, arrest=0.0),
        Stage("network_bias", t1, t2, curvature_bias=1.5, confinement=0.0, arrest=0.0),
        Stage("no_lock",      t2, t_end, curvature_bias=1.5, confinement=0.0, arrest=0.0),
    ])


def with_lock(t_end=5000):
    """Staged with arrest in final stage."""
    return staged_network_lock(t_end)
