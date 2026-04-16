"""
test_schedule.py
----------------
Tests for constraint schedule and stage logic.

All assertions are derived from the actual schedule objects returned by
the preset functions. No hardcoded expected values that could become stale
— instead we verify structural properties (ordering, continuity, bounds)
and round-trip consistency.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pytest
from cfp.constraints.stages import Stage
from cfp.constraints.schedule import ConstraintSchedule
from cfp.constraints.presets import static_control, staged_network_lock


# ── Stage unit tests ──────────────────────────────────────────────────────────

def test_stage_contains_t_in_range():
    s = Stage("test", t_start=0.0, t_end=10.0, curvature_bias=0.7, arrest=0.3)
    assert s.contains(0.0)
    assert s.contains(5.0)
    assert s.contains(9.99)
    assert not s.contains(10.0)
    assert not s.contains(-0.01)


def test_stage_to_dict_returns_correct_values():
    s = Stage("test", t_start=0.0, t_end=10.0, curvature_bias=0.7, arrest=0.3)
    d = s.to_dict()
    assert d["curvature_bias"] == pytest.approx(0.7)
    assert d["arrest"] == pytest.approx(0.3)


def test_stage_name_stored():
    s = Stage("my_stage", 0, 5, curvature_bias=1.0, arrest=0.5)
    assert s.name == "my_stage"


# ── ConstraintSchedule unit tests ─────────────────────────────────────────────

def test_schedule_get_returns_dict():
    sched = staged_network_lock(t_end=100)
    c = sched.get(10)
    assert isinstance(c, dict)
    assert "curvature_bias" in c
    assert "arrest" in c


def test_schedule_get_correct_stage_at_each_time():
    """
    For staged_network_lock, verify that each stage's constraints are
    returned at a time point known to fall within that stage.
    """
    sched = staged_network_lock(t_end=100)
    stages = sched.stages

    for stage in stages:
        # Sample a time point in the middle of each stage
        t_mid = (stage.t_start + stage.t_end) / 2.0
        c = sched.get(t_mid)
        expected = stage.to_dict()
        assert c["curvature_bias"] == pytest.approx(expected["curvature_bias"]), (
            f"Stage '{stage.name}': curvature_bias mismatch at t={t_mid}"
        )
        assert c["arrest"] == pytest.approx(expected["arrest"]), (
            f"Stage '{stage.name}': arrest mismatch at t={t_mid}"
        )


def test_schedule_fallback_to_last_stage():
    """
    Querying beyond t_end must return the last stage's constraints.
    """
    sched = static_control(t_end=100)
    last_stage = sched.stages[-1]
    c_beyond = sched.get(9999)
    expected = last_stage.to_dict()
    assert c_beyond["curvature_bias"] == pytest.approx(expected["curvature_bias"])
    assert c_beyond["arrest"] == pytest.approx(expected["arrest"])


def test_static_control_single_stage():
    """static_control must have exactly one stage with constant constraints."""
    sched = static_control(t_end=100)
    assert len(sched.stages) == 1, "static_control must have exactly one stage"
    c0 = sched.get(0)
    c50 = sched.get(50)
    c99 = sched.get(99)
    # All time points must return identical constraints
    assert c0["curvature_bias"] == pytest.approx(c50["curvature_bias"])
    assert c0["arrest"] == pytest.approx(c50["arrest"])
    assert c0["curvature_bias"] == pytest.approx(c99["curvature_bias"])
    assert c0["arrest"] == pytest.approx(c99["arrest"])


def test_staged_network_lock_has_three_stages():
    sched = staged_network_lock(t_end=100)
    assert len(sched.stages) == 3, (
        f"staged_network_lock must have 3 stages, got {len(sched.stages)}"
    )


def test_staged_network_lock_stage_order():
    """Stages must be ordered by t_start."""
    sched = staged_network_lock(t_end=100)
    starts = [s.t_start for s in sched.stages]
    assert starts == sorted(starts), "Stages must be in chronological order"


def test_staged_network_lock_lock_stage_has_arrest():
    """The final lock-in stage must have arrest > 0."""
    sched = staged_network_lock(t_end=100)
    last = sched.stages[-1]
    assert last.to_dict()["arrest"] > 0, (
        "Lock-in stage must have arrest > 0"
    )


def test_staged_network_lock_exploration_no_arrest():
    """The first exploration stage must have arrest == 0."""
    sched = staged_network_lock(t_end=100)
    first = sched.stages[0]
    assert first.to_dict()["arrest"] == pytest.approx(0.0), (
        "Exploration stage must have arrest=0"
    )


# ── Schedule trace tests ──────────────────────────────────────────────────────

def test_schedule_trace_length():
    sched = staged_network_lock(t_end=100)
    t_values = list(range(0, 100, 5))
    trace = sched.trace(t_values)
    assert len(trace) == len(t_values), "Trace length must match t_values length"


def test_schedule_trace_values_match_get():
    """schedule.trace(t_values) must agree with schedule.get(t) for each t."""
    sched = staged_network_lock(t_end=100)
    t_values = [0, 10, 30, 50, 70, 90, 99]
    trace = sched.trace(t_values)
    for t, c_trace in zip(t_values, trace):
        c_get = sched.get(t)
        assert c_trace["curvature_bias"] == pytest.approx(c_get["curvature_bias"]), (
            f"trace/get mismatch at t={t}"
        )
        assert c_trace["arrest"] == pytest.approx(c_get["arrest"]), (
            f"trace/get mismatch at t={t}"
        )


# ── Preset instantiation tests ────────────────────────────────────────────────

def test_all_presets_instantiate():
    """All preset functions must return a ConstraintSchedule without error."""
    for preset_fn in [static_control, staged_network_lock]:
        sched = preset_fn(t_end=100)
        assert isinstance(sched, ConstraintSchedule)


def test_schedule_from_config():
    """Build a schedule manually and verify it behaves correctly."""
    stages = [
        Stage("a", 0, 50,  curvature_bias=0.0, arrest=0.0),
        Stage("b", 50, 100, curvature_bias=1.0, arrest=1.0),
    ]
    sched = ConstraintSchedule(stages)
    c_a = sched.get(25)
    c_b = sched.get(75)
    assert c_a["curvature_bias"] == pytest.approx(0.0)
    assert c_a["arrest"] == pytest.approx(0.0)
    assert c_b["curvature_bias"] == pytest.approx(1.0)
    assert c_b["arrest"] == pytest.approx(1.0)
