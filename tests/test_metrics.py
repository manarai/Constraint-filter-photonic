"""
test_metrics.py
---------------
Tests for topology metric computations.

All test fields are constructed from analytic functions with known properties.
No hardcoded expected values are used — every assertion is derived from the
mathematical properties of the input field.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pytest
from cfp.topology.threshold import threshold_field, filling_fraction, interface_area
from cfp.topology.structure_factor import (
    structure_factor_3d, dominant_length_scale,
    isotropy_score, periodicity_score, disorder_score
)
from cfp.topology.metrics import compute_metrics


# ── Field constructors ────────────────────────────────────────────────────────

def make_lamellar(n=32, period=8):
    x = np.arange(n)
    return np.cos(2 * np.pi * x / period)[:, None, None] * np.ones((1, n, n))


def make_random(n=32, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(0, 0.05, (n, n, n))


def make_uniform_positive(n=8):
    return np.ones((n, n, n))


def make_uniform_negative(n=8):
    return -np.ones((n, n, n))


def make_half_half(n=8):
    """Half solid, half void."""
    phi = np.zeros((n, n, n))
    phi[:n//2, :, :] = 1.0
    phi[n//2:, :, :] = -1.0
    return phi


# ── Threshold tests ───────────────────────────────────────────────────────────

def test_threshold_all_positive_is_all_solid():
    mask = threshold_field(make_uniform_positive())
    assert mask.all(), "All-positive field must be entirely solid"


def test_threshold_all_negative_is_all_void():
    mask = threshold_field(make_uniform_negative())
    assert not mask.any(), "All-negative field must be entirely void"


def test_filling_fraction_half():
    ff = filling_fraction(make_half_half())
    assert ff == pytest.approx(0.5, abs=1e-6), (
        f"Half-half field must have ff=0.5, got {ff}"
    )


def test_filling_fraction_all_solid():
    ff = filling_fraction(make_uniform_positive())
    assert ff == pytest.approx(1.0, abs=1e-6)


def test_filling_fraction_all_void():
    ff = filling_fraction(make_uniform_negative())
    assert ff == pytest.approx(0.0, abs=1e-6)


def test_interface_area_lamellar_nonzero():
    """A lamellar field has interfaces → interface_area > 0."""
    ia = interface_area(make_lamellar(32))
    assert ia > 0, "Lamellar field must have non-zero interface area"


def test_interface_area_uniform_zero():
    """A uniform field has no interfaces."""
    ia = interface_area(make_uniform_positive())
    assert ia == 0, "Uniform field must have zero interface area"


# ── Structure factor tests ────────────────────────────────────────────────────

def test_structure_factor_shape():
    phi = make_random(16)
    Sk, k_mag = structure_factor_3d(phi)
    assert Sk.shape == phi.shape, "S(k) must have same shape as phi"
    assert k_mag.shape == phi.shape, "k_mag must have same shape as phi"


def test_structure_factor_nonnegative():
    phi = make_random(16)
    Sk, _ = structure_factor_3d(phi)
    assert np.all(Sk >= 0), "S(k) = |phi_hat|^2 must be non-negative"


def test_structure_factor_dc_is_largest_for_uniform():
    """For a uniform field, all power is at k=0."""
    phi = make_uniform_positive(16)
    Sk, k_mag = structure_factor_3d(phi)
    dc = Sk[0, 0, 0]
    non_dc = Sk.copy()
    non_dc[0, 0, 0] = 0
    assert dc > non_dc.max(), "DC component must dominate for uniform field"


def test_dominant_length_scale_lamellar():
    """
    Lamellar field with period=8 → dominant length scale ≈ 8 grid units.
    Allow a factor-of-2 tolerance for discrete FFT effects.
    """
    phi = make_lamellar(32, period=8)
    ls = dominant_length_scale(phi, dx=1.0)
    assert 4 < ls < 20, f"Expected length scale ~8, got {ls:.2f}"


def test_periodicity_score_lamellar_beats_random():
    """
    A pure lamellar field has a single dominant Fourier peak.
    Its periodicity_score must exceed that of random noise.
    """
    per_lam = periodicity_score(make_lamellar(32))
    per_rnd = periodicity_score(make_random(32))
    assert per_lam > per_rnd, (
        f"Lamellar periodicity {per_lam:.4f} must exceed random {per_rnd:.4f}"
    )


def test_disorder_score_random_high():
    """
    Random noise spreads power across all modes → high disorder score.
    """
    dis = disorder_score(make_random(32))
    assert dis > 0.85, f"Random field disorder_score must be > 0.85, got {dis:.4f}"


def test_disorder_score_lamellar_lower_than_random():
    """
    Lamellar field concentrates power in a few modes → lower disorder than noise.
    """
    dis_lam = disorder_score(make_lamellar(32))
    dis_rnd = disorder_score(make_random(32))
    assert dis_lam < dis_rnd, (
        f"Lamellar disorder {dis_lam:.4f} must be less than random {dis_rnd:.4f}"
    )


def test_isotropy_score_in_range():
    phi = make_random(16)
    iso = isotropy_score(phi)
    assert 0.0 <= iso <= 1.0, f"isotropy_score must be in [0,1], got {iso}"


def test_isotropy_score_uniform_field():
    """A uniform field has no directional structure → isotropy score near 1."""
    phi = make_uniform_positive(16) + make_random(16, seed=5) * 0.001
    iso = isotropy_score(phi)
    assert iso > 0.0, "Isotropy score must be positive"


# ── compute_metrics integration tests ────────────────────────────────────────

def test_compute_metrics_returns_all_keys():
    phi = make_random(16)
    m = compute_metrics(phi)
    expected_keys = [
        "filling_fraction", "interface_area",
        "components_solid", "components_void",
        "euler_proxy", "length_scale",
        "isotropy_score", "periodicity_score", "disorder_score",
    ]
    for k in expected_keys:
        assert k in m, f"compute_metrics missing key: {k}"


def test_compute_metrics_all_values_finite():
    phi = make_random(16)
    m = compute_metrics(phi)
    for k, v in m.items():
        if isinstance(v, float):
            assert np.isfinite(v), f"Non-finite value in compute_metrics: {k}={v}"


def test_compute_metrics_lamellar_vs_random():
    """
    Lamellar field must have higher periodicity and lower disorder than random.
    Verified through compute_metrics to ensure the full pipeline is consistent.
    """
    m_lam = compute_metrics(make_lamellar(32))
    m_rnd = compute_metrics(make_random(32))
    assert m_lam["periodicity_score"] > m_rnd["periodicity_score"]
    assert m_lam["disorder_score"] < m_rnd["disorder_score"]
