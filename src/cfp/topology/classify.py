"""
classify.py
-----------
Classify a morphology field into one of:
    bicontinuous | lamellar | droplet | disordered

Classification rules (calibrated against analytic test fields):

    bicontinuous: components_solid <= 2 AND components_void <= 2
                  AND euler_proxy < -100  (strongly tunnel-rich)
                  AND periodicity_score > 0.03
                  AND isotropy_score > 0.5  (isotropic Fourier peaks)

    lamellar:     periodicity_score > 0.10
                  AND disorder_score < 0.5
                  AND isotropy_score < 0.7  (anisotropic: peak along one axis)
                  AND (components_solid > 2 OR components_void > 2)

    droplet:      (components_solid > 4 OR components_void > 4)
                  AND periodicity_score > 0.03
                  AND disorder_score < 0.7

    disordered:   disorder_score > 0.80  OR periodicity_score < 0.015

Notes on calibration:
    - Gyroid approx (32³): cs=2, cv=2, euler=-30262, per=0.083, iso=0.90
      → bicontinuous (cs<=2, euler<-100, per>0.03, iso>0.5)
    - Lamellar cosine (32³, period=8): cs=5, cv=4, per=0.50, iso=0.65, dis=0.07
      → lamellar (per>0.10, dis<0.5, iso<0.7, cs>2)
    - Random noise (32³, σ=0.05): dis=0.97, per=0.001
      → disordered (dis>0.80)
"""

from .metrics import compute_metrics


def classify_morphology(phi, dx=1.0, level=0.0):
    """
    Classify morphology and return label + full metrics dict.

    Parameters
    ----------
    phi : ndarray, shape (nx, ny, nz)
        Order parameter field.
    dx : float
        Grid spacing.
    level : float
        Threshold level for solid/void separation.

    Returns
    -------
    label : str
        One of 'bicontinuous', 'lamellar', 'droplet', 'disordered'.
    metrics : dict
        Full metrics dictionary from compute_metrics().
    """
    m = compute_metrics(phi, dx, level)
    label = _classify(m)
    return label, m


def _classify(m):
    """
    Apply classification rules to a metrics dict.

    Parameters
    ----------
    m : dict
        Output of compute_metrics().

    Returns
    -------
    str : morphology label
    """
    cs  = m["components_solid"]
    cv  = m["components_void"]
    ep  = m["euler_proxy"]
    per = m["periodicity_score"]
    iso = m["isotropy_score"]
    dis = m["disorder_score"]

    # ── Disordered: no significant spatial order ──────────────────────────────
    # Checked first to short-circuit on clearly disordered fields.
    if dis > 0.80 or per < 0.015:
        return "disordered"

    # ── Bicontinuous: single (or near-single) connected network, tunnel-rich ──
    # cs/cv ≤ 2 accounts for periodic-BC artefacts in the component labeller.
    # euler_proxy < -100 ensures genuine tunnel topology (not just noise).
    if cs <= 2 and cv <= 2 and ep < -100 and per > 0.03 and iso > 0.5:
        return "bicontinuous"

    # ── Lamellar: periodic slabs, anisotropic Fourier spectrum ───────────────
    # Multiple solid slabs (cs > 2), strong periodicity, low disorder,
    # and moderate isotropy (not fully isotropic like bicontinuous).
    if per > 0.10 and dis < 0.50 and iso < 0.70 and (cs > 2 or cv > 2):
        return "lamellar"

    # ── Droplet: many disconnected components, some periodicity ──────────────
    if (cs > 4 or cv > 4) and per > 0.03 and dis < 0.70:
        return "droplet"

    # ── Default fallback ──────────────────────────────────────────────────────
    return "disordered"
