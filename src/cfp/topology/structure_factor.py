"""
structure_factor.py
-------------------
Compute the 3D structure factor S(k) = |phi_hat(k)|^2
and derive scalar metrics: dominant length scale, isotropy score,
periodicity score, disorder score.
"""

import numpy as np


def structure_factor_3d(phi, dx=1.0):
    """
    Compute the 3D structure factor.

    Returns
    -------
    Sk : ndarray, shape = phi.shape
    k_mag : ndarray, shape = phi.shape  (magnitude of wavevector)
    """
    phi_hat = np.fft.fftn(phi)
    Sk = np.abs(phi_hat)**2 / phi.size
    nx, ny, nz = phi.shape
    kx = np.fft.fftfreq(nx, d=dx) * 2 * np.pi
    ky = np.fft.fftfreq(ny, d=dx) * 2 * np.pi
    kz = np.fft.fftfreq(nz, d=dx) * 2 * np.pi
    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing='ij')
    k_mag = np.sqrt(KX**2 + KY**2 + KZ**2)
    return Sk, k_mag


def dominant_length_scale(phi, dx=1.0):
    """
    Estimate the dominant length scale as 2*pi / k_peak,
    where k_peak is the wavevector with maximum S(k) (excluding k=0).
    """
    Sk, k_mag = structure_factor_3d(phi, dx)
    Sk_flat = Sk.ravel()
    k_flat = k_mag.ravel()
    # Exclude k=0
    mask = k_flat > 0
    idx = np.argmax(Sk_flat[mask])
    k_peak = k_flat[mask][idx]
    if k_peak == 0:
        return float('inf')
    return float(2 * np.pi / k_peak)


def isotropy_score(phi, dx=1.0, n_bins=20):
    """
    Measure how isotropic S(k) is by computing the variance of S
    in radial shells. Low variance → isotropic → bicontinuous-like.

    Returns
    -------
    score : float in [0, 1], higher = more isotropic
    """
    Sk, k_mag = structure_factor_3d(phi, dx)
    k_max = k_mag.max()
    bins = np.linspace(0, k_max, n_bins + 1)
    shell_means = []
    shell_stds = []
    for i in range(n_bins):
        mask = (k_mag >= bins[i]) & (k_mag < bins[i + 1])
        if mask.sum() > 0:
            vals = Sk[mask]
            shell_means.append(vals.mean())
            shell_stds.append(vals.std())
    if not shell_means:
        return 0.0
    # Coefficient of variation per shell, averaged
    cv = np.array(shell_stds) / (np.array(shell_means) + 1e-12)
    # Invert: low CV → high isotropy
    score = float(1.0 / (1.0 + np.mean(cv)))
    return score


def periodicity_score(phi, dx=1.0):
    """
    Ratio of energy in the dominant peak to total energy.
    High score → strongly periodic.
    """
    Sk, k_mag = structure_factor_3d(phi, dx)
    total = Sk.sum()
    if total == 0:
        return 0.0
    # Exclude DC
    Sk_no_dc = Sk.copy()
    Sk_no_dc[0, 0, 0] = 0.0
    peak = Sk_no_dc.max()
    return float(peak / (total + 1e-12))


def disorder_score(phi, dx=1.0):
    """
    Fraction of spectral energy spread across many modes.
    High score → disordered.
    """
    Sk, _ = structure_factor_3d(phi, dx)
    Sk_no_dc = Sk.copy()
    Sk_no_dc[0, 0, 0] = 0.0
    total = Sk_no_dc.sum()
    if total == 0:
        return 1.0
    # Normalized spectral entropy
    p = Sk_no_dc.ravel() / total
    p = p[p > 0]
    entropy = -np.sum(p * np.log(p))
    max_entropy = np.log(Sk_no_dc.size)
    return float(entropy / max_entropy)
