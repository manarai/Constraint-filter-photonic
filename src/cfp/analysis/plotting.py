"""
plotting.py
-----------
Shared plotting utilities for figures and notebooks.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


LABEL_COLORS = {
    "bicontinuous": "#2196F3",
    "lamellar":     "#FF9800",
    "droplet":      "#4CAF50",
    "disordered":   "#9E9E9E",
}

LABEL_ORDER = ["bicontinuous", "lamellar", "droplet", "disordered"]


def plot_midslice(phi, ax=None, title="", cmap="RdBu_r"):
    """Plot the middle z-slice of phi."""
    if ax is None:
        fig, ax = plt.subplots()
    nz = phi.shape[2]
    sl = phi[:, :, nz // 2]
    vmax = max(abs(sl.min()), abs(sl.max())) + 1e-6
    im = ax.imshow(sl.T, origin="lower", cmap=cmap, vmin=-vmax, vmax=vmax)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return ax


def plot_schedule_trace(schedule, t_values, ax=None):
    """Plot curvature_bias and arrest vs time."""
    if ax is None:
        fig, ax = plt.subplots()
    trace = schedule.trace(t_values)
    cb = [c["curvature_bias"] for c in trace]
    ar = [c["arrest"] for c in trace]
    ax.plot(t_values, cb, label="curvature_bias", color="#2196F3", lw=2)
    ax.plot(t_values, ar, label="arrest", color="#F44336", lw=2, ls="--")
    ax.set_xlabel("time")
    ax.set_ylabel("constraint value")
    ax.legend(fontsize=8)
    ax.set_title("Schedule trace", fontsize=10)
    return ax


def plot_metrics_bar(metrics_dict, ax=None, title="Topology metrics"):
    """Bar chart of selected topology metrics."""
    if ax is None:
        fig, ax = plt.subplots()
    keys = ["filling_fraction", "periodicity_score", "disorder_score", "isotropy_score"]
    vals = [metrics_dict.get(k, 0) for k in keys]
    colors = ["#2196F3", "#FF9800", "#9E9E9E", "#4CAF50"]
    ax.bar(keys, vals, color=colors)
    ax.set_ylim(0, 1)
    ax.set_title(title, fontsize=10)
    ax.tick_params(axis='x', rotation=30)
    return ax


def plot_regime_map(labels, param1_values, param2_values,
                    param1_name="curvature_bias", param2_name="arrest",
                    ax=None):
    """2D color map of topology labels."""
    if ax is None:
        fig, ax = plt.subplots()
    label_to_int = {l: i for i, l in enumerate(LABEL_ORDER)}
    grid = np.array([[label_to_int.get(l, 3) for l in row] for row in labels])
    cmap = mcolors.ListedColormap([LABEL_COLORS[l] for l in LABEL_ORDER])
    bounds = np.arange(len(LABEL_ORDER) + 1) - 0.5
    norm = mcolors.BoundaryNorm(bounds, cmap.N)
    im = ax.imshow(grid, origin="lower", cmap=cmap, norm=norm,
                   extent=[param2_values[0], param2_values[-1],
                           param1_values[0], param1_values[-1]],
                   aspect="auto")
    ax.set_xlabel(param2_name)
    ax.set_ylabel(param1_name)
    ax.set_title("Regime map", fontsize=10)
    cbar = plt.colorbar(im, ax=ax, ticks=range(len(LABEL_ORDER)))
    cbar.ax.set_yticklabels(LABEL_ORDER)
    return ax


def plot_structure_factor_slice(phi, ax=None, dx=1.0):
    """Plot 2D slice of the 3D structure factor at kz=0."""
    from ..topology.structure_factor import structure_factor_3d
    Sk, _ = structure_factor_3d(phi, dx)
    Sk_slice = np.fft.fftshift(Sk[:, :, 0])
    if ax is None:
        fig, ax = plt.subplots()
    im = ax.imshow(np.log1p(Sk_slice.T), origin="lower", cmap="inferno")
    ax.set_title("S(kx,ky) at kz=0 [log scale]", fontsize=10)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return ax
