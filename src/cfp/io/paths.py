"""
paths.py
--------
Path helpers for output directories and file naming.
"""

from pathlib import Path


def snapshot_path(outdir, step):
    return Path(outdir) / f"phi_step{step:06d}.npy"


def summary_path(outdir):
    return Path(outdir) / "summary.json"


def metrics_path(outdir):
    return Path(outdir) / "metrics.json"


def figure_path(outdir, name):
    return Path(outdir) / f"{name}.png"
