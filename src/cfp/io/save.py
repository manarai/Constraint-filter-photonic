"""
save.py
-------
Save snapshots, summaries, and metrics to disk.
"""

import json
import numpy as np
from pathlib import Path
from .paths import snapshot_path, summary_path, metrics_path


def save_snapshot(phi, step, outdir):
    """Save phi array as .npy file."""
    path = snapshot_path(outdir, step)
    np.save(path, phi)
    return path


def save_summary(history, outdir):
    """Save list of per-step summary dicts as JSON."""
    path = summary_path(outdir)
    with open(path, 'w') as f:
        json.dump(history, f, indent=2)
    return path


def save_metrics(metrics_dict, outdir):
    """Save topology/optical metrics dict as JSON."""
    path = metrics_path(outdir)
    with open(path, 'w') as f:
        json.dump(metrics_dict, f, indent=2)
    return path
