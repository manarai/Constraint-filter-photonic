"""
regime_map.py
-------------
Build a 2D regime map over two constraint parameters (e.g., curvature_bias vs arrest).
Runs a grid of simulations and records the final topology label at each point.
"""

import numpy as np
from pathlib import Path
from ..simulation.solver import run_simulation
from ..constraints.schedule import ConstraintSchedule
from ..constraints.stages import Stage
from ..topology.classify import classify_morphology


def build_regime_map(base_config, param1_values, param2_values,
                     param1_name="curvature_bias", param2_name="arrest",
                     outdir="outputs/regime_map", verbose=False):
    """
    Sweep over a 2D grid of (param1, param2) values.
    At each point, run a static simulation and record the final topology label.

    Returns
    -------
    labels : 2D list of str, shape (len(param1_values), len(param2_values))
    metrics_grid : 2D list of dict
    """
    outdir = Path(outdir)
    labels = []
    metrics_grid = []

    for i, p1 in enumerate(param1_values):
        row_labels = []
        row_metrics = []
        for j, p2 in enumerate(param2_values):
            cfg = _patch_config(base_config, param1_name, p1, param2_name, p2)
            run_id = f"regime_{param1_name}{p1:.2f}_{param2_name}{p2:.2f}"
            run_outdir = outdir / run_id

            schedule = ConstraintSchedule([Stage(
                "static", 0, cfg["time"]["steps"] * cfg["time"]["dt"],
                **{param1_name: p1, param2_name: p2}
            )])

            field, _ = run_simulation(cfg, schedule, run_outdir, verbose=verbose)
            label, m = classify_morphology(field.phi, dx=cfg["grid"].get("dx", 1.0))
            row_labels.append(label)
            row_metrics.append(m)
            if verbose:
                print(f"  {param1_name}={p1:.2f}, {param2_name}={p2:.2f} → {label}")

        labels.append(row_labels)
        metrics_grid.append(row_metrics)

    return labels, metrics_grid


def _patch_config(config, p1_name, p1_val, p2_name, p2_val):
    """Return a copy of config with constraint values patched."""
    import copy
    cfg = copy.deepcopy(config)
    return cfg
