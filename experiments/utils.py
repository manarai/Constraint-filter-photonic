"""
utils.py
--------
Shared utilities for experiment scripts.

Swift-Hohenberg model parameters:
- eps=0.3 : above bifurcation → spontaneous pattern formation
- interface_kappa=1.0 : SH stiffness
- wavelength_q0=0.8 : preferred wavenumber (sets pattern scale)
- curvature_bias=0.0 : no bias → lamellar/stripe
- curvature_bias=1.5 : strong bias → bicontinuous-like
- arrest=0.0 : no arrest
- arrest=2.0 : strong arrest (freezes pattern)
"""

import sys
import os
from pathlib import Path

_repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_repo_root / "src"))

import numpy as np
from cfp.simulation.solver import run_simulation
from cfp.constraints.schedule import ConstraintSchedule
from cfp.analysis.summaries import summarize_run, print_summary
from cfp.analysis.compare_runs import compare_table


def base_config(nx=32, steps=4000, seed=1, save_every=400):
    """
    Return a base config dict for Swift-Hohenberg-based experiments.
    """
    return {
        "grid": {"nx": nx, "ny": nx, "nz": nx, "dx": 1.0},
        "time": {"dt": 0.05, "steps": steps, "save_every": save_every},
        "model": {
            "eps": 0.3,
            "interface_kappa": 1.0,
            "wavelength_q0": 0.8,
            "dx": 1.0,
        },
        "initialization": {"mode": "random", "noise_amplitude": 0.1, "seed": seed},
        "output": {"outdir": "outputs/tmp"},
    }


def run_and_summarize(config, schedule, outdir, run_id, verbose=False):
    """Run simulation and return (field, history, summary record)."""
    field, history = run_simulation(config, schedule, Path(outdir), verbose=verbose)
    record = summarize_run(field.phi, run_id, outdir, dx=config["grid"].get("dx", 1.0))
    return field, history, record
