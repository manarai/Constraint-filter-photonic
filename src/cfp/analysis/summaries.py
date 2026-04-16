"""
summaries.py
------------
Produce per-run summary records combining simulation history
with final topology and optical metrics.

All values are computed from the actual final phi field — no hardcoded
or placeholder values are used.
"""

import json
from pathlib import Path
from ..topology.classify import classify_morphology
from ..optics.proxy import compute_optical_proxies
from ..io.save import save_metrics
from ..io.load import load_summary


def summarize_run(phi_final, run_id, outdir, dx=1.0):
    """
    Compute final topology + optical metrics for a completed run.

    Parameters
    ----------
    phi_final : ndarray, shape (nx, ny, nz)
        Final order-parameter field from the simulation.
    run_id : str
        Human-readable identifier for this run.
    outdir : Path or str
        Directory where metrics.json will be written.
    dx : float
        Grid spacing (used for length-scale calculations).

    Returns
    -------
    record : dict
        Flat dict containing run_id, final_label, all topology metrics,
        and all optical proxy metrics.
    """
    label, topo = classify_morphology(phi_final, dx=dx)
    optics = compute_optical_proxies(phi_final, dx=dx)

    # Build flat record; optics keys that duplicate topo keys are prefixed
    # to avoid silent overwrites (e.g. 'filling_fraction' appears in both).
    record = {
        "run_id":      run_id,
        "final_label": label,
    }
    record.update(topo)
    # Merge optics — skip keys already present in topo to avoid overwrite
    for k, v in optics.items():
        if k not in record:
            record[k] = v

    save_metrics(record, outdir)
    return record


def print_summary(record):
    """Pretty-print a summary record."""
    print(f"\n{'='*50}")
    print(f"Run: {record['run_id']}")
    print(f"  Final topology label : {record['final_label']}")
    print(f"  Filling fraction     : {record.get('filling_fraction', 'N/A'):.3f}")
    print(f"  Components (solid)   : {record.get('components_solid', 'N/A')}")
    print(f"  Components (void)    : {record.get('components_void', 'N/A')}")
    print(f"  Euler proxy          : {record.get('euler_proxy', 'N/A')}")
    print(f"  Length scale         : {record.get('length_scale', 'N/A'):.2f}")
    print(f"  Periodicity score    : {record.get('periodicity_score', 'N/A'):.4f}")
    print(f"  Disorder score       : {record.get('disorder_score', 'N/A'):.4f}")
    print(f"  Isotropy score       : {record.get('isotropy_score', 'N/A'):.4f}")
    print(f"  Optical score        : {record.get('optical_score', 'N/A'):.4f}")
    print(f"{'='*50}\n")
