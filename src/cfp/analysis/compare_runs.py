"""
compare_runs.py
---------------
Compare multiple runs by their summary records.
Produces comparison tables and highlights topology differences.
"""

import json
import pandas as pd
from pathlib import Path
from ..io.load import load_metrics


def load_run_records(run_dirs):
    """
    Load metrics from a list of output directories.

    Parameters
    ----------
    run_dirs : list of Path or str

    Returns
    -------
    records : list of dict
    """
    records = []
    for d in run_dirs:
        try:
            rec = load_metrics(d)
            records.append(rec)
        except FileNotFoundError:
            print(f"Warning: no metrics found in {d}")
    return records


def compare_table(records, keys=None):
    """
    Build a pandas DataFrame comparing runs.

    Parameters
    ----------
    records : list of dict
    keys : list of str or None (use default set)

    Returns
    -------
    df : pd.DataFrame
    """
    if keys is None:
        keys = [
            "run_id", "final_label",
            "filling_fraction", "components_solid", "components_void",
            "euler_proxy", "length_scale",
            "periodicity_score", "disorder_score", "isotropy_score",
            "optical_score",
        ]
    rows = []
    for r in records:
        row = {k: r.get(k, None) for k in keys}
        rows.append(row)
    return pd.DataFrame(rows)


def print_comparison(records):
    """Print a formatted comparison table."""
    df = compare_table(records)
    print("\nRun Comparison:")
    print(df.to_string(index=False))
    return df
