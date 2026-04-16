"""
exp01_static_vs_staged.py
--------------------------
Experiment 1: Static control vs staged schedule.

Scientific question:
    Can a staged schedule produce a different final topology than a static
    control with the same final parameter values?

Two runs, same seed, same final parameter values:
    Control : all parameters fixed at final values from t=0
    Staged  : exploration → network_bias → lock_in
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import base_config, run_and_summarize
from cfp.constraints.presets import static_control, staged_network_lock
from cfp.analysis.compare_runs import compare_table, print_comparison

OUTDIR = Path("outputs/exp01")
STEPS = 3000
SEED = 42
NX = 32


def main():
    print("=" * 60)
    print("Experiment 1: Static control vs staged schedule")
    print("=" * 60)

    cfg = base_config(nx=NX, steps=STEPS, seed=SEED, save_every=300)

    # Run 1: Static control
    print("\n[Run 1] Static control...")
    sched_static = static_control(t_end=STEPS * cfg["time"]["dt"])
    _, _, rec_static = run_and_summarize(
        cfg, sched_static, OUTDIR / "static", "exp01_static", verbose=True
    )

    # Run 2: Staged schedule
    print("\n[Run 2] Staged schedule (exploration → network_bias → lock_in)...")
    sched_staged = staged_network_lock(t_end=STEPS * cfg["time"]["dt"])
    _, _, rec_staged = run_and_summarize(
        cfg, sched_staged, OUTDIR / "staged", "exp01_staged", verbose=True
    )

    # Compare
    print("\n--- Comparison ---")
    print_comparison([rec_static, rec_staged])

    print("\nResult:")
    print(f"  Static  → {rec_static['final_label']}")
    print(f"  Staged  → {rec_staged['final_label']}")

    if rec_static["final_label"] != rec_staged["final_label"]:
        print("\n[PASS] Different final topologies from same final parameters.")
    else:
        print("\n[NOTE] Same final topology — may need more steps or parameter tuning.")


if __name__ == "__main__":
    main()
