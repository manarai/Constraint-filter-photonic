"""
exp02_order_matters.py
----------------------
Experiment 2: Order matters.

Scientific question:
    Do the same stages produce different final topologies when their order changes?

Three schedules with the same stage blocks in different orders:
    Schedule A: exploration → network_bias → lock
    Schedule B: lock → network_bias → exploration
    Schedule C: network_bias → exploration → lock
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import base_config, run_and_summarize
from cfp.constraints.presets import order_swap_A, order_swap_B, order_swap_C
from cfp.analysis.compare_runs import print_comparison

OUTDIR = Path("outputs/exp02")
STEPS = 3000
SEED = 42
NX = 32


def main():
    print("=" * 60)
    print("Experiment 2: Order matters")
    print("=" * 60)

    cfg = base_config(nx=NX, steps=STEPS, seed=SEED, save_every=300)
    t_end = STEPS * cfg["time"]["dt"]

    records = []
    for label, sched_fn in [("A_expl_net_lock", order_swap_A),
                             ("B_lock_net_expl", order_swap_B),
                             ("C_net_expl_lock", order_swap_C)]:
        print(f"\n[Run {label}]...")
        sched = sched_fn(t_end=t_end)
        _, _, rec = run_and_summarize(
            cfg, sched, OUTDIR / label, f"exp02_{label}", verbose=True
        )
        records.append(rec)

    print("\n--- Comparison ---")
    print_comparison(records)

    print("\nResults:")
    for r in records:
        print(f"  {r['run_id']:30s} → {r['final_label']}")


if __name__ == "__main__":
    main()
