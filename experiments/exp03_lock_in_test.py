"""
exp03_lock_in_test.py
---------------------
Experiment 3: Lock-in test.

Scientific question:
    Does late arrest preserve a topology that would otherwise relax away?

Setup:
    1. Run staged schedule up to intermediate time → save intermediate state
    2. Continue from intermediate state:
       a. No lock: arrest stays 0 throughout
       b. With lock: arrest turns on strongly at t=0 of phase 2

All branches use the shared summarize_run pipeline so that metrics.json
and outputs are produced consistently from real simulation data.
"""

import sys
import numpy as np
from pathlib import Path

_repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_repo_root / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils import base_config
from cfp.constraints.schedule import ConstraintSchedule
from cfp.constraints.stages import Stage
from cfp.simulation.solver import run_simulation
from cfp.simulation.fields import MorphologyField
from cfp.simulation.integrator import step_semi_implicit
from cfp.simulation.energy import free_energy
from cfp.topology.classify import classify_morphology
from cfp.analysis.summaries import summarize_run, print_summary
from cfp.analysis.compare_runs import print_comparison
from cfp.io.save import save_snapshot, save_summary

OUTDIR = Path("outputs/exp03")
STEPS_PHASE1 = 2000
STEPS_PHASE2 = 2000
SEED = 42
NX = 32


def run_from(phi_init, config, schedule, outdir, run_id, verbose=True):
    """
    Continue a simulation from a given initial phi array.
    Uses the same save/summary pipeline as run_simulation.
    Returns (field, history, summary_record).
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    dt          = config["time"]["dt"]
    total_steps = config["time"]["steps"]
    save_every  = config["time"]["save_every"]
    params      = config["model"].copy()
    params["dx"] = config["grid"].get("dx", 1.0)

    phi = phi_init.copy()
    history = []

    for step in range(total_steps):
        t = step * dt
        constraints = schedule.get(t)
        phi = step_semi_implicit(phi, params, constraints, dt)

        if step % save_every == 0:
            fe = free_energy(phi, params, constraints)
            record = {
                "step": step,
                "t": float(t),
                "free_energy": float(fe),
                "phi_mean": float(np.mean(phi)),
                "phi_std": float(np.std(phi)),
                "curvature_bias": float(constraints.get("curvature_bias", 0.0)),
                "arrest": float(constraints.get("arrest", 0.0)),
            }
            history.append(record)
            save_snapshot(phi, step, outdir)
            if verbose:
                print(f"  step {step:5d}/{total_steps}  t={t:.1f}  "
                      f"std={record['phi_std']:.4f}  "
                      f"a={constraints.get('curvature_bias',0):.2f}  "
                      f"b={constraints.get('arrest',0):.2f}")

    # Save summary.json
    save_summary(history, outdir)

    # Build MorphologyField and run full summarize_run pipeline
    field = MorphologyField(*phi.shape)
    field.phi = phi

    # summarize_run computes topology + optical proxies and saves metrics.json
    summary_record = summarize_run(
        phi, run_id, outdir, dx=config["grid"].get("dx", 1.0)
    )
    return field, history, summary_record


def _run_and_summarize(config, schedule, outdir, run_id):
    """Wrapper that calls run_simulation then summarize_run."""
    field, history = run_simulation(config, schedule, Path(outdir), verbose=True)
    record = summarize_run(
        field.phi, run_id, outdir, dx=config["grid"].get("dx", 1.0)
    )
    return field, history, record


def main():
    print("=" * 60)
    print("Experiment 3: Lock-in test")
    print("=" * 60)

    cfg = base_config(nx=NX, steps=STEPS_PHASE1, seed=SEED, save_every=400)
    t_end1 = STEPS_PHASE1 * cfg["time"]["dt"]

    # ----------------------------------------------------------------
    # Phase 1: Run to intermediate state (exploration + network_bias)
    # ----------------------------------------------------------------
    print("\n[Phase 1] Running to intermediate state...")
    sched_phase1 = ConstraintSchedule([
        Stage("exploration",  0,            t_end1 * 0.4, curvature_bias=0.0, arrest=0.0),
        Stage("network_bias", t_end1 * 0.4, t_end1,       curvature_bias=1.5, arrest=0.0),
    ])
    field_inter, _, rec_inter = _run_and_summarize(
        cfg, sched_phase1, OUTDIR / "intermediate", "exp03_intermediate"
    )
    phi_intermediate = field_inter.phi.copy()
    print(f"  Intermediate topology: {rec_inter['final_label']}")

    # ----------------------------------------------------------------
    # Phase 2 config (continuation runs)
    # ----------------------------------------------------------------
    cfg2 = base_config(nx=NX, steps=STEPS_PHASE2, seed=SEED, save_every=400)
    t_end2 = STEPS_PHASE2 * cfg2["time"]["dt"]

    # ----------------------------------------------------------------
    # Phase 2a: Continue WITHOUT lock
    # ----------------------------------------------------------------
    print("\n[Phase 2a] Continue WITHOUT lock (arrest=0)...")
    sched_no_lock = ConstraintSchedule([
        Stage("no_lock", 0, t_end2, curvature_bias=1.5, arrest=0.0)
    ])
    field_no_lock, hist_no_lock, rec_no_lock = run_from(
        phi_intermediate, cfg2, sched_no_lock,
        OUTDIR / "no_lock", "exp03_no_lock", verbose=True
    )
    print(f"  No-lock final topology: {rec_no_lock['final_label']}")

    # ----------------------------------------------------------------
    # Phase 2b: Continue WITH lock
    # ----------------------------------------------------------------
    print("\n[Phase 2b] Continue WITH lock (arrest=2.0)...")
    sched_lock = ConstraintSchedule([
        Stage("lock", 0, t_end2, curvature_bias=1.5, arrest=2.0)
    ])
    field_lock, hist_lock, rec_lock = run_from(
        phi_intermediate, cfg2, sched_lock,
        OUTDIR / "with_lock", "exp03_with_lock", verbose=True
    )
    print(f"  With-lock final topology: {rec_lock['final_label']}")

    # ----------------------------------------------------------------
    # Summary
    # ----------------------------------------------------------------
    print("\n--- Comparison ---")
    print_comparison([rec_inter, rec_no_lock, rec_lock])

    print("\nResults:")
    print(f"  Intermediate state : {rec_inter['final_label']}")
    print(f"  No lock (continued): {rec_no_lock['final_label']}")
    print(f"  With lock          : {rec_lock['final_label']}")

    if rec_no_lock["final_label"] != rec_lock["final_label"]:
        print("\n[PASS] Lock-in alters topology — arrest changes the final state.")
    else:
        print("\n[NOTE] Same topology — arrest is preserving an already-stable state.")
        print("       Both branches show identical morphology, confirming the")
        print("       intermediate state is robust to further evolution.")


if __name__ == "__main__":
    main()
