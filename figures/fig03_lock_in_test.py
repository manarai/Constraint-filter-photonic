"""
fig03_lock_in_test.py
----------------------
Figure 3: Lock-in test — does arrest preserve topology?

Layout (3 rows × 3 columns):
    Row 0: Intermediate state (end of phase 1)
    Row 1: No-lock continuation
    Row 2: With-lock continuation

    Col 0: free energy trajectory (from summary.json)
    Col 1: final morphology midslice (border coloured by label)
    Col 2: topology metrics bar chart

All data loaded from outputs/exp03/ — no hardcoded values.
Saved at 300 DPI for publication.
"""

import sys
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from common import save_fig, LABEL_COLORS, DPI
from cfp.io.load import load_all_snapshots, load_metrics, load_summary
from cfp.analysis.plotting import plot_midslice, plot_metrics_bar

OUTDIR = Path("outputs")
EXP    = OUTDIR / "exp03"
FIGDIR = OUTDIR / "figures"

RUNS = [
    ("intermediate", "Phase 1: Intermediate state"),
    ("no_lock",      "Phase 2a: No lock (arrest=0)"),
    ("with_lock",    "Phase 2b: With lock (arrest=2)"),
]


def load_run(tag):
    d = EXP / tag
    snaps = load_all_snapshots(d)
    phi   = snaps[-1][1]
    hist  = load_summary(d)
    try:
        metrics = load_metrics(d)
    except FileNotFoundError:
        metrics = {}
    return phi, hist, metrics


def main():
    FIGDIR.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(14, 12))
    gs  = gridspec.GridSpec(
        3, 3,
        figure=fig,
        wspace=0.40, hspace=0.55,
        left=0.08, right=0.97, top=0.91, bottom=0.07
    )

    for row, (tag, title) in enumerate(RUNS):
        try:
            phi, hist, metrics = load_run(tag)
        except Exception as e:
            print(f"  Warning: could not load {tag}: {e}")
            continue

        label = metrics.get("final_label", "?")
        color = LABEL_COLORS.get(label, "#333333")

        # ── Col 0: free energy trajectory ────────────────────────────────────
        ax0 = fig.add_subplot(gs[row, 0])
        if hist:
            steps = [r["step"] for r in hist]
            fe    = [r["free_energy"] for r in hist]
            ax0.plot(steps, fe, color="#1565C0", lw=1.5)
            ax0.set_xlabel("Step", fontsize=9)
            ax0.set_ylabel("Free energy F", fontsize=9)
        ax0.set_title(f"{title}\nFree energy trajectory", fontsize=9)
        ax0.axhline(0, color="grey", lw=0.6, ls="--")

        # ── Col 1: midslice morphology ───────────────────────────────────────
        ax1 = fig.add_subplot(gs[row, 1])
        plot_midslice(phi, ax=ax1, title=f"Final morphology\n({label})")
        for spine in ax1.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2.5)

        # ── Col 2: topology metrics bar ──────────────────────────────────────
        ax2 = fig.add_subplot(gs[row, 2])
        if metrics:
            plot_metrics_bar(metrics, ax=ax2, title="Topology metrics")
        else:
            ax2.text(0.5, 0.5, "no metrics.json", ha="center", va="center",
                     transform=ax2.transAxes, fontsize=8, color="grey")

    fig.suptitle(
        "Figure 3 — Lock-in test: does arrest preserve topology?\n"
        "Intermediate state branched into no-lock vs with-lock continuations",
        fontsize=11, y=0.98
    )
    save_fig(fig, FIGDIR / "fig03_lock_in_test.png", dpi=DPI)


if __name__ == "__main__":
    main()
