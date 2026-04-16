"""
fig02_order_matters.py
-----------------------
Figure 2: Stage order determines final morphology.

Layout (3 rows × 4 columns):
    Col 0: schedule trace
    Col 1: final morphology midslice (border coloured by label)
    Col 2: S(kx,ky) structure factor slice at kz=0
    Col 3: topology metrics bar chart

All data loaded from outputs/exp02/ — no hardcoded values.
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
from cfp.constraints.presets import order_swap_A, order_swap_B, order_swap_C
from cfp.io.load import load_all_snapshots, load_metrics, load_summary
from cfp.analysis.plotting import (
    plot_midslice, plot_schedule_trace,
    plot_metrics_bar, plot_structure_factor_slice
)

OUTDIR = Path("outputs")
EXP    = OUTDIR / "exp02"
FIGDIR = OUTDIR / "figures"

STEPS = 3000
DT    = 0.05   # must match experiments/utils.py base_config dt

RUNS = [
    ("A_expl_net_lock", order_swap_A, "A: explore -> network → lock"),
    ("B_lock_net_expl", order_swap_B, "B: lock -> network → explore"),
    ("C_net_expl_lock", order_swap_C, "C: network -> explore → lock"),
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
    t_end  = STEPS * DT
    t_vals = np.linspace(0, t_end, 300)

    fig = plt.figure(figsize=(16, 12))
    gs  = gridspec.GridSpec(
        3, 4,
        figure=fig,
        wspace=0.38, hspace=0.55,
        left=0.06, right=0.97, top=0.92, bottom=0.07
    )

    for row, (tag, preset_fn, title) in enumerate(RUNS):
        phi, hist, metrics = load_run(tag)
        sched = preset_fn(t_end=t_end)
        label = metrics.get("final_label", "?")
        color = LABEL_COLORS.get(label, "#333333")

        # ── Col 0: schedule trace ────────────────────────────────────────────
        ax0 = fig.add_subplot(gs[row, 0])
        plot_schedule_trace(sched, t_vals, ax=ax0)
        ax0.set_title(f"{title}\nSchedule trace", fontsize=9)

        # ── Col 1: midslice morphology ───────────────────────────────────────
        ax1 = fig.add_subplot(gs[row, 1])
        plot_midslice(phi, ax=ax1, title=f"Final morphology\n({label})")
        for spine in ax1.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2.5)

        # ── Col 2: structure factor ──────────────────────────────────────────
        ax2 = fig.add_subplot(gs[row, 2])
        plot_structure_factor_slice(phi, ax=ax2)
        ax2.set_title("S(kx,ky) at kz=0\n[log scale]", fontsize=9)

        # ── Col 3: topology metrics bar ──────────────────────────────────────
        ax3 = fig.add_subplot(gs[row, 3])
        if metrics:
            plot_metrics_bar(metrics, ax=ax3, title="Topology metrics")
        else:
            ax3.text(0.5, 0.5, "no metrics.json", ha="center", va="center",
                     transform=ax3.transAxes, fontsize=8, color="grey")

    fig.suptitle(
        "Figure 2 — Stage order determines final morphology\n"
        "Identical building blocks, different sequence -> different topology",
        fontsize=11, y=0.98
    )
    save_fig(fig, FIGDIR / "fig02_order_matters.png", dpi=DPI)


if __name__ == "__main__":
    main()
