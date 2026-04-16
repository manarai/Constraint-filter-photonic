"""
common.py
---------
Shared figure settings for publication-quality output.

DPI: 300 (minimum for most journals; use 600 for line art).
Font: DejaVu Sans (matplotlib default, clean for print).
Color palette: consistent across all figures.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Publication-quality DPI
DPI = 300

# Figure size presets (inches)
FIG_WIDE  = (14, 5)   # wide single-row panel
FIG_TALL  = (14, 10)  # two-row panel
FIG_SQ    = (7, 6)    # square single panel

# Consistent color map for topology labels
LABEL_COLORS = {
    "bicontinuous": "#1565C0",   # deep blue
    "lamellar":     "#E65100",   # deep orange
    "droplet":      "#2E7D32",   # deep green
    "disordered":   "#616161",   # grey
}

# Matplotlib global style
plt.rcParams.update({
    "font.size":        10,
    "axes.titlesize":   11,
    "axes.labelsize":   10,
    "xtick.labelsize":  9,
    "ytick.labelsize":  9,
    "legend.fontsize":  9,
    "figure.dpi":       DPI,
    "savefig.dpi":      DPI,
    "axes.linewidth":   0.8,
    "lines.linewidth":  1.5,
    "font.family":      "sans-serif",
})


def save_fig(fig, path, dpi=DPI):
    """Save figure at publication quality and close."""
    import warnings
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    # Suppress tight_layout incompatibility warning (GridSpec figures use
    # constrained_layout instead, set at figure creation time)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}  ({dpi} DPI)")
