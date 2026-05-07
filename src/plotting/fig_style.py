"""
Shared figure style constants for thesis-ready matplotlib output.

A4 text width (210 mm − 2×25 mm margins = 160 mm = 6.299 in) is used as the
reference document width. RENDER_SCALE decouples the saved file size from the
document size:

  - RENDER_SCALE = 1  →  figure saved at exactly A4 text width; include in LaTeX
                          with \\includegraphics[width=\\textwidth]{fig.pdf}
  - RENDER_SCALE = 2  →  figure saved at 2× text width; include with the same
                          \\includegraphics[width=\\textwidth]{fig.pdf} and LaTeX
                          scales it to 0.5×, so all fonts appear at FONT_SIZE pt
                          in the compiled document — but the raw PDF is twice as
                          large and comfortable to read on screen.

Changing RENDER_SCALE is the only knob needed; FIG_W, FIG_H, and the rcParams
font sizes all derive from it automatically.
"""
import matplotlib.pyplot as plt
import numpy as np

PHI           = (1.0 + np.sqrt(5.0)) / 2.0   # golden ratio ≈ 1.618
TEXTWIDTH_IN  = 6.299    # A4 160 mm text width in inches (never change this)
FONT_SIZE     = 11       # desired font size in the *compiled document* (pt)

FIG_W    = TEXTWIDTH_IN          # saved figure width
FIG_H    = FIG_W / PHI                          # golden-ratio height

_FS = FONT_SIZE                  # font size in the render file

_RC = {
    "font.size":            _FS,
    # "axes.titlesize":       _FS,
    # "axes.labelsize":       _FS,
    # # "xtick.labelsize":      _FS - RENDER_SCALE,
    # # "ytick.labelsize":      _FS - RENDER_SCALE,
    # # "legend.fontsize":      _FS - RENDER_SCALE,
    # "figure.titlesize":     _FS,
    "text.usetex":          True,
    "font.family":          "serif",
    "font.serif":           ["Computer Modern Roman"],
    "text.latex.preamble":  r"\usepackage{bm}",
}


def apply_style() -> None:
    plt.rcParams.update(_RC)


# Unified high-contrast palette for plot_statistics
# All directly-plotted data series share DATA; reference axlines use their own key.
PALETTE = {
    "DATA":       "#1F78B4",   # strong blue — all data (histograms, time series)
    "DATA_FILL":  "#A6CEE3",   # light blue — confidence/fill regions
    "REF_SIGMA":  "#E31A1C",   # vivid red  — σ (particle-diameter axvline)
    "REF_VISION": "#33A02C",   # strong green — r_v (vision-range axvline)
    "REF_TARGET": "#FF7F00",   # orange — Γ / ev_factor axhline
}
