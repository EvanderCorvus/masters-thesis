"""
Shared figure style constants for thesis-ready matplotlib output.

A4 text width (210 mm − 2×25 mm margins = 160 mm = 6.299 in) is used as the
reference width.  Figures saved at these dimensions can be included in LaTeX
without rescaling, so matplotlib's font.size directly corresponds to point
sizes in the compiled document.

Usage in each plotting file:
    from fig_style import apply_style, FIG_W, FIG_H, SQUARE_W, FONT_SIZE
    apply_style()

LaTeX inclusion:
    Full-width figures:  \\includegraphics[width=\\textwidth]{fig.pdf}
    Square figures:      \\includegraphics[width=0.5\\textwidth]{fig.pdf}
"""
import matplotlib.pyplot as plt
import numpy as np

PHI          = (1.0 + np.sqrt(5.0)) / 2.0   # golden ratio ≈ 1.618
TEXTWIDTH_IN = 6.299   # A4 160 mm text width in inches
FONT_SIZE    = 11      # match standard LaTeX body font; adjust to your thesis class

FIG_W    = TEXTWIDTH_IN          # width of a full-page figure
FIG_H    = FIG_W / PHI           # ≈ 3.89 in  (golden-ratio height)
SQUARE_W = FIG_W / 2.0           # ≈ 3.15 in  for square figures at 0.5\textwidth

_RC = {
    "font.size":            FONT_SIZE,
    "axes.titlesize":       FONT_SIZE,
    "axes.labelsize":       FONT_SIZE,
    "xtick.labelsize":      FONT_SIZE - 1,
    "ytick.labelsize":      FONT_SIZE - 1,
    "legend.fontsize":      FONT_SIZE - 1,
    "figure.titlesize":     FONT_SIZE,
    "text.usetex":          True,
    "font.family":          "serif",
    "font.serif":           ["Computer Modern Roman"],
    "text.latex.preamble":  r"\usepackage{bm}",
}


def apply_style() -> None:
    plt.rcParams.update(_RC)
