import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.special import i0, i1

from utils import eigen_calculation
# ---------------------------------------------------------------------------
# Circular statistics — director-field (pi-periodic) versions
# ---------------------------------------------------------------------------

def _fold_to_half_circle(thetas: np.ndarray) -> np.ndarray:
    """Map any angles to [0, pi) — correct domain for an inertia-tensor eigenvector.

    v1 and -v1 are physically identical (director, not vector), so the natural
    sample space is the projective line RP^1 ~ [0, pi) with periodic BCs.
    """
    return thetas % np.pi


def _fold_to_sym_half_circle(thetas: np.ndarray) -> np.ndarray:
    """Map any angles to [-pi/2, pi/2) — symmetric director domain.

    Equivalent representation of RP^1; preferred when the distribution is
    centred near 0 (horizontal alignment) to avoid a wrap-around artefact.
    """
    return ((thetas + np.pi / 2.0) % np.pi) - np.pi / 2.0


def _mean_resultant_director(
    thetas: np.ndarray,
    symmetric: bool = False,
) -> tuple[float, float]:
    """Circular mean direction and nematic order parameter S_2 for director data.

    Uses the double-angle embedding  e^{2i*theta}  so that pi-periodicity
    is respected.  The returned R is the 2-D nematic order parameter:

        S_2 = |<e^{2i*theta}>|  in [0, 1]

        S_2 -> 1 : all directors aligned
        S_2 -> 0 : isotropic / no preferred axis

    Parameters
    ----------
    thetas    : (n,) director angles — in [0, pi) or [-pi/2, pi/2)
    symmetric : if True return mu in [-pi/2, pi/2); otherwise in [0, pi)

    Returns
    -------
    mu : mean director angle in the chosen domain
    S2 : nematic order parameter S_2 in [0, 1]
    """
    C  = np.mean(np.cos(2.0 * thetas))
    S  = np.mean(np.sin(2.0 * thetas))
    mu = np.arctan2(S, C) / 2.0          # naturally in [-pi/2, pi/2)
    if not symmetric and mu < 0.0:
        mu += np.pi                       # shift to [0, pi)
    S2 = np.sqrt(C ** 2 + S ** 2)
    return mu, S2


def _kappa_mle(R_bar: float) -> float:
    """Approximate MLE for von Mises concentration from mean resultant length.

    Mardia & Jupp (2000), eq. 4.41.
    """
    R_bar = np.clip(R_bar, 1e-9, 1.0 - 1e-9)
    if R_bar < 0.53:
        return 2.0 * R_bar + R_bar ** 3 + (5.0 / 6.0) * R_bar ** 5
    elif R_bar < 0.85:
        return -0.4 + 1.39 * R_bar + 0.43 / (1.0 - R_bar)
    else:
        return 1.0 / (R_bar ** 3 - 4.0 * R_bar ** 2 + 3.0 * R_bar)


def _circular_kde_director(
    thetas: np.ndarray,
    n_grid: int = 1000,
    symmetric: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Von Mises KDE for director data using the double-angle embedding.

    Directors live on RP^1.  We embed them on S^1 via
    phi_i = 2 * theta_i, run a standard circular KDE on [0, 2pi), then
    re-index the result back to the half-circle domain.  This makes the
    kernel pi-periodic without any ad-hoc truncation.

    Bandwidth kappa_h is selected via the Pewsey (2004) plug-in rule applied
    to the doubled angles.

    Parameters
    ----------
    thetas    : (n,) director angles — in [0, pi) or [-pi/2, pi/2)
    n_grid    : angular resolution of the output grid
    symmetric : if True use the symmetric domain [-pi/2, pi/2);
                if False use [0, pi)  (default)

    Returns
    -------
    grid : (n_grid,) evaluation angles in the chosen domain
    pdf  : (n_grid,) estimated density, normalised to integrate to 1
    """
    doubled = 2.0 * thetas
    n       = len(doubled)

    # --- bandwidth via Pewsey (2004) on the doubled angles ---------------
    C_d       = np.mean(np.cos(doubled))
    S_d       = np.mean(np.sin(doubled))
    R_d       = np.sqrt(C_d ** 2 + S_d ** 2)
    kappa_hat = _kappa_mle(R_d)

    I0_k  = i0(kappa_hat)
    # I_2(x) via recurrence: I_2(x) = I_0(x) - (2/x)*I_1(x)
    I2_k  = (i0(2.0 * kappa_hat) - (2.0 / kappa_hat) * i1(2.0 * kappa_hat)
             if kappa_hat > 1e-6 else 0.0)

    num     = 3.0 * n * kappa_hat ** 2 * I2_k
    den     = 4.0 * np.sqrt(np.pi) * I0_k ** 2
    kappa_h = (num / den) ** 0.4 if (num > 0.0 and den > 0.0) else 1.0

    # --- evaluate KDE on doubled grid, then re-index to half-circle ------
    domain_start = -np.pi / 2.0 if symmetric else 0.0
    grid_half    = np.linspace(domain_start, domain_start + np.pi, n_grid, endpoint=False)
    grid_doubled = 2.0 * grid_half                                # (n_grid,)

    # (n_grid, n) — fully vectorised
    cos_diff = np.cos(grid_doubled[:, np.newaxis] - doubled[np.newaxis, :])
    kernel   = np.exp(kappa_h * cos_diff) / (2.0 * np.pi * i0(kappa_h))
    pdf      = kernel.mean(axis=1)                                # (n_grid,)

    # normalise so density integrates to 1 over [0, pi)
    d_theta  = np.pi / n_grid
    pdf     /= pdf.sum() * d_theta

    return grid_half, pdf


# ---------------------------------------------------------------------------
# Main plotting function
# ---------------------------------------------------------------------------

def generate_eigenvector_kde_plot(
    data,
    size,
    path,
    fname='eigenvector_kde',
    ratio=1.,
    frame_skip=1,
    angle_cmap=None,
    n_grid=1000,
    flip_eigen_sign=True,
    show_mean_arrow=True,
    fill_alpha=0.25,
    line_alpha=0.85,
):
    """Polar circular-KDE plot of the per-frame leading eigenvector direction.

    For each selected frame the leading eigenvector v1 is extracted from
    eigen_calculation (inertia tensor, analytic 2x2 solver).  Because v1 is a
    director (v1 == -v1 physically), angles are folded to [0, pi) before the
    KDE via the double-angle embedding.

    The KDE is pi-periodic and correct for the projective line RP^1.
    The mean arrow length encodes the 2-D nematic order parameter

        S_2 = |<e^{2i*theta}>|  in [0, 1]

    which is the physically correct scalar order parameter for a director field,
    directly comparable to values reported in the active matter literature.

    Parameters
    ----------
    data             : ndarray, shape (n_frames, n_agents, 2)
    size             : float   – side length of the square environment
    path             : str     – output directory
    fname            : str     – output filename without extension (saved as PDF)
    ratio            : float   – fraction of trajectory to use (trailing portion)
    frame_skip       : int     – use every n-th frame
    angle_cmap       : str     – cyclical matplotlib colormap (default: 'hsv')
    n_grid           : int     – angular resolution of the KDE grid
    flip_eigen_sign  : bool    – passed through to eigen_calculation
    show_mean_arrow  : bool    – overlay mean director arrow scaled by S_2
    fill_alpha       : float   – alpha of the filled KDE area
    line_alpha       : float   – alpha of the KDE boundary line
    """
    if angle_cmap is None:
        angle_cmap = 'hsv'

    n_frames, n_agents, _ = data.shape
    start = int((1 - ratio) * n_frames)
    idxs  = np.arange(start, n_frames, frame_skip)
    T     = len(idxs)

    traj = data[idxs]   # (T, n_agents, 2)

    # ------------------------------------------------------------------
    # Collect eigenvector angles; fold to director domain
    # flip_eigen_sign=True  → [-pi/2, pi/2)  (symmetric)
    # flip_eigen_sign=False → [0, pi)
    # ------------------------------------------------------------------
    symmetric = flip_eigen_sign
    raw_angles = np.empty(T)
    for t in range(T):
        _, _, eigenvector = eigen_calculation(traj[t], size, flip_sign=flip_eigen_sign)
        raw_angles[t] = np.arctan2(eigenvector[1], eigenvector[0])

    if symmetric:
        eigen_angles = _fold_to_sym_half_circle(raw_angles)  # (T,) in [-pi/2, pi/2)
    else:
        eigen_angles = _fold_to_half_circle(raw_angles)      # (T,) in [0, pi)

    # ------------------------------------------------------------------
    # Director-correct circular KDE
    # ------------------------------------------------------------------
    grid, pdf = _circular_kde_director(eigen_angles, n_grid=n_grid, symmetric=symmetric)
    pdf_norm  = pdf / pdf.max()    # relative shape; peak = 1 for display

    mu, S2 = _mean_resultant_director(eigen_angles, symmetric=symmetric)

    # ------------------------------------------------------------------
    # Polar figure
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(5, 5))
    ax  = fig.add_subplot(111, projection='polar')

    cmap_obj = plt.get_cmap(angle_cmap)

    # --- filled KDE: each angular segment coloured by its angle --------
    # Angles in [0, pi) map to the upper half of the colorwheel.
    # We use the same normalisation as the companion scatter plot:
    # norm(theta) = (theta + pi) / (2*pi), so [0, pi) -> [0.5, 1.0].
    grid_closed = np.append(grid, grid[0] + np.pi)
    pdf_closed  = np.append(pdf_norm, pdf_norm[0])

    for i in range(len(grid) - 1):
        theta_mid = 0.5 * (grid[i] + grid[i + 1])
        color     = cmap_obj((theta_mid + np.pi) / (2.0 * np.pi))
        ax.fill_between(
            [grid[i], grid[i + 1]],
            0,
            [pdf_norm[i], pdf_norm[i + 1]],
            color=color,
            alpha=fill_alpha,
            linewidth=0,
        )

    # KDE boundary line: white halo + dark line for contrast
    ax.plot(grid_closed, pdf_closed, color='white', linewidth=2.5, zorder=3)
    ax.plot(grid_closed, pdf_closed, color='black', linewidth=1.2,
            alpha=line_alpha, zorder=4)

    # --- mean director arrow (length = S_2) ----------------------------
    if show_mean_arrow:
        ax.annotate(
            '',
            xy=(mu, S2),
            xytext=(mu, 0.0),
            xycoords='data',
            textcoords='data',
            arrowprops=dict(
                arrowstyle='-|>',
                color='black',
                lw=2.0,
                mutation_scale=14,
            ),
            zorder=5,
        )
        ax.text(
            mu, S2 + 0.08,
            rf'$S_2={S2:.2f}$',
            ha='center', va='bottom',
            fontsize=8,
            color='black',
            zorder=6,
        )

    # --- polar axes: restrict to director domain -----------------------
    ax.set_theta_zero_location('E')
    ax.set_theta_direction(1)
    if symmetric:
        ax.set_thetamin(-90)
        ax.set_thetamax(90)
        ax.set_xticks([-np.pi / 2, -np.pi / 4, 0, np.pi / 4, np.pi / 2])
        ax.set_xticklabels(
            [r'$-\pi/2$', r'$-\pi/4$', r'$0$', r'$\pi/4$', r'$\pi/2$'],
            fontsize=8,
        )
    else:
        ax.set_thetamin(0)
        ax.set_thetamax(180)
        ax.set_xticks([0, np.pi / 4, np.pi / 2, 3.0 * np.pi / 4, np.pi])
        ax.set_xticklabels(
            [r'$0$', r'$\pi/4$', r'$\pi/2$', r'$3\pi/4$', r'$\pi$'],
            fontsize=8,
        )

    ax.set_rlim(0, 1.2)
    ax.set_rticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(['0.25', '0.50', '0.75', '1.00'], fontsize=6, color='grey')

    ax.set_title(
        r'$v_1$ director distribution  (circular KDE, $\pi$-periodic)',
        pad=14,
    )
    ax.grid(color='grey', linewidth=0.4, alpha=0.4)

    # --- colorbar: consistent with companion scatter plot ---------------
    sm = plt.cm.ScalarMappable(
        cmap=angle_cmap,
        norm=plt.Normalize(vmin=-np.pi, vmax=np.pi),
    )
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.12, shrink=0.7, orientation='vertical')
    cbar.set_label(r'$\theta$ (rad)', fontsize=9)
    cbar.set_ticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
    cbar.set_ticklabels(
        [r'$-\pi$', r'$-\pi/2$', r'$0$', r'$\pi/2$', r'$\pi$'],
        fontsize=7,
    )

    # --- legend ---------------------------------------------------------
    legend_handles = [
        mpatches.Patch(color='black', alpha=0.7,
                       label=r'KDE $\hat{p}(\theta_{v_1})$'),
    ]
    if show_mean_arrow:
        legend_handles.append(
            mpatches.Patch(color='black',
                           label=rf'$\mu_{{v_1}}$,  $S_2={S2:.2f}$')
        )
    ax.legend(
        handles=legend_handles,
        loc='lower left',
        bbox_to_anchor=(-0.18, -0.12),
        fontsize=8,
        framealpha=0.7,
    )

    # ------------------------------------------------------------------
    os.makedirs(path, exist_ok=True)
    out = f'{path}/{fname}.pdf'
    fig.savefig(out, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f'Eigenvector KDE plot saved to {out}')