import numpy as np
import matplotlib.pyplot as plt
import cmasher as cmr
from tqdm import tqdm
import os

import dotenv
import shutil
from numba import njit
from tqdm import tqdm
import seaborn as sns
import argparse
from scipy.spatial.distance import jensenshannon
#from umap import UMAP
import json
from moviepy.video.io.ImageSequenceClip import ImageSequenceClip
import pandas as pd
import ast
import h5py
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from utils import center_of_mass_PBC, eigen_calculation, pair_distances


plt.rcParams.update({
    "font.size": 14,
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "text.latex.preamble": r"\usepackage{bm}"
})

def plot_pair_correlation(ax, states, size, D, vision_range, d0=0.1):
    # Assume that equilibrium is reached after a third of the simulation
    distances = pair_distances(states[states.shape[0] // 3:], size)
    mask = distances < size/2

    sns.histplot(distances[mask], ax=ax, kde=True, stat='density')
    ax.set_xlabel(r'$r$')
    # ax.set_title(r'$g(r)$')
    ax.set_title('Pair Correlation Function')
    ax.set_ylabel('')

    legend_handles = [
        # Patch(facecolor='C0', edgecolor='C0', alpha=0.3, label='Pair-distance density'),
        Line2D([], [], color='C0', label='KDE'),
    ]

    if d0 is not None:
        ax.axvline(d0, color='r', linestyle='--', label=r'$\sigma$')
        legend_handles.append(Line2D([], [], color='r', linestyle='--', label=r'$\sigma$'))
    # ax.axvline(D, color='g', linestyle='--', label='Particle Diameter')
    if vision_range is not None and vision_range <= size/2:
        ax.axvline(vision_range, color='b', linestyle='--', label='Vision Range')
        legend_handles.append(Line2D([], [], color='b', linestyle='--', label='Vision Range'))

    ax.legend(handles=legend_handles)


def plot_jensen_shannon(ax, states, size, path):
    t, N, _ = states.shape
    d = np.empty((9, 1))
    final_pair_correlation = pair_distances(states[int(0.9*t):], size)
    bins = int(np.sqrt(final_pair_correlation.shape[0]))
    #bins = int(np.log2(final_pair_correlation.shape[0])+1)
    counts_final, _ = np.histogram(
        final_pair_correlation, 
        bins = bins, 
        density=True
        )
    for i in range(0, 9):
        t0 = int(0.1*i*t)
        t1 = int(0.1*(i+1)*t)
        pair_correlation_i = pair_distances(states[t0:t1], size)
        counts_i, _ = np.histogram(pair_correlation_i, bins = bins, density=True)
        js = jensenshannon(counts_i, counts_final)
        d[i] = js
    #fig, ax = plt.subplots()
    ax.plot(np.arange(10, 100, 10), d)
    ax.set_title('Jensen Shannon Distance')
    ax.set_xlabel('Time Window (%)')
    ax.set_ylim(0, max(d)+0.1)

    # fig.savefig(f'{path}/jensen_shannon.png')
    # plt.close(fig)


def plot_reward(ax, rewards, stds, reward_scale):
    reduced_rewards = rewards/reward_scale
    ax.plot(reduced_rewards)
    # ax.fill_between(
    #     np.arange(len(rewards)), 
    #     reduced_rewards-stds, 
    #     reduced_rewards+stds, 
    #     alpha=0.5
    # )
    ax.set_ylim(0.0, 1.1)
    ax.set_title(r'$\langle r/r_\mathrm{max} \rangle$')
    ax.set_xlabel('Test Time Step')
    # ax.set_title(f'Test Rewards with scaling {reward_scale}')


def plot_order_params(ax, polar_order):
    ax.plot(polar_order, label='Polar Order')
    ax.set_title('Polar Order')
    ax.set_xlabel('Test Time Step')
    ax.set_ylim(0., 1.1)

def plot_reward_variance(ax, rewards, time_window):
    T, N = rewards.shape
    mean_variances = np.zeros(T-time_window)
    for t in range(T-time_window):
        subset = rewards[t:t+time_window, :]
        variances = np.var(subset, axis=0)
        mean_variances[t] = variances.mean()
    
    ax.plot(mean_variances)
    ax.set_xlabel('Train Time Step')
    ax.set_title(r'$\langle\sigma^2_R\rangle$' + f'; Time Window: {time_window}')
    
def plot_obs_correlation(ax, observations):
    t, N, d = observations.shape
    correlations = np.empty(t - 1)
    for i in range(t-1):
        similarities = np.empty(N)
        for n in range(N):
            similarities[n] = np.dot(observations[i, n], observations[i+1, n]) / (
                np.linalg.norm(observations[i, n]) * np.linalg.norm(observations[i+1, n])
            )
        correlations[i] = np.mean(similarities)
    
    ax.plot(correlations, label='Cosine Similarity')
    ax.set_xlabel('Train Time Step')
    ax.set_title(
        # r'$\langle\cos[\angle(\bm{o}_t, \bm{o}_{t+1})]\rangle$'
        r'$\langle S_C \rangle$'
        )
    ax.set_ylim(-1., 1.1)



def valid_angles(thetas):
    thetas = np.asarray(thetas, dtype=float)
    mask = np.isfinite(thetas) & (thetas >= -np.pi) & (thetas <= np.pi)
    return np.ma.array(thetas, mask=~mask)

def circular_stats_angles(thetas):
    masked = valid_angles(thetas)

    cos_vals = np.ma.cos(masked)
    sin_vals = np.ma.sin(masked)

    mean_cos = cos_vals.mean(axis=1)
    mean_sin = sin_vals.mean(axis=1)

    mean_angles = np.ma.arctan2(mean_sin, mean_cos)

    R = np.ma.hypot(mean_cos, mean_sin)               # resultant length
    circ_std = np.ma.sqrt(-2 * np.ma.log(R))          # circular standard deviation

    return mean_angles, circ_std


def plot_orientations(
    ax,
    thetas
):
    mean_thetas, std_thetas = circular_stats_angles(thetas)

    ax.set_title(r'$\langle \Phi \rangle$')
    ax.set_yticks(
        [-np.pi, -np.pi/2, 0, np.pi/2, np.pi], 
        labels=[r'$-\pi$', r'$-\pi/2$', '0', r'$\pi/2$', r'$\pi$']
    )
    ax.plot(
        mean_thetas, 
        c='r',
        alpha=0.5,
    )
    ax.fill_between(
        np.arange(len(mean_thetas)), 
        mean_thetas-std_thetas, 
        mean_thetas+std_thetas, 
        alpha=0.2,
        color='r'
    )
    ax.set_ylim(-np.pi, np.pi)
    ax.set_xlabel('Test Time Step')

def round_to_half(x):
    """Round to nearest integer or .5, whichever is closer."""
    f = x - np.floor(x)
    if f < 0.25:
        return float(int(np.floor(x)))
    elif f < 0.75:
        return np.floor(x) + 0.5
    else:
        return float(int(np.ceil(x)))


def _index_to_subplot_label(index):
    """Convert 0-based index to alphabetic label: 0->a, 25->z, 26->aa."""
    label = ""
    n = int(index)
    while True:
        n, remainder = divmod(n, 26)
        label = chr(ord('a') + remainder) + label
        if n == 0:
            break
        n -= 1
    return label


def add_subplot_reference_labels(axs, x=0.02, y=0.98, fontsize=14):
    for i, ax in enumerate(axs):
        label = _index_to_subplot_label(i)
        ax.text(
            x,
            y,
            f'({label})',
            transform=ax.transAxes,
            va='top',
            ha='left',
            fontsize=fontsize,
            fontweight='bold',
            zorder=10,
            bbox=dict(
                facecolor='white',
                edgecolor='none',
                alpha=0.95,
                boxstyle='round,pad=0.2'
            )
        )


def plot_ev_ratio(
    ax,
    lambda1,
    lambda2,
    ev_factor=None
):
    with np.errstate(divide='ignore', invalid='ignore'):
        ev_ratio = np.divide(lambda1, lambda2)
    ev_mean = np.nanmean(ev_ratio, axis=1)

    ax.plot(
        ev_mean,
        # label=,#\rangle /\langle
        c='g'
    )
    ax.set_title(r'$\langle \lambda_1 / \lambda_2\rangle $')
    ax.set_xlabel('Test Time Step')

    linthresh = 100.0
    y_min = 1.
    y_max = np.nanmax(ev_mean) * 1.1

    ax.set_ylim(y_min, y_max)
    ax.set_yscale('symlog', linthresh=linthresh)

    lin_max = min(linthresh, y_max)
    lin_ticks = [round_to_half(x) for x in np.linspace(y_min, lin_max, 5)]
    if y_max > linthresh:
        n_log_decades = np.log10(y_max) - np.log10(linthresh)
        n_log_ticks = max(1, int(np.ceil(n_log_decades)))
        log_ticks = [round_to_half(x) for x in np.logspace(np.log10(linthresh), np.log10(y_max), n_log_ticks + 1)[1:]]
        ticks = lin_ticks + log_ticks
    else:
        ticks = lin_ticks
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:g}'))

    # Add log-spaced minor ticks above linthresh to visually indicate log scale
    if y_max > linthresh:
        minor_ticks = []
        decade_start = int(np.floor(np.log10(linthresh)))
        decade_end = int(np.ceil(np.log10(y_max)))
        for d in range(decade_start, decade_end):
            for sub in range(2, 10):
                val = float(sub * 10**d)
                if linthresh <= val <= y_max:
                    minor_ticks.append(val)
        ax.set_yticks(minor_ticks, minor=True)
        ax.grid(True, which='minor', axis='y', linestyle=':', linewidth=0.5, alpha=0.4)
    ax.grid(True, which='major', axis='y', linestyle='-', linewidth=0.5, alpha=0.4)

    if ev_factor is not None:
        ax.axhline(ev_factor, color='b', linestyle='--', label=r'$\Gamma$')
        ax.legend(loc='upper right')


if __name__ == '__main__':
    print('Starting Plotting')
    dotenv.load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument('-j', '--job_id', type=str, default=None)
    parser.add_argument('-e', '--exp_id', type=str, default=None)
    parser.add_argument('-r', '--reward_type', type=str, default='moment_of_inertia')
    parser.add_argument('-s', '--reward_subtype', type=str, default=None)
    parser.add_argument('--recalculate', '-rc', action='store_true',
                        help='Recompute and overwrite cached plot values')
    args = parser.parse_args()

    if args.job_id is not None: 
        tmp_dir = os.getenv('tmp_path')
        with open(f"{tmp_dir}{args.job_id}.json", "r") as file:
            tmp_config = json.load(file)
        exp_dir = os.getenv('exp_path')+f"{tmp_config['reward_type']}/{tmp_config['reward_subtype']}/{tmp_config['exp_id']}/"

        # Delete the temporary directory
        os.remove(f"{tmp_dir}{args.job_id}.json")
    else:
        exp_dir = os.getenv('exp_path')+f"{args.reward_type}/{args.reward_subtype}/{args.exp_id}/"

    hparam_path = f'{exp_dir}config'
    
    with open(hparam_path + '.json', "r") as file:
        config = json.load(file)
    
    plot_frame_skip = 1
    mode = os.getenv('mode')
    if mode == None: mode = 'test'

    max_dist = np.sqrt((config['env_size']**2)/2)
    cache_path = f'{exp_dir}plot_cache_{mode}.npz'

    if not args.recalculate and os.path.exists(cache_path):
        print(f'Loading cached plot values from {cache_path}')
        cache = np.load(cache_path)
        states      = cache['states']
        observations = cache['observations']
        polar_order  = cache['polar_order']
        theta        = cache['theta']
        lambda1      = cache['lambda1']
        lambda2      = cache['lambda2']
        mean_rewards = cache['mean_rewards']
        stds         = cache['stds']
    else:
        print('Computing plot values...')
        ### Load Data ###
        train_adata = pd.read_csv(f'{exp_dir}train_data.csv')
        adata = pd.read_csv(f'{exp_dir}{mode}_data.csv')
        mdata = pd.read_csv(f'{exp_dir}{mode}_metrics.csv')
        try:
            train_rewards = np.reshape(train_adata['prev_reward'].values, (-1, config['n_leaders']))
        except: pass

        states = np.array(adata['pos'].apply(ast.literal_eval).tolist()).reshape((-1, config['n_leaders'], 2))
        rewards = np.reshape(adata['prev_reward'].values, (-1, config['n_leaders']))
        try:
            observations = np.array(
                train_adata['prev_obs'].apply(ast.literal_eval).tolist()).reshape(
                    (-1, config['n_leaders'], config['obs_dim'])
                )
        except:
            observations = np.array(
                adata['prev_obs'].apply(ast.literal_eval).tolist()).reshape(
                    (-1, config['n_leaders'], config['obs_dim'])
                )
        polar_order = mdata['model_polar_order'].values
        theta   = np.array(mdata['theta'].apply(ast.literal_eval).tolist()).reshape(-1, config['n_leaders'])
        lambda1 = np.array(mdata['lambda1'].apply(ast.literal_eval).tolist()).reshape(-1, config['n_leaders'])
        lambda2 = np.array(mdata['lambda2'].apply(ast.literal_eval).tolist()).reshape(-1, config['n_leaders'])

        mean_rewards = rewards.mean(axis=1)
        stds         = rewards.std(axis=1)

        np.savez(
            cache_path,
            states=states,
            observations=observations,
            polar_order=polar_order,
            theta=theta,
            lambda1=lambda1,
            lambda2=lambda2,
            mean_rewards=mean_rewards,
            stds=stds,
        )
        print(f'Cached plot values to {cache_path}')

    #### PLOTTING ####
    rewards_with_ev_factor = {
        "sin_exp_prod",
        "cos_exp_prod",
        "sin2_exp_prod",
        "cos2_exp_prod",
        "sin_exp_sum",
        "cos_exp_sum",
        "sin_lorentz_sum",
        "cos_lorentz_sum",
        "sin2_lorentz_sum",
        "sin2_lorentz_prod",
        "ev_ratio_lorentz",
        "ev_ratio_exp",
        "shifted_ev_ratio_lorentz",
        "harmonic_cos_exp",
        "harmonic_sin_exp",
        "harmonic_cos_lorentz",
        "harmonic_sin_lorentz"
    }

    sine_cosine_subtypes = {"sine", "cosine"}
    ev_ratio_only_subtypes = {"asymmetry", "ev_ratio_expv2", "ev_ratio_lorentz"}

    if args.reward_subtype in sine_cosine_subtypes:
        extra_plots = ['orientations']
    elif args.reward_subtype in ev_ratio_only_subtypes:
        extra_plots = ['ev_ratio']
    elif args.reward_subtype == 'identity':
        extra_plots = []
    else:
        extra_plots = ['orientations', 'ev_ratio']

    n_plots = 3 + len(extra_plots)

    if n_plots == 3:
        fig, _axs = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
        axs = list(_axs)
    elif n_plots == 4:
        fig, _axs = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
        axs = list(_axs.flatten())
    else:  # n_plots == 5
        fig = plt.figure(figsize=(12, 8), constrained_layout=True)
        gs = fig.add_gridspec(2, 6, hspace=0.45, wspace=0.4)
        axs = [
            fig.add_subplot(gs[0, 0:2]),
            fig.add_subplot(gs[0, 2:4]),
            fig.add_subplot(gs[0, 4:6]),
            fig.add_subplot(gs[1, 0:3]),
            fig.add_subplot(gs[1, 3:6]),
        ]

    plot_pair_correlation(
        axs[0],
        states,
        config['env_size'],
        config['sigma'],
        min(config['vision_range'], max_dist),
        d0=config['sigma']
    )
    plot_reward(axs[1], mean_rewards, stds, config['reward_scale'])
    plot_order_params(axs[2], polar_order)

    for i, plot_type in enumerate(extra_plots):
        ax = axs[3 + i]
        if plot_type == 'orientations':
            plot_orientations(ax, theta)
        elif plot_type == 'ev_ratio':
            plot_ev_ratio(
                ax,
                lambda1,
                lambda2,
                config['ev_factor'] if args.reward_subtype in rewards_with_ev_factor else None
            )

    add_subplot_reference_labels(axs)

    plt.tight_layout()
    fig.savefig(
        f'{os.getenv("exp_path")}plots/stats/stats_{args.reward_subtype}_{args.exp_id.strip("/").replace("/", "_")}.pdf', 
        bbox_inches='tight'
        )
    plt.close(fig)

    print(f'done with {mode} plotting')
