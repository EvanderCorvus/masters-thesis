import os

import numpy as np
import matplotlib.pyplot as plt
import dotenv
import shutil
import argparse
import json
import gc
from moviepy.video.io.ImageSequenceClip import ImageSequenceClip
import pandas as pd
import ast
import h5py
from tqdm import tqdm
from numba import njit, prange

from plotting import center_of_mass_PBC, eigen_calculation

plt.rcParams.update({
    "font.size": 12,
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "text.latex.preamble": r"\usepackage{bm}"
})

def generate_scatter_plots(
        data, 
        orientations,
        size, 
        diameter, 
        path, 
        frame_skip, 
        colors,
        color_squeme,
        ratio=1.,
        vision_range=None,
    ):
    paths_path = path+'/paths'
    os.makedirs(paths_path, exist_ok=True)
    
    n_frames, n_agents, feature_dim = data.shape
    start = int((1-ratio)*n_frames)
    idxs = np.arange(start, n_frames, frame_skip)
    # Prepare the figure and axis for Matplotlib
    fig_size = (5, 5)
    
    fig, ax = plt.subplots(figsize=fig_size)
    ax.set_xlim(0, size)
    ax.set_ylim(0, size)

    fig.canvas.draw()
    p1 = ax.transData.transform((0, 0))
    p2 = ax.transData.transform((diameter, 0))
    diameter_px = p2[0] - p1[0]
    diameter_pt = (diameter_px * 72) / fig.dpi
    s = diameter_pt**2

    # Iterate over each frame
    for counter, i in enumerate(tqdm(idxs)):
        if counter % 50 == 0 and counter > 0:
            plt.close(fig)
            gc.collect()
            fig, ax = plt.subplots(figsize=fig_size)
            
        ax.cla()
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_xlim(0, size)
        ax.set_ylim(0, size)
        # Draw rotation reward heatmap as background if applicable
        #   ALWAYS DISABLED FOR NOW
        if False and color_squeme == 'rotation' and vision_range is not None:
            _, _, heatmap_vals = reward_heatmap_rotation(
                data[i], orientations[i],
                env_size=size,
                vision_range=vision_range,
            )
            ax.imshow(
                heatmap_vals,
                origin='lower',
                extent=[0, size, 0, size],
                cmap='Greys',
                vmin=-1, vmax=1,
                aspect='equal',
                interpolation='bilinear',
                alpha=0.6,
                zorder=0,
            )
        # Calculate CoM s.t. PBCs
        CoM = center_of_mass_PBC(data[i], size)
        _, _, eigenvector = eigen_calculation(data[i], size)
        eigenvector_norm = np.linalg.norm(eigenvector)
        eigenvector_scaled = eigenvector / eigenvector_norm * 0.2 * size if eigenvector_norm > 1e-12 else eigenvector
        avg_orientation_vector = np.mean(
            np.exp(1j*orientations[i])
        )
        colors = np.linspace(0, 1, data.shape[1])
        ax.scatter(data[i, :, 0], data[i, :, 1], c=colors, s=s)
        ax.scatter(CoM[0], CoM[1], c='red', s=100, marker='1', label='CoM')
        ax.arrow(
            CoM[0], CoM[1], 
            eigenvector_scaled[0], eigenvector_scaled[1],
            head_width=size*0.02, head_length=size*0.03, 
            fc='black', ec='black', linewidth=2, label=r'$\bm{v}_1$'
        )
        ax.arrow(
            CoM[0], CoM[1],
            avg_orientation_vector.real,
            avg_orientation_vector.imag,
            head_width=size*0.02, head_length=size*0.03,
            fc='blue', ec='blue', linewidth=2, label=r'$\langle\bm{e}\rangle$'
        )
        ax.legend(loc='upper right')
        fig.savefig(f'{paths_path}/path_step_{i:4}.png')
    plt.close(fig)


def generate_snapshot_grid(
        data, 
        orientations,
        size, 
        diameter, 
        path, 
        start_frame,
        end_frame,
        dt,
        relative_action_time_scale,
        rotational_diffusion,
        fname=None,
        color_scheme=None,
        vision_range=None,
        title='Test Run Snapshots',
    ):
    
    idxs = np.linspace(start_frame, end_frame, 6, dtype=int)
    
    fig, axes = plt.subplots(2, 3, figsize=(9, 6), sharex=True, sharey=True, constrained_layout=True)
    axes = axes.flatten()
    act_frequency = np.ceil(relative_action_time_scale/(rotational_diffusion*dt)).astype(int)

    fig.suptitle(title, fontsize=14)

    bbox = axes[0].get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    ax_width_in = bbox.width
    s = (diameter*ax_width_in/size*72)**2
    heatmap_im = None

    for ax, i in zip(axes, idxs):
        ax.set_xlim(0, size)
        ax.set_ylim(0, size)

        if False and color_scheme == 'rotation' and vision_range is not None:
            _, _, heatmap_vals = reward_heatmap_rotation(
                data[i], orientations[i],
                env_size=size,
                vision_range=vision_range,
            )
            heatmap_im = ax.imshow(
                heatmap_vals,
                origin='lower',
                extent=[0, size, 0, size],
                cmap='Greys',
                vmin=-1, vmax=1,
                aspect='equal',
                interpolation='bilinear',
                alpha=0.6,
                zorder=0,
            )

        CoM = center_of_mass_PBC(data[i], size)
        _, _, eigenvector = eigen_calculation(data[i], size)
        eigenvector_norm = np.linalg.norm(eigenvector)
        eigenvector_scaled = eigenvector / eigenvector_norm * 0.2 * size if eigenvector_norm > 1e-12 else eigenvector
        avg_orientation_vector = np.mean(
            np.exp(1j*orientations[i])
        )
        colors = np.linspace(0, 1, data.shape[1])
        
        ax.scatter(data[i, :, 0], data[i, :, 1], c=colors, s=s)
        ax.arrow(
            CoM[0], CoM[1], 
            eigenvector_scaled[0], eigenvector_scaled[1],
            head_width=size*0.02, head_length=size*0.03, 
            fc='black', ec='black', linewidth=2, label=r'$\bm{v}_1$'
        )
        ax.arrow(
            CoM[0], CoM[1],
            avg_orientation_vector.real,
            avg_orientation_vector.imag,
            head_width=size*0.02, head_length=size*0.03,
            fc='blue', ec='blue', linewidth=2, label=r'$\langle\bm{e}\rangle$'
        )
        ax.scatter(CoM[0], CoM[1], c='red', s=100, marker='1', label='CoM')
        ax.set_title(rf'$t = {i*dt*act_frequency:.1f}$')
        
    handles, labels = axes[0].get_legend_handles_labels()
    # fig.legend(handles, labels, loc='upper left', bbox_to_anchor=(0, 1), ncol=3)
    fig.legend(handles, labels, loc='upper left', bbox_to_anchor=(0.0, 1.0), 
           ncol=3, bbox_transform=fig.transFigure)

    if heatmap_im is not None:
        sm = plt.cm.ScalarMappable(cmap='RdGy', norm=plt.Normalize(vmin=-1, vmax=1))
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=axes.tolist(), shrink=0.6, pad=0.02)
        cbar.set_label(r'$\langle$', fontsize=14)

    fig.savefig(f'{path}/{fname}.pdf', bbox_inches='tight')
    plt.close(fig)


def generate_trajectory_plot(
        data,
        size,
        diameter,
        path,
        fname='trajectories',
        ratio=1.,
        frame_skip=1,
        color='steelblue',
        alpha_min=0.04,
        alpha_max=0.75,
):
    """Overlay all frames in the CoM frame into a single scatter plot.

    For every time step the positions of all agents are expressed as
    minimum-image displacements from *that frame's* PBC center of mass.
    All of these displaced points are then overlaid in one plot.
    The alpha channel ramps from *alpha_min* (oldest frame) to *alpha_max*
    (newest frame) so temporal density is still legible.
    Marker size is derived from *diameter* in data coordinates, matching
    the approach used in generate_scatter_plots.

    Parameters
    ----------
    data        : ndarray, shape (n_frames, n_agents, 2)
    size        : float  – side length of the square environment
    diameter    : float  – agent diameter in data coordinates (used for marker size)
    path        : str    – output directory
    fname       : str    – output filename without extension (saved as PDF)
    ratio       : float  – fraction of trajectory to show (trailing portion)
    frame_skip  : int    – use every n-th frame to reduce point density
    color       : str    – matplotlib colour for all agents
    alpha_min   : float  – alpha for the oldest visible frame (0–1)
    alpha_max   : float  – alpha for the newest visible frame (0–1)
    """
    n_frames, n_agents, _ = data.shape
    start = int((1 - ratio) * n_frames)
    idxs = np.arange(start, n_frames, frame_skip)
    T = len(idxs)

    traj = data[idxs]  # (T, n_agents, 2)

    # Per-frame CoM (PBC-aware), shape (T, 2).
    coms = np.array([center_of_mass_PBC(traj[t], size) for t in range(T)])

    # Minimum-image displacement of every agent from its *own frame's* CoM.
    # Result shape: (T, n_agents, 2), values in (-size/2, +size/2].
    disp = ((traj - coms[:, np.newaxis, :]) + size / 2) % size - size / 2

    # Alpha per frame, broadcast to all agents: shape (T*n_agents,).
    alphas_per_frame = np.linspace(alpha_min, alpha_max, T)          # (T,)
    alphas_flat = np.repeat(alphas_per_frame, n_agents)               # (T*n_agents,)

    r, g, b, _ = plt.matplotlib.colors.to_rgba(color)
    rgba = np.column_stack([
        np.full(T * n_agents, r),
        np.full(T * n_agents, g),
        np.full(T * n_agents, b),
        alphas_flat,
    ])

    xs = disp[:, :, 0].ravel()  # (T*n_agents,)
    ys = disp[:, :, 1].ravel()

    half = size / 2
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    ax.set_xlabel(r'$\Delta x$')
    ax.set_ylabel(r'$\Delta y$')
    ax.set_aspect('equal')
    ax.set_title('Agent positions in CoM frame')
    ax.axhline(0, color='red', linewidth=0.6, alpha=0.5, zorder=0)
    ax.axvline(0, color='red', linewidth=0.6, alpha=0.5, zorder=0)

    # Compute marker size from diameter in data coordinates (same as generate_scatter_plots).
    fig.canvas.draw()
    p1 = ax.transData.transform((0, 0))
    p2 = ax.transData.transform((diameter, 0))
    diameter_px = p2[0] - p1[0]
    diameter_pt = (diameter_px * 72) / fig.dpi
    s = diameter_pt ** 2

    ax.scatter(xs, ys, c=rgba, s=s, linewidths=0, rasterized=True)

    os.makedirs(path, exist_ok=True)
    fig.savefig(f'{path}/{fname}.pdf', bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f'Trajectory plot saved to {path}/{fname}.pdf')


def make_animation(folder_path, fps, fname):
    img_path = folder_path + 'paths'
    image_files = sorted([os.path.join(img_path, img) for img in os.listdir(img_path) if img.endswith(".png")])
    clip = ImageSequenceClip(image_files, fps)  # adjust fps (frames per second) as needed
    clip.write_videofile(f"{folder_path}{fname}.mp4")  # save the animation to a file
    clip.close()
    shutil.rmtree(img_path)


def reward_heatmap_rotation(
    agents_pos: np.ndarray,       # (N, 2)
    agents_orient: np.ndarray,    # (N,)
    env_size: float,
    vision_range: float,
    grid_resolution: int = 100,
):
    xs = np.linspace(0, env_size, grid_resolution)
    ys = np.linspace(0, env_size, grid_resolution)
    heatmap_vals = _compute_heatmap_njit(
        xs, ys, agents_pos, agents_orient, vision_range, grid_resolution
    )
    return xs, ys, heatmap_vals


@njit(parallel=True, cache=True)
def _compute_heatmap_njit(xs, ys, agents_pos, agents_orient, vision_range, grid_resolution):
    n_agents = agents_pos.shape[0]
    heatmap_vals = np.full((grid_resolution, grid_resolution), np.nan)

    for j in prange(grid_resolution):
        for i in range(grid_resolution):
            gx = xs[i]
            gy = ys[j]

            n_neighbors = 0
            rel_x = 0.0
            rel_y = 0.0
            sin_sum = 0.0
            cos_sum = 0.0

            for k in range(n_agents):
                dx = agents_pos[k, 0] - gx
                dy = agents_pos[k, 1] - gy
                if dx * dx + dy * dy <= vision_range * vision_range:
                    n_neighbors += 1
                    rel_x += dx
                    rel_y += dy
                    sin_sum += np.sin(agents_orient[k])
                    cos_sum += np.cos(agents_orient[k])

            if n_neighbors < 1:
                continue

            com_x = rel_x / n_neighbors
            com_y = rel_y / n_neighbors
            com_norm = np.sqrt(com_x * com_x + com_y * com_y)

            if com_norm < 1e-12:
                heatmap_vals[j, i] = 0.0
                continue

            com_x /= com_norm
            com_y /= com_norm

            mean_orient = np.arctan2(sin_sum / n_neighbors, cos_sum / n_neighbors)
            x_a = np.cos(mean_orient)
            y_a = np.sin(mean_orient)

            heatmap_vals[j, i] = x_a * com_y - y_a * com_x

    return heatmap_vals



if __name__ == '__main__':
    print('Starting Plotting')
    dotenv.load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument('-e', '--exp_id', type=str, default=None)
    parser.add_argument('-r', '--reward_type', type=str, default="moment_of_inertia")
    parser.add_argument('-s', '--reward_subtype', type=str, default=None)
    parser.add_argument('-m', '--mode', type=str, default='video')
    args = parser.parse_args()


    if args.exp_id is None: raise ValueError("Experiment ID must be provided using -e or --exp_id argument.")
    if args.reward_subtype is None: raise ValueError("Reward Subtype must be provided using -s or --reward_subtype argument.")
    exp_dir = os.getenv('exp_path')+f"{args.reward_type}/{args.reward_subtype}/{args.exp_id}/"

    hparam_path = f'{exp_dir}config'
    
    with open(hparam_path + '.json', "r") as file:
        config = json.load(file)
    
    plot_frame_skip = 1
    mode = os.getenv('mode')
    if mode == None: mode = 'test'
    
    ### Load Data ###
    
    train_adata = pd.read_csv(f'{exp_dir}train_data.csv')
    adata = pd.read_csv(f'{exp_dir}{mode}_data.csv')
    mdata = pd.read_csv(f'{exp_dir}{mode}_metrics.csv')
    try:
        train_rewards = np.reshape(train_adata['prev_reward'].values, (-1, config['n_leaders']))
    except: pass
    
    time = adata['time'].values
    states = np.array(adata['pos'].apply(ast.literal_eval).tolist()).reshape((-1, config['n_leaders'], 2))

    orientations = np.reshape(adata['orientation'].values, (-1, config['n_leaders']))
    rewards = np.reshape(adata['prev_reward'].values, (-1, config['n_leaders']))
    try:
        observations = np.array(train_adata['prev_obs'].apply(ast.literal_eval).tolist()).reshape((-1, config['n_leaders'], config['obs_dim']))
    except:
        observations = np.array(adata['prev_obs'].apply(ast.literal_eval).tolist()).reshape((-1, config['n_leaders'], config['obs_dim']))
    polar_order = mdata['model_polar_order'].values
    
    theta = np.array(mdata['theta'].apply(ast.literal_eval).tolist()).reshape(-1, config['n_leaders'])
    lambda1 = np.array(mdata['lambda1'].apply(ast.literal_eval).tolist()).reshape(-1, config['n_leaders'])
    lambda2 = np.array(mdata['lambda2'].apply(ast.literal_eval).tolist()).reshape(-1, config['n_leaders'])
    
    ### Reformat Data
    mean_rewards = rewards.mean(axis=1)
    stds = rewards.std(axis=1)
    rewards = rewards[1:]
    # observations = observations[1:]
    max_dist = np.sqrt((config['env_size']**2)/2 )

    if args.mode == 'video':
        generate_scatter_plots(
            states, 
            orientations,
            config['env_size'],
            config['sigma'],
            exp_dir, 
            plot_frame_skip, 
            orientations,
            config['reward_type'],
            vision_range=config.get('vision_range'),
        )
        make_animation(exp_dir, fps=24, fname=f"{args.reward_subtype}_paths")
    elif args.mode == 'snapshot':
        n_frames = len(states)
        if not 'relative_action_time_scale' in config:
            config['relative_action_time_scale'] = 0.1
        generate_snapshot_grid(
            states,
            orientations,
            config['env_size'],
            config['sigma'],
            exp_dir,
            int(0.65 * n_frames),
            int(0.75 * n_frames),
            config['dt'],
            config['relative_action_time_scale'],
            config['rotational_diffusion'],
            fname=f"snapshots_{args.reward_subtype}_{args.exp_id[-6:-1]}",
            color_scheme=config['reward_type'],
            vision_range=config.get('vision_range'),
        )
    elif args.mode == 'trajectory':
        generate_trajectory_plot(
            states,
            config['env_size'],
            config['sigma'],
            exp_dir,
            fname=f"trajectories_{args.reward_subtype}_{args.exp_id[-6:-1]}",
        )
    print('Plotting Completed.')