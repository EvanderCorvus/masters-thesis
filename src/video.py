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
    "font.size": 14,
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
    
    fig, ax = plt.subplots(figsize=(8, 8))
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
            fig, ax = plt.subplots(figsize=(8, 8))
            
        ax.cla()
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_xlim(0, size)
        ax.set_ylim(0, size)
        # Draw rotation reward heatmap as background if applicable
        if color_squeme == 'rotation' and vision_range is not None:
            _, _, heatmap_vals = reward_heatmap_rotation(
                data[i], orientations[i],
                env_size=size,
                vision_range=vision_range,
            )
            ax.imshow(
                heatmap_vals,
                origin='lower',
                extent=[0, size, 0, size],
                cmap='RdBu',
                vmin=-1, vmax=1,
                aspect='equal',
                interpolation='bilinear',
                alpha=0.6,
                zorder=0,
            )
        # Calculate CoM s.t. PBCs
        CoM = center_of_mass_PBC(data[i], size)
        _, _, eigenvector = eigen_calculation(data[i], size)
        avg_orientation_vector = np.mean(
            np.exp(1j*orientations[i])
        )
        colors = np.linspace(0, 1, data.shape[1])
        ax.scatter(data[i, :, 0], data[i, :, 1], c=colors, s=s)
        ax.scatter(CoM[0], CoM[1], c='red', s=100, marker='1', label='CoM')
        ax.arrow(
            CoM[0], CoM[1], 
            eigenvector[0], eigenvector[1],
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
        title=None,
    ):
    
    idxs = np.linspace(start_frame, end_frame, 6, dtype=int)
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10), sharex=True, sharey=True)
    axes = axes.flatten()
    act_frequency = np.ceil(relative_action_time_scale/(rotational_diffusion*dt)).astype(int)

    if title:
        fig.suptitle(title, fontsize=20)

    bbox = axes[0].get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    ax_width_in = bbox.width
    s = (diameter*ax_width_in/size*72)**2

    for ax, i in zip(axes, idxs):
        ax.set_xlim(0, size)
        ax.set_ylim(0, size)
        
        CoM = center_of_mass_PBC(data[i], size)
        _, _, eigenvector = eigen_calculation(data[i], size)
        avg_orientation_vector = np.mean(
            np.exp(1j*orientations[i])
        )
        colors = np.linspace(0, 1, data.shape[1])
        
        ax.scatter(data[i, :, 0], data[i, :, 1], c=colors, s=s)
        ax.arrow(
            CoM[0], CoM[1], 
            eigenvector[0], eigenvector[1],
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
        ax.set_title(f't = {i*dt*act_frequency:.1f}')
        
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper left', bbox_to_anchor=(0, 1), ncol=3)
    
    plt.tight_layout()
    fig.savefig(f'{path}/snapshots.pdf', bbox_inches='tight')
    plt.close(fig)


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
        make_animation(exp_dir, fps=10, fname=f"{args.reward_subtype}_paths")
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
            int(0.75 * n_frames),
            int(0.95 * n_frames),
            config['dt'],
            config['relative_action_time_scale'],
            config['rotational_diffusion'],
            title=f"{args.reward_subtype} - {args.exp_id}",
        )
    print('Plotting Completed.')