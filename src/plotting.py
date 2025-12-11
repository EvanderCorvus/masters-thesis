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



plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['font.size'] = 14

@njit
def dist_PBC(states, size, origin):
    dx = np.abs(origin - states)
    dx = np.where(dx > size / 2, size - dx, dx)
    dist = np.sqrt((dx ** 2).sum(axis=-1))
    return dist

@njit
def relative_vectors_pbs(states, size, origin):
    N, D = states.shape
    relative_vectors = np.empty((N, D), dtype=np.float64)
    for i in range(N):
        #if not mask[sorting_indices[i]]: break
        delta = states[i] - origin
        relative_vectors[i] = delta - np.round(delta / size) * size
    return relative_vectors

@njit
def center_of_mass_PBC(states, size):
    thetas = 2*np.pi*states/size
    center_of_mass = np.empty(states.shape[1], dtype=np.float64)
    for i in range(states.shape[1]):
        xi = np.cos(thetas[:, i]).mean()
        zeta = np.sin(thetas[:, i]).mean()
        phi = np.arctan2(-zeta, -xi) + np.pi
        center_of_mass[i] = size*phi/(2*np.pi)
    return center_of_mass

@njit
def eigen_calculation(states, size):
    
    origin = center_of_mass_PBC(states, size)
    relative_vectors = relative_vectors_pbs(states, size, origin)
    n_agents = states.shape[0]
    local_moment_of_inertia = np.zeros((2, 2), dtype=np.float64)
    for j in range(n_agents):
        relative_pos = relative_vectors[j]
        r2 = np.linalg.norm(relative_pos)**2

        local_moment_of_inertia[0][0] += r2 - (relative_pos[0] * relative_pos[0])
        local_moment_of_inertia[1][1] += r2 - (relative_pos[1] * relative_pos[1])
        local_moment_of_inertia[0][1] += -(relative_pos[0] * relative_pos[1])
    
    local_moment_of_inertia[1][0] = local_moment_of_inertia[0][1]
    eigenvalues, eigenvectors = np.linalg.eigh(local_moment_of_inertia)
    
    eigenvec = eigenvectors[np.argmax(eigenvalues)]
    if eigenvec[0] < 0: eigenvec*= -1

    return eigenvalues, eigenvec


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

    bbox = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    ax_width_in = bbox.width
    s = (diameter*ax_width_in/size*72)**2

    # Iterate over each frame
    for i in idxs:
        ax.cla()
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_xlim(0, size)
        ax.set_ylim(0, size)
        # Calculate CoM s.t. PBCs
        CoM = center_of_mass_PBC(data[i], size)
        _, eigenvector = eigen_calculation(data[i], size)
        avg_orientation_vector = np.mean(
            np.exp(1j*orientations[i])
        )
        colors = np.linspace(0, 1, data.shape[1])
        ax.scatter(data[i, :, 0], data[i, :, 1], c=colors, s=s)#[i], cmap=cmr.pride, vmin=-np.pi, vmax=np.pi)
        ax.scatter(CoM[0], CoM[1], c='red', s=100, marker='1', label='CoM')
        ax.arrow(
            CoM[0], CoM[1], 
            eigenvector[0], eigenvector[1],
            head_width=size*0.02, head_length=size*0.03, 
            fc='black', ec='black', linewidth=2, label=r'$\mathbf{v}_1$'
        )
        ax.arrow(
            CoM[0], CoM[1],
            avg_orientation_vector.real,
            avg_orientation_vector.imag,
            head_width=size*0.02, head_length=size*0.03,
            fc='blue', ec='blue', linewidth=2, label=r'$\langle\mathbf{e}\rangle$'
        )
        ax.legend(loc='upper right')
        fig.savefig(f'{paths_path}/path_step_{i:4}.png')
    plt.close(fig)


def make_animation(folder_path, fps, fname):
    img_path = folder_path + 'paths'
    image_files = sorted([os.path.join(img_path, img) for img in os.listdir(img_path) if img.endswith(".png")])
    clip = ImageSequenceClip(image_files, fps)  # adjust fps (frames per second) as needed
    clip.write_videofile(f"{folder_path}{fname}.mp4")  # save the animation to a file
    clip.close()
    shutil.rmtree(exp_dir + '/paths')


@njit
def pair_distances(states, size):
    t, N, _ = states.shape
    distances = np.empty((t, N*(N - 1)//2))
    for k in range(t):
        idx = 0
        dist = np.empty((N*(N-1)//2), dtype=np.float64)
        for j in range(N):
            for i in range(j+1, N):
                d = dist_PBC(states[k, j], size, states[k, i])
                dist[idx] = d
                idx += 1
        distances[k] = dist

    return distances.flatten()


def plot_pair_correlation(ax, states, size, D, vision_range, d0=None):
    # Assume that equilibrium is reached after a third of the simulation
    distances = pair_distances(states[states.shape[0] // 3:], size)
    mask = distances < size/2

    sns.histplot(distances[mask], ax=ax, kde=True, stat='density')
    ax.set_xlabel(r'$r$')
    ax.set_ylabel(r'$g(r)$')

    ax.axvline(D, color='g', linestyle='--', label='Particle Diameter')
    if vision_range <= size/2:
        ax.axvline(vision_range, color='b', linestyle='--', label='Vision Range')
    if d0 is not None:
        ax.axvline(d0, color='r', linestyle='--', label='d0')
    ax.legend()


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
    ax.set_ylabel('Jensen Shannon Distance')
    ax.set_xlabel('Time Window (%)')
    ax.set_ylim(0, max(d)+0.1)

    # fig.savefig(f'{path}/jensen_shannon.png')
    # plt.close(fig)


def plot_global_shape_and_alignment(
        ax, 
        states, 
        orientation,
        size, 
        ev_factor, 
        decay_factor
    ):
    asymmetry = np.empty(states.shape[0])
    alignment = np.empty(states.shape[0])
    for i in range(states.shape[0]):
        ass, ali = global_asymmetry(states[i], size, ev_factor, decay_factor)
        asymmetry[i] = ass
        alignment[i] = np.cos(ali-orientation[i].mean())
    ax.plot(asymmetry, label='Global asymmetry')
    ax.plot(alignment, label='Global alignment (cosine)')
    ax.set_xlabel('Test Step')
    ax.legend()


def plot_reward(ax, rewards, stds, reward_scale):
    reduced_rewards = rewards/reward_scale
    ax.plot(reduced_rewards)
    ax.fill_between(
        np.arange(len(rewards)), 
        reduced_rewards-stds, 
        reduced_rewards+stds, 
        alpha=0.5
    )
    ax.set_ylim(-1.0, 1.0)
    ax.set_ylabel('Reduced Reward')
    ax.set_xlabel('Time Step')
    ax.set_title(f'Test Rewards with scaling {reward_scale}')


def plot_order_params(ax, polar_order):

    ax.plot(polar_order, label='Polar Order')
    ax.set_ylabel('Polar Order')
    ax.set_xlabel('Test Step')
    ax.set_ylim(0., 1.0)

def plot_reward_variance(ax, rewards, time_window):
    T, N = rewards.shape
    mean_variances = np.zeros(T-time_window)
    for t in range(T-time_window):
        subset = rewards[t:t+time_window, :]
        variances = np.var(subset, axis=0)
        mean_variances[t] = variances.mean()
    
    ax.plot(mean_variances)
    ax.set_xlabel('Train Step')
    ax.set_title(r'$\langle\sigma^2_R\rangle$' + f'; Time Window: {time_window}')
    
def plot_obs_correlation(ax, observations):
    t, N, d = observations.shape
    # flat_obs = observations.reshape(t, N*d)
    # corr_coef = np.array([
    #     np.corrcoef(observations[t], observations[t+1], rowvar=False)[0, 1]
    #     for t in range(t - 1)
    # ])
    correlations = np.empty(t - 1)
    for i in range(t-1):
        similarities = np.empty(N)
        for n in range(N):
            similarities[n] = np.dot(observations[i, n], observations[i+1, n]) / (
                np.linalg.norm(observations[i, n]) * np.linalg.norm(observations[i+1, n])
            )
        correlations[i] = np.mean(similarities)
    
    ax.plot(correlations, label='Cosine Similarity')
    # ax.plot(corr_coef, label='Correlation Coefficient', alpha=0.5)
    # ax.legend()
    ax.set_title('Cosine Similarity between Obs')
    ax.set_xlabel('Time Step')
    ax.set_ylim(-1., 1.)

def plot_moment_of_inertia_params(
    ax,
    thetas,
    lambda1,
    lambda2,
    ev_factor=None
):
    thetas = np.where(thetas > np.pi, np.nan, thetas)
    mean_thetas = np.nanmean(thetas, axis=1)
    var_thetas = np.nanvar(thetas, axis=1)

    ax2 = ax.twinx()
    ax2.set_ylabel(r'$\langle \angle(\mathbf{e}, \mathbf{EV})\rangle$')
    ax2.set_yticks(
        [-np.pi, -np.pi/2, 0, np.pi/2, np.pi], 
        labels=[r'$-\pi$', r'$-\frac{\pi}{2}$', '0', r'$\frac{\pi}{2}$', r'$\pi$']
    )
    ax2.plot(
        mean_thetas, 
        c='r',
        alpha=0.5,
    )
    ax2.fill_between(
        np.arange(len(mean_thetas)), 
        mean_thetas-var_thetas, 
        mean_thetas+var_thetas, 
        alpha=0.2,
        color='r'
    )
    with np.errstate(divide='ignore', invalid='ignore'):
        ev_ratio = np.divide(lambda1, lambda2)
    ev_mean = np.nanmean(ev_ratio, axis=1)
    # ev_variance = np.nanvar(ev_ratio, axis=1)

    # lambda1_mean = np.nanmean(lambda1, axis=1)
    # lambda2_mean = np.nanmean(lambda2, axis=1)

    # lambda1_variance = np.nanvar(lambda1, axis=1)
    # lambda2_variance = np.nanvar(lambda2, axis=1)

    # ax.plot(
    #     lambda1_mean, 
    #     label=r'$\langle \lambda_1 \rangle$', 
    #     c='b'
    # )
    # ax.fill_between(
    #     np.arange(len(lambda1_mean)), 
    #     lambda1_mean-lambda1_variance, 
    #     lambda1_mean+lambda1_variance, 
    #     alpha=0.2,
    #     color='b'
    # )
    # ax.plot(
    #     lambda2_mean,
    #     label=r'$\langle \lambda_2 \rangle$',
    #     c='g'
    # )
    # ax.fill_between(
    #     np.arange(len(lambda2_mean)),
    #     lambda2_mean-lambda2_variance,
    #     lambda2_mean+lambda2_variance,
    #     alpha=0.2,
    #     color='g'
    # )

    ax.plot(
        # lambda1_mean/lambda2_mean,
        ev_mean,
        label=r'$\langle \lambda_1 / \lambda_2\rangle $',#\rangle /\langle
        c='g'
    )
    ax.set_ylabel('Eigenvalues')
    ax.set_xlabel('Test Step')
    # try:
    #     ax.set_ylim(0., max(ev_mean)*1.5)
    # except:
    ax.set_ylim(
        0., 
        round(np.nanmedian(ev_mean)+2*np.nanstd(ev_mean))
    )

    if ev_factor is not None:
        ax.axhline(ev_factor, color='b', linestyle='--')#  label='Desired EV Ratio'
    
    ax.legend(loc='upper right', ncol=3)


if __name__ == '__main__':
    print('Starting Plotting')
    dotenv.load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument('-j', '--job_id', type=str, default=None)
    parser.add_argument('-e', '--exp_id', type=str, default=None)
    parser.add_argument('-r', '--reward_type', type=str, default=None)
    parser.add_argument('-s', '--reward_subtype', type=str, default=None)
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

    #### PLOTTING ####
    # TODO: create plotting for relevant sizes (ev ratio, theta, ...) (is reward dependant).
    fig, axs = plt.subplots(3, 2, figsize=(10, 10))
    plot_pair_correlation(
        axs[0, 0],
        states, 
        config['env_size'],
        config['sigma'],
        min(config['vision_range'], max_dist),
        None
        )
    # plot_jensen_shannon(axs[2, 1], states, config['env_size'], exp_dir)
    #plot_clusters(axs[0, 1], states, config['sigma'])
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
    plot_moment_of_inertia_params(
        axs[0, 1],
        theta,
        lambda1,
        lambda2,
        config['ev_factor'] if config['reward_subtype'] in rewards_with_ev_factor else None
    )
    plot_reward(axs[1, 0], mean_rewards, stds, config['reward_scale']) 
    plot_order_params(axs[1, 1], polar_order)
    try:
        plot_reward_variance(axs[2, 0], train_rewards, 10)
    except: pass

    plot_obs_correlation(axs[2, 1], observations)
    
    plt.tight_layout()
    plt.savefig(f'{exp_dir}{mode}_plots.png')
    plt.close(fig)

    generate_scatter_plots(
        states, 
        orientations,
        config['env_size'],
        config['sigma'],
        exp_dir, 
        plot_frame_skip, 
        orientations,
        config['reward_type']
    )
    make_animation(exp_dir, config['frame_rate'], f'{mode}_paths')

    print(f'done with {mode} plotting')
