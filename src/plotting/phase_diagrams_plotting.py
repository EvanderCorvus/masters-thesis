import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
import json
import seaborn as sns
from typing import Optional

from fig_style import apply_style, FIG_W, FIG_H

apply_style()

def parse_data(
    experiment_dir:str,
    x_name:str,
    y_name:str,
):
    data_points = []
    max_cum_reward = -np.inf
    min_cum_reward = np.inf
    for entry in os.scandir(experiment_dir):
        if entry.is_dir():
            try:
                with open(f"{entry.path}/config.json", "r") as file:
                    config = json.load(file)
                upper_bound = config['reward_scale']*config['test_steps']
                data=pd.read_csv(f"{entry.path}/test_data.csv")
                rewards = np.reshape(data['prev_reward'].values, (-1, config['n_leaders']))
                cumulative_rewards = np.sum(rewards, axis=0)
                avg_cum_rewards = np.mean(cumulative_rewards)
                normalized_return = avg_cum_rewards/upper_bound

                x = config[x_name]
                y = config[y_name]
                
                sigma = config['sigma']
                env_size = config['env_size']

                if x_name=='n_leaders': 
                    area_fraction = x*np.pi*sigma*sigma/4 / (env_size*env_size)
                    x = area_fraction
                elif y_name=='n_leaders':
                    area_fraction = y*np.pi*sigma*sigma/4 / (env_size*env_size)
                    y = area_fraction

                if x_name=='vision_range':
                    x = x / sigma
                elif y_name=='vision_range':
                    y = y / sigma

                x = round(x, 2)
                y = round(y, 2)

                data_points.append({
                    x_name: x,
                    y_name: y,
                    'avg_normalized_return': normalized_return
                })
            except: pass
    if len(data_points) == 0:
        raise ValueError(f"No valid data points found in {experiment_dir}")
    df = pd.DataFrame(data_points)
    return df

def _thin_ticklabels(labels: list, max_n: int) -> None:
    """Hide tick labels beyond max_n, always keeping first and last."""
    n = len(labels)
    if n <= max_n:
        return
    step = max(1, (n - 1) // (max_n - 1))
    keep = set(range(0, n, step)) | {n - 1}
    for i, lbl in enumerate(labels):
        lbl.set_visible(i in keep)


def plot_heatmap(
    df: pd.DataFrame,
    save_path: str,
    x_name: str,
    y_name: str,
    x_label: str,
    y_label: str,
    fname: str = None,
):
    # Average over duplicate (x, y) combinations, then pivot to create a 2D grid
    df = df.groupby([x_name, y_name], as_index=False)['avg_normalized_return'].mean()
    heatmap_data = df.pivot(index=y_name, columns=x_name, values='avg_normalized_return')

    # Heatmaps are included at 0.5\linewidth, so render at half the full scale.
    fig, ax = plt.subplots(figsize=(FIG_W / 2, FIG_H / 2), layout='constrained')

    n_rows, n_cols = heatmap_data.shape
    # Scale annotation font down for dense grids: 5 cols fits FONT_SIZE comfortably;
    # beyond that shrink proportionally so text stays inside cells.
    from fig_style import FONT_SIZE
    annot_fs = max(6, FONT_SIZE * 5 / max(n_cols, 5))

    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt='.2f',
        cmap='plasma',
        annot_kws={'fontsize': annot_fs},
        cbar_kws={'label': r'$\mathcal{J}$'},
        ax=ax,
    )
    ax.invert_yaxis()
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)

    # Ensure y-tick labels are horizontal (seaborn can leave them rotated)
    plt.setp(ax.get_yticklabels(), rotation=0, va='center')
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')

    # Thin labels on dense grids so they never crowd
    _thin_ticklabels(ax.get_xticklabels(), max_n=8)
    _thin_ticklabels(ax.get_yticklabels(), max_n=6)

    out_path = fname if fname is not None else f'{save_path}phase_diagram_{x_name}_{y_name}.pdf'
    fig.savefig(out_path, format='pdf', bbox_inches='tight', pad_inches=0.05)
    plt.close()

    return df


AXIS_LABELS = {
    'n_leaders': r'$\phi$',
    'vision_range': r'$r_v/\sigma$',
    'ev_factor': r'$\Gamma$',
    'relative_action_time_scale': r'$\nu$',
    'reward_scale': 'Reward Scale',
    'obs_space_scale': 'Obs.\ Space Scale',
    'rotational_diffusion': r'$D_R$',
}


def get_axis_label(param_name: str) -> str:
    return AXIS_LABELS.get(param_name, param_name.replace('_', ' ').title())


def plot_scan_stats(
    df:pd.DataFrame,
):
    print("Scan Statistics:")
    print(f"Max Return: {df['avg_normalized_return'].max()}")
    print(f"Min Return: {df['avg_normalized_return'].min()}")
    print(f"Mean Return: {df['avg_normalized_return'].mean()}")
    print(f"Std Return: {df['avg_normalized_return'].std()}")
    


if __name__ == "__main__":
    import dotenv
    import argparse

    dotenv.load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument('-r', '--reward_type', type=str, default='moment_of_inertia')
    parser.add_argument('-s', '--reward_subtype', type=str, default=None)
    parser.add_argument('-o', '--output_dir', type=str, default=None)
    parser.add_argument('-x', type=str, required=True, help='Config parameter for the x-axis')
    parser.add_argument('-y', type=str, required=True, help='Config parameter for the y-axis')
    args = parser.parse_args()

    exp_dir = os.getenv('exp_path')+f"{args.reward_type}/{args.reward_subtype}/{args.output_dir}/"

    x_name = args.x
    y_name = args.y

    df = parse_data(
        experiment_dir=exp_dir,
        x_name=x_name,
        y_name=y_name,
    )
    plot_heatmap(
        df=df,
        save_path=exp_dir,
        x_name=x_name,
        y_name=y_name,
        x_label=get_axis_label(x_name),
        y_label=get_axis_label(y_name),
    )
    print("Plotting completed.")
