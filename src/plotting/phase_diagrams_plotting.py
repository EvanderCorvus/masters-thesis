import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
import json
import seaborn as sns
from typing import Optional

from fig_style import apply_style, FONT_SIZE, FIG_W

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

def plot_heatmap(
    df: pd.DataFrame,
    save_path: str,
    x_name: str,
    y_name: str,
    x_label: str,
    y_label: str,
    fname: str = None,
    cell: float = 0.5,  # inches per grid cell
):
    # Average over duplicate (x, y) combinations, then pivot to create a 2D grid
    df = df.groupby([x_name, y_name], as_index=False)['avg_normalized_return'].mean()
    heatmap_data = df.pivot(index=y_name, columns=x_name, values='avg_normalized_return')

    n_rows, n_cols = heatmap_data.shape
    ax_w = cell * n_cols
    ax_h = cell * n_rows

    # Fixed outer margins in inches (left: ylabel+yticks, bottom: xlabel+xticks,
    # top: small padding, right: colorbar + its label)
    L, B, T, R = 0.75, 0.60, 0.15, 0.90
    fig_w = L + ax_w + R
    fig_h = T + ax_h + B

    # Scale fonts so they appear as FONT_SIZE after the figure is scaled to FIG_W in the document.
    # For fig_w < FIG_W the figure is enlarged in LaTeX, so code fonts must be proportionally smaller.
    doc_scale = fig_w / FIG_W
    annot_fs = FONT_SIZE * doc_scale

    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_axes([L / fig_w, B / fig_h, ax_w / fig_w, ax_h / fig_h])

    with plt.rc_context({
        'font.size':       FONT_SIZE * doc_scale,
        'axes.labelsize':  FONT_SIZE * doc_scale,
        'xtick.labelsize': (FONT_SIZE - 1) * doc_scale,
        'ytick.labelsize': (FONT_SIZE - 1) * doc_scale,
    }):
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

    out_path = fname if fname is not None else f'{save_path}phase_diagram_{x_name}_{y_name}.pdf'
    fig.savefig(out_path, format='pdf', dpi=300, bbox_inches='tight')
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
