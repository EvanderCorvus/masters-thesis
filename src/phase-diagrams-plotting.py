import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
import json
import seaborn as sns
from typing import Optional


plt.rcParams.update({
    "font.size": 15,
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "text.latex.preamble": r"\usepackage{bm}"
})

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
                
                if x_name=='n_leaders': 
                    env_size = config['env_size']
                    sigma = config['sigma']
                    area_fraction = x*np.pi*sigma*sigma/4 / (env_size*env_size)
                    x = round(area_fraction,2)
                elif y_name=='n_leaders':
                    env_size = config['env_size']
                    sigma = config['sigma']
                    area_fraction = y*np.pi*sigma*sigma/4 / (env_size*env_size)
                    y = round(area_fraction,2)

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
    save_path:str,
    x_name:str,
    y_name:str,
    x_label:str,
    y_label:str,
):  
    # Pivot the data to create a 2D grid
    heatmap_data = df.pivot(index=y_name, columns=x_name, values='avg_normalized_return')

    # Create the heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(heatmap_data, annot=True, fmt='.2f', cmap='plasma')#, cbar_kws={'label': r'$\langle\sum_t R(t)\rangle$'})
    plt.xlabel(x_label) #+r'$/\sigma$'
    plt.ylabel(y_label)
    plt.title(r'$\langle\sum_t r_t/r_\mathrm{max}\rangle$')
    plt.tight_layout()
    plt.savefig(f'{save_path}phase_diagram_{x_name}_{y_name}.pdf', format="pdf", dpi=300, bbox_inches="tight")
    plt.close()

    return df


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

    # parser.add_argument('-x', type=str)
    # parser.add_argument('-y', type=str)
    args = parser.parse_args()

    exp_dir = os.getenv('exp_path')+f"{args.reward_type}/{args.reward_subtype}/{args.output_dir}/"

    x_name = 'vision_range'
    y_name = 'ev_factor'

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
        x_label = 'Vision Range',
        y_label = 'Ev Factor',
    )
    print("Plotting completed.")
