import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
import json
import seaborn as sns
from typing import Optional


plt.rcParams['mathtext.fontset'] = 'cm'
# plt.rcParams['font.family'] = 'CMU Sans Serif'
plt.rcParams['font.size'] = 18

def plot_heatmap2(
    experiment_dir:str,
    save_path:str,
    x_name:str,
    y_name:str,
    x_label:str,
    y_label:str,
):  
    data_points = []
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

                # vision_range = config['vision_range']
                x = config[x_name]
                y = config[y_name]
                # sigma = config['sigma']
                # area_fraction = n_agents*np.pi*sigma*sigma/4 / (env_size*env_size)

                data_points.append({
                    # 'area_fraction': round(area_fraction,2),
                    # 'vision_range': #round(vision_range/sigma, 2),
                    x_name: x,
                    y_name: y,
                    'avg_normalized_return': normalized_return
                })
            except: pass
    
    df = pd.DataFrame(data_points)
    # Pivot the data to create a 2D grid
    heatmap_data = df.pivot(index=y_name, columns=x_name, values='avg_normalized_return')

    # Create the heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(heatmap_data, annot=True, fmt='.3f', cmap='plasma')#, cbar_kws={'label': r'$\langle\sum_t R(t)\rangle$'})
    plt.xlabel(x_label) #+r'$/\sigma$'
    plt.ylabel(y_label)
    plt.title(r'$\langle\sum_t r_t/r_\mathrm{max}\rangle$')
    plt.tight_layout()
    plt.savefig(f'{save_path}phase_diagram_{x_name}_{y_name}.pdf', format="pdf", dpi=300, bbox_inches="tight")
    plt.close()



if __name__ == "__main__":
    import dotenv
    import argparse


    dotenv.load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument('-r', '--reward_type', type=str, default='moment_of_inertia')
    parser.add_argument('-s', '--reward_subtype', type=str, default=None)
    # parser.add_argument('-x', type=str)
    # parser.add_argument('-y', type=str)
    args = parser.parse_args()

    exp_dir = os.getenv('exp_path')+f"{args.reward_type}/{args.reward_subtype}/"

    scan_name = 'ev_factor_n_leaders/'
    plot_heatmap2(
        experiment_dir=exp_dir+scan_name,
        save_path=exp_dir+scan_name,
        x_name='ev_factor',
        y_name='n_leaders',
        x_label = r'$\Gamma$',
        y_label='number of leaders',
    )
    print("Plotting completed.")
