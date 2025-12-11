import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
import json
import seaborn as sns


plt.rcParams['mathtext.fontset'] = 'cm'
# plt.rcParams['font.family'] = 'CMU Sans Serif'
plt.rcParams['font.size'] = 18

def plot_heatmap2(
    experiment_ids:list,
    experiment_dir:str,
    save_path:str,
    x_label:str,
    y_label:str,
):  
    data_points = []
    for exp_id in experiment_ids:
        try:
            with open(f"{experiment_dir}{exp_id}/config.json", "r") as file:
                config = json.load(file)
            upper_bound = config['reward_scale']*config['test_steps']
            data=pd.read_csv(f"{experiment_dir}{exp_id}/test_data.csv")
            rewards = np.reshape(data['prev_reward'].values, (-1, config['n_leaders']))
            cumulative_rewards = np.sum(rewards, axis=0)
            avg_cum_rewards = np.mean(cumulative_rewards)
            normalized_return = avg_cum_rewards/upper_bound

            # vision_range = config['vision_range']
            x = config[x_label]
            y = config[y_label]
            # sigma = config['sigma']
            # area_fraction = n_agents*np.pi*sigma*sigma/4 / (env_size*env_size)
            print(x_label, x)
            print(y_label, y)
            data_points.append({
                # 'area_fraction': round(area_fraction,2),
                # 'vision_range': #round(vision_range/sigma, 2),
                x_label: x,
                y_label: y,
                'avg_normalized_return': normalized_return
            })
        except: pass
    
    df = pd.DataFrame(data_points)
    # Pivot the data to create a 2D grid
    heatmap_data = df.pivot(index=y_label, columns=x_label, values='avg_normalized_return')

    # Create the heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(heatmap_data, annot=True, fmt='.3f', cmap='plasma')#, cbar_kws={'label': r'$\langle\sum_t R(t)\rangle$'})
    plt.xlabel(x_label) #+r'$/\sigma$'
    plt.ylabel(y_label)
    plt.title(r'$\langle\sum_t r_t/r_\mathrm{max}\rangle$')
    plt.tight_layout()
    plt.savefig(f'{save_path}phase_diagram_{x_label}_{y_label}.png')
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

    # experiment_ids = np.arange(
    #     6356750, 6356770, 1
    #     ).tolist() + np.arange(
    #         6391211, 6391220, 1
    #     ).tolist() + [
    #         6391954, 6392789, 6393900, 6393815, 6394945, 6395116
    #     ]
    experiment_ids = [
            6392277,
            6395216,
            6395237,
            6395238,
            6396018,
            6397472,
            6398432,
            6398939,
            6399005,
            6399168,
            6399199,
            6399281,
            6399343,
            # 6402810,
            6402861,
            6403601
        ]
    plot_heatmap2(
        experiment_ids=experiment_ids,
        experiment_dir=exp_dir,
        save_path=exp_dir,
        x_label='rotational_diffusion',
        y_label='relative_action_time_scale',
    )
    print("Plotting completed.")
