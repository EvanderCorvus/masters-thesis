import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
import json
import seaborn as sns
import argparse
import dotenv

from phase_diagrams_plotting import parse_data, plot_heatmap, get_axis_label, plot_scan_stats

plt.rcParams.update({
    "font.size": 15,
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "text.latex.preamble": r"\usepackage{bm}"
})

PARAM_SCAN_SEPARATOR = '-'


def is_param_scan_folder(folder_name: str) -> tuple[bool, str, str, str]:
    """
    Check if a folder name matches the pattern 'param1-param2' or 'param1-param2-label'.
    Returns (is_scan, x_name, y_name, label).
    """
    parts = folder_name.split(PARAM_SCAN_SEPARATOR)
    if len(parts) == 2:
        return True, parts[0], parts[1], ''
    if len(parts) == 3:
        return True, parts[0], parts[1], parts[2]
    return False, '', '', ''


def process_results_dir(results_dir: str):
    """
    Loop over all reward_type directories, then over all param_scan folders within each.
    """
    total_plots = 0
    total_errors = 0

    plots_dir = os.path.join(results_dir, 'plots')
    os.makedirs(plots_dir, exist_ok=True)
    print(f"Saving plots to: {plots_dir}")

    for reward_type_entry in os.scandir(results_dir):
        if not reward_type_entry.is_dir():
            continue
        if reward_type_entry.name == 'plots':
            continue
        reward_type = reward_type_entry.name
        print(f"\n{'='*60}")
        print(f"Processing reward type: {reward_type}")
        print(f"{'='*60}")

        for scan_folder_entry in os.scandir(reward_type_entry.path):
            if not scan_folder_entry.is_dir():
                continue

            folder_name = scan_folder_entry.name
            is_scan, x_name, y_name, label = is_param_scan_folder(folder_name)

            if not is_scan:
                print(f"  Skipping '{folder_name}' (not a param scan folder)")
                continue

            exp_dir = scan_folder_entry.path + '/'
            fname = f"diagram_{reward_type}_{x_name}-{y_name}" + (f"_{label}" if label else '') + '.pdf'
            save_path = os.path.join(plots_dir, fname)

            print(f"\n  Processing scan: '{folder_name}' (x={x_name}, y={y_name}" + (f", label={label}" if label else '') + ')')
            print(f"  Directory: {exp_dir}")

            try:
                df = parse_data(
                    experiment_dir=exp_dir,
                    x_name=x_name,
                    y_name=y_name,
                )
                plot_heatmap(
                    df=df,
                    save_path=plots_dir,
                    x_name=x_name,
                    y_name=y_name,
                    x_label=get_axis_label(x_name),
                    y_label=get_axis_label(y_name),
                    fname=save_path,
                )
                plot_scan_stats(df)
                print(f"  ✓ Saved: {save_path}")
                total_plots += 1
            except Exception as e:
                print(f"  ✗ Error processing '{folder_name}': {e}")
                total_errors += 1

    print(f"\n{'='*60}")
    print(f"Done. Generated {total_plots} plots, {total_errors} errors.")
    print(f"{'='*60}")


if __name__ == "__main__":
    dotenv.load_dotenv()

    parser = argparse.ArgumentParser(
        description="Batch phase diagram plotting. Loops over all reward_type dirs and param scan folders."
    )
    parser.add_argument(
        '-b', '--base_dir', type=str, default='moment_of_inertia',
    )
    args = parser.parse_args()

    
    exp_path = f'{os.getenv("exp_path")}{args.base_dir}/'
    results_dir = exp_path

    if not os.path.isdir(results_dir):
        raise ValueError(f"Results directory does not exist: {results_dir}")

    print(f"Scanning results directory: {results_dir}")
    process_results_dir(results_dir)