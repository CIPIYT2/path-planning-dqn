"""
plot_results.py
Generate training plots from the saved training log.

Usage:
    python plot_results.py --log results/training_log.json
"""

import argparse
import json
import os
import numpy as np
import matplotlib.pyplot as plt


def smooth(values, window=50):
    out = []
    for i in range(len(values)):
        start = max(0, i - window + 1)
        out.append(np.mean(values[start:i+1]))
    return out


def plot_training(log_path, out_dir="results"):
    with open(log_path) as f:
        log = json.load(f)

    episodes = log["episode"]
    rewards  = log["reward"]
    successes = log["success"]
    epsilons  = log["epsilon"]

    sr_smooth = [sum(successes[max(0,i-49):i+1]) / min(i+1,50) * 100 for i in range(len(successes))]
    r_smooth  = smooth(rewards, window=50)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Success rate
    axes[0].plot(episodes, sr_smooth, color="#1f6eb5", linewidth=1.5)
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Success Rate (%)")
    axes[0].set_title("Success Rate (50-ep window)")
    axes[0].set_ylim(0, 100)
    axes[0].grid(True, alpha=0.3)

    # Average reward
    axes[1].plot(episodes, r_smooth, color="#e07b00", linewidth=1.5)
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Avg Episode Reward")
    axes[1].set_title("Average Reward (50-ep window)")
    axes[1].grid(True, alpha=0.3)

    # Epsilon decay
    axes[2].plot(episodes, epsilons, color="#555555", linewidth=1.5)
    axes[2].set_xlabel("Episode")
    axes[2].set_ylabel("Epsilon")
    axes[2].set_title("Exploration Rate (ε)")
    axes[2].set_ylim(0, 1.05)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "training_plots.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Plots saved to {out}")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=str, default="results/training_log.json")
    parser.add_argument("--out_dir", type=str, default="results")
    args = parser.parse_args()
    plot_training(args.log, args.out_dir)
