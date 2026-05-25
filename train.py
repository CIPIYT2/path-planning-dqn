"""
train.py
Training loop for the DQN navigation agent.

Usage:
    python train.py                          # default settings
    python train.py --density medium         # medium obstacle density
    python train.py --episodes 2000 --seed 42
"""

import argparse
import os
import json
import numpy as np

from environment import GridEnvironment
from dqn_agent import DQNAgent

DENSITY_MAP = {"low": 0.10, "medium": 0.20, "high": 0.35}


def train(
    episodes=1000,
    grid_size=10,
    density="medium",
    seed=0,
    save_path="models/dqn_agent.pt",
    results_path="results/training_log.json",
):
    obstacle_density = DENSITY_MAP.get(density, 0.20)
    print(f"Training DQN | grid={grid_size}x{grid_size} | density={density} ({obstacle_density}) | episodes={episodes}")

    env = GridEnvironment(grid_size=grid_size, obstacle_density=obstacle_density, seed=seed)
    agent = DQNAgent(
        state_size=env.state_size,
        action_size=env.action_size,
        lr=1e-3,
        gamma=0.95,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.94,
        batch_size=64,
        buffer_size=10000,
        target_update=200,
    )

    log = {
        "episode": [],
        "reward": [],
        "steps": [],
        "success": [],
        "epsilon": [],
    }

    successes = 0
    window = 50  # rolling window for reporting

    for ep in range(1, episodes + 1):
        state = env.reset(regenerate=True)
        total_reward = 0.0
        ep_steps = 0
        done = False

        while not done:
            action = agent.select_action(state)
            next_state, reward, done, info = env.step(action)
            agent.store(state, action, reward, next_state, done)
            agent.train_step()
            state = next_state
            total_reward += reward
            ep_steps += 1

        success = info["outcome"] == "success"
        if success:
            successes += 1

        agent.decay_epsilon()

        log["episode"].append(ep)
        log["reward"].append(round(total_reward, 3))
        log["steps"].append(ep_steps)
        log["success"].append(int(success))
        log["epsilon"].append(round(agent.epsilon, 4))

        if ep % window == 0:
            recent = log["success"][-window:]
            sr = sum(recent) / window * 100
            avg_r = np.mean(log["reward"][-window:])
            print(f"Ep {ep:5d} | SR(last {window}): {sr:5.1f}% | AvgReward: {avg_r:7.2f} | ε={agent.epsilon:.3f}")

    # Save model
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    agent.save(save_path)

    # Save training log
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"Training log saved to {results_path}")

    overall_sr = successes / episodes * 100
    print(f"\nFinal success rate: {overall_sr:.1f}% over {episodes} episodes")
    return log


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DQN navigation agent")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--grid_size", type=int, default=10)
    parser.add_argument("--density", type=str, default="medium", choices=["low", "medium", "high"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save_path", type=str, default="models/dqn_agent.pt")
    parser.add_argument("--results_path", type=str, default="results/training_log.json")
    args = parser.parse_args()

    train(
        episodes=args.episodes,
        grid_size=args.grid_size,
        density=args.density,
        seed=args.seed,
        save_path=args.save_path,
        results_path=args.results_path,
    )
