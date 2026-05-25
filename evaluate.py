"""
evaluate.py
Evaluate a trained DQN agent and compare with A* and greedy baselines.

Usage:
    python evaluate.py --model_path models/dqn_agent.pt --density medium
"""

import argparse
import json
import os
import numpy as np
from collections import deque

from environment import GridEnvironment
from dqn_agent import DQNAgent


# ------------------------------------------------------------------
# Baselines
# ------------------------------------------------------------------

def astar(env):
    """A* search on the current environment. Returns path length or None."""
    import heapq
    start = env.start
    goal = env.goal
    obstacles = env.obstacles
    grid_size = env.grid_size

    def h(pos):
        return abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])

    open_set = [(h(start), 0, start)]
    g_score = {start: 0}
    visited = set()

    while open_set:
        _, g, pos = heapq.heappop(open_set)
        if pos in visited:
            continue
        visited.add(pos)
        if pos == goal:
            return g
        for dr, dc in env.ACTIONS:
            npos = (pos[0] + dr, pos[1] + dc)
            if not env._is_valid(npos) or npos in obstacles:
                continue
            ng = g + 1
            if ng < g_score.get(npos, float("inf")):
                g_score[npos] = ng
                heapq.heappush(open_set, (ng + h(npos), ng, npos))
    return None  # no path found


def greedy_episode(env):
    """Greedy Manhattan-distance heuristic. Returns (success, steps)."""
    pos = env.start
    visited = set()
    steps = 0
    while steps < env.max_steps:
        if pos == env.goal:
            return True, steps
        visited.add(pos)
        best_action = None
        best_dist = float("inf")
        for i, (dr, dc) in enumerate(env.ACTIONS):
            npos = (pos[0] + dr, pos[1] + dc)
            if not env._is_valid(npos) or npos in env.obstacles or npos in visited:
                continue
            d = abs(npos[0] - env.goal[0]) + abs(npos[1] - env.goal[1])
            if d < best_dist:
                best_dist = d
                best_action = (i, npos)
        if best_action is None:
            break
        _, pos = best_action
        steps += 1
    return False, steps


# ------------------------------------------------------------------
# DQN evaluation
# ------------------------------------------------------------------

def evaluate_dqn(agent, env, n_episodes=100):
    agent.q_net.eval()
    successes = 0
    path_lengths = []

    for _ in range(n_episodes):
        state = env.reset(regenerate=True)
        if not env.is_solvable():
            continue  # skip unsolvable instances
        steps = 0
        done = False
        old_eps = agent.epsilon
        agent.epsilon = 0.0  # greedy during eval
        while not done:
            action = agent.select_action(state)
            state, _, done, info = env.step(action)
            steps += 1
        agent.epsilon = old_eps
        if info["outcome"] == "success":
            successes += 1
            path_lengths.append(steps)

    sr = successes / n_episodes * 100
    avg_len = np.mean(path_lengths) if path_lengths else float("nan")
    return sr, avg_len, path_lengths


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def evaluate(model_path, density="medium", n_episodes=100, seed=99):
    DENSITY_MAP = {"low": 0.10, "medium": 0.20, "high": 0.35}
    obstacle_density = DENSITY_MAP.get(density, 0.20)

    env = GridEnvironment(grid_size=10, obstacle_density=obstacle_density, seed=seed)
    agent = DQNAgent(state_size=env.state_size, action_size=env.action_size)
    agent.load(model_path)

    print(f"\nEvaluating on {n_episodes} episodes | density={density}")
    print("=" * 55)

    # --- DQN ---
    dqn_sr, dqn_len, _ = evaluate_dqn(agent, env, n_episodes)
    print(f"DQN        | Success: {dqn_sr:5.1f}% | Avg path: {dqn_len:.1f} steps")

    # --- A* ---
    astar_success = 0
    astar_lengths = []
    for _ in range(n_episodes):
        env.reset(regenerate=True)
        if not env.is_solvable():
            continue
        length = astar(env)
        if length is not None:
            astar_success += 1
            astar_lengths.append(length)
    astar_sr = astar_success / n_episodes * 100
    astar_len = np.mean(astar_lengths) if astar_lengths else float("nan")
    print(f"A*         | Success: {astar_sr:5.1f}% | Avg path: {astar_len:.1f} steps")

    # --- Greedy ---
    greedy_success = 0
    greedy_lengths = []
    for _ in range(n_episodes):
        env.reset(regenerate=True)
        success, steps = greedy_episode(env)
        if success:
            greedy_success += 1
            greedy_lengths.append(steps)
    greedy_sr = greedy_success / n_episodes * 100
    greedy_len = np.mean(greedy_lengths) if greedy_lengths else float("nan")
    print(f"Greedy     | Success: {greedy_sr:5.1f}% | Avg path: {greedy_len:.1f} steps")

    print("=" * 55)

    results = {
        "density": density,
        "n_episodes": n_episodes,
        "dqn":    {"success_rate": dqn_sr,    "avg_path_length": dqn_len},
        "astar":  {"success_rate": astar_sr,   "avg_path_length": float(astar_len)},
        "greedy": {"success_rate": greedy_sr,  "avg_path_length": float(greedy_len)},
    }

    os.makedirs("results", exist_ok=True)
    out = f"results/eval_{density}.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {out}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="models/dqn_agent.pt")
    parser.add_argument("--density", type=str, default="medium", choices=["low", "medium", "high"])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=99)
    args = parser.parse_args()
    evaluate(args.model_path, args.density, args.episodes, args.seed)
