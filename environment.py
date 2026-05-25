"""
environment.py
Grid-based navigation environment for DQN path planning.
"""

import numpy as np
import random
from collections import deque


class GridEnvironment:
    """
    A discrete NxN grid environment for robot navigation.
    Robot starts at (0,0) and must reach (N-1, N-1) avoiding obstacles.
    """

    ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right
    ACTION_NAMES = ["up", "down", "left", "right"]

    def __init__(self, grid_size=10, obstacle_density=0.2, seed=None):
        self.grid_size = grid_size
        self.obstacle_density = obstacle_density
        self.rng = random.Random(seed)
        self.start = (0, 0)
        self.goal = (grid_size - 1, grid_size - 1)
        self.max_steps = grid_size * grid_size * 3
        # state: 5x5 local view (25) + goal direction (2)
        self.state_size = 27
        self.action_size = 4
        self.obstacles = set()
        self.robot_pos = self.start
        self.steps = 0
        self._generate_obstacles()

    def _generate_obstacles(self):
        self.obstacles = set()
        n = int(self.grid_size ** 2 * self.obstacle_density)
        attempts = 0
        while len(self.obstacles) < n and attempts < 10000:
            r = self.rng.randint(0, self.grid_size - 1)
            c = self.rng.randint(0, self.grid_size - 1)
            pos = (r, c)
            if pos != self.start and pos != self.goal:
                self.obstacles.add(pos)
            attempts += 1

    def _is_valid(self, pos):
        r, c = pos
        return 0 <= r < self.grid_size and 0 <= c < self.grid_size

    def _manhattan(self, pos):
        return abs(pos[0] - self.goal[0]) + abs(pos[1] - self.goal[1])

    def _get_state(self):
        r, c = self.robot_pos
        view = np.zeros(25, dtype=np.float32)
        idx = 0
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                nr, nc = r + dr, c + dc
                if not self._is_valid((nr, nc)):
                    view[idx] = 1.0
                elif (nr, nc) in self.obstacles:
                    view[idx] = 1.0
                elif (nr, nc) == self.goal:
                    view[idx] = 0.5
                idx += 1
        dr = self.goal[0] - r
        dc = self.goal[1] - c
        dist = max(1, abs(dr) + abs(dc))
        goal_dir = np.array([dr / dist, dc / dist], dtype=np.float32)
        return np.concatenate([view, goal_dir])

    def reset(self, regenerate=True):
        if regenerate:
            self._generate_obstacles()
        self.robot_pos = self.start
        self.steps = 0
        return self._get_state()

    def step(self, action):
        dr, dc = self.ACTIONS[action]
        r, c = self.robot_pos
        new_pos = (r + dr, c + dc)
        old_dist = self._manhattan(self.robot_pos)
        self.steps += 1

        if not self._is_valid(new_pos):
            done = self.steps >= self.max_steps
            return self._get_state(), -0.5, done, {"outcome": "wall"}

        if new_pos in self.obstacles:
            done = self.steps >= self.max_steps
            return self._get_state(), -5.0, done, {"outcome": "collision"}

        self.robot_pos = new_pos
        new_dist = self._manhattan(self.robot_pos)

        if self.robot_pos == self.goal:
            return self._get_state(), 10.0, True, {"outcome": "success"}

        delta_d = old_dist - new_dist
        reward = -0.05 + delta_d * 0.3
        done = self.steps >= self.max_steps
        return self._get_state(), reward, done, {"outcome": "step"}

    def render(self):
        grid = [["." for _ in range(self.grid_size)] for _ in range(self.grid_size)]
        for (r, c) in self.obstacles:
            grid[r][c] = "#"
        gr, gc = self.goal
        grid[gr][gc] = "G"
        rr, rc = self.robot_pos
        grid[rr][rc] = "R"
        print("\n".join(" ".join(row) for row in grid))
        print()

    def is_solvable(self):
        visited = {self.start}
        queue = deque([self.start])
        while queue:
            pos = queue.popleft()
            if pos == self.goal:
                return True
            for ddr, ddc in self.ACTIONS:
                npos = (pos[0] + ddr, pos[1] + ddc)
                if self._is_valid(npos) and npos not in self.obstacles and npos not in visited:
                    visited.add(npos)
                    queue.append(npos)
        return False
