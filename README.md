# Path Planning and Obstacle Avoidance Using Machine Learning

Master Thesis — Intelligent Software Robotics  
West University of Timișoara  
Author: Fara Ciprian-Petru  
Supervisor: Lect. Dr. Alin Brîndușescu

---

## Overview

A Deep Q-Network (DQN) agent trained to navigate a 10×10 grid environment
from start (0,0) to goal (9,9) while avoiding obstacles.

---

## Project Structure

```
src/
  environment.py   — grid navigation environment
  dqn_agent.py     — DQN agent (QNetwork, ReplayBuffer, DQNAgent)
  train.py         — training loop
  evaluate.py      — evaluation vs A* and greedy baselines
  plot_results.py  — generate training plots
models/            — saved model checkpoints
results/           — training logs and evaluation results
requirements.txt
README.md
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Usage

### Train

```bash
cd src
python train.py --density medium --episodes 1000 --seed 0
# Options: --density low / medium / high
```

### Evaluate

```bash
python evaluate.py --model_path models/dqn_agent.pt --density medium
```

### Plot training curves

```bash
python plot_results.py --log results/training_log.json
```

---

## Hyperparameters

| Parameter         | Value  |
|-------------------|--------|
| Grid size         | 10×10  |
| State size        | 27     |
| Network layers    | 128-64-32-4 |
| Learning rate     | 1e-3   |
| Discount (γ)      | 0.95   |
| ε start / end     | 1.0 / 0.05 |
| ε decay           | 0.94 / episode |
| Batch size        | 64     |
| Replay buffer     | 10,000 |
| Target update     | 200 steps |
