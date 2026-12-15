# Q-Learning vs SARSA in GridWorld

A small reinforcement learning project built for a course assignment. I created a simple grid environment and used it to compare two tabular control methods: Q-Learning and SARSA.

## Environment

- Grid size: 3 rows by 4 columns
- Start: top-left cell
- Goal: bottom-right cell
- Obstacles: cells marked `X`
- Reward for reaching the goal: +10
- Reward for hitting an obstacle: -10
- Reward for each normal move: -1

The agent receives the current grid position and chooses one of four actions: up, down, left, or right.

## Algorithms

**Q-Learning** is off-policy. Its update uses the best estimated value of the next state:

```text
Q(s,a) <- Q(s,a) + alpha * [r + gamma * max_a' Q(s',a') - Q(s,a)]
```

**SARSA** is on-policy. It uses the value of the next action actually selected by the current policy:

```text
Q(s,a) <- Q(s,a) + alpha * [r + gamma * Q(s',a') - Q(s,a)]
```

For both algorithms, the future-value term is set to zero when the transition ends an episode.

## Project Structure

```text
.
├── algorithms/
│   ├── q_learning.py
│   └── sarsa.py
├── env/
│   └── grid_world.py
├── visualization/
│   ├── compare.py
│   ├── heatmap.py
│   ├── policy_visualization.py
│   ├── stability_plot.py
│   └── trajectory_animation.py
├── requirements.txt
└── README.md
```

## Setup

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
```

Activate the environment, then install the dependencies:

```bash
# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Run

Run commands from the repository root.

```bash
python algorithms/q_learning.py
python algorithms/sarsa.py
python visualization/compare.py
python visualization/heatmap.py
python visualization/policy_visualization.py
python visualization/stability_plot.py
python visualization/trajectory_animation.py
```

The training functions use a fixed random seed by default so the results can be reproduced. The stability script repeats training with different seeds and plots the mean learning curves; it does not use generated sample rewards.

## Notes

This is a small deterministic tabular environment, so results should not be generalized to large or stochastic environments. The comparison depends on the reward design, exploration rate, and other hyperparameters. The visualizations are intended to help inspect the learned values and policy.

## What I Practiced

- Implementing tabular reinforcement learning updates
- Understanding on-policy and off-policy learning
- Handling terminal states correctly
- Comparing learning curves across repeated runs
