Kapman RL — Reinforcement Learning with Stable-Baselines3

A reinforcement learning project that trains an agent to play **KDE Kapman** using **Gymnasium** and **Stable-Baselines3**.

The project connects the Kapman game environment to a custom RL interface and uses **Maskable PPO** to train an agent to navigate the maze, collect pellets, eat ghosts, and survive as long as possible.

## Overview

The goal of this project is to train an RL agent capable of completing Kapman's maze while learning the game's mechanics from visual/grid-based observations.

The agent must learn to:

- Navigate the maze
- Collect pellets
- Collect energizers
- Chase and eat vulnerable ghosts
- Avoid dangerous ghosts
- Manage its lives
- Complete the maze rather than simply maximizing short-term rewards

The environment is based on the KDE **Kapman** game, with a custom Gymnasium interface for reinforcement learning.

## Tech Stack

- **Python**
- **Gymnasium**
- **Stable-Baselines3**
- **Maskable PPO**
- **PyTorch**
- **OpenCV / image processing**
- **KDE Kapman**
- **C++ / Qt** for the underlying Kapman game environment

## Project Structure

```text
Kapman RL/
├── kapman/                 # Kapman environment / game integration
├── kapman.py               # Gymnasium environment
├── SB3.py                  # Stable-Baselines3 training
├── test.py                 # Testing / experimentation
├── .gitignore
└── README.md
```

Training logs and model checkpoints are intentionally excluded from the repository.

## Environment

The project exposes the Kapman game as a Gymnasium environment.

The agent receives a grid-based observation representing the current state of the maze. The observation contains information about the maze, pellets, ghosts, energizers, and the player's state.

Frame stacking is used to provide temporal information to the agent, allowing it to infer movement and changes in the environment across multiple observations.

### Action Masking

The environment uses action masking so that the agent can avoid selecting actions that are impossible from its current position.

This is particularly useful in a maze environment where movement options are constrained by walls.

The training setup uses:

```python
MaskablePPO("CnnPolicy", env)
```

from `sb3-contrib`.

## Reward Structure

The reward function is designed around the main objectives of Kapman.

| Event | Reward |
|---|---:|
| Pellet eaten | +1 |
| Energizer eaten | +2 |
| Ghost eaten | +10 |
| Death | -10 |
| Episode termination | -25 |
(might have changed these)

The reward structure is intended to encourage the agent to collect pellets while also rewarding higher-value objectives such as eating ghosts.

The environment also tracks metrics such as:

- Maximum pellets eaten during an episode
- Pellets remaining
- Maze completion
- Ghosts eaten
- Energizers eaten
- Deaths

## Algorithm

The main training algorithm is **Proximal Policy Optimization (PPO)** with action masking.

A convolutional policy is used because the agent receives spatial/grid-based observations.

The training configuration has been experimented with extensively, including parameters such as:

```text
Learning rate:      3e-4
n_steps:            2048
batch size:         256
n_epochs:           10
gamma:              0.99
GAE lambda:         0.95
clip range:         0.2
entropy coefficient: 0.03
value coefficient:  0.5
max gradient norm:  0.5
```

These parameters are experimental and may change as training progresses.

## Learning Objective

A major objective of the project is **maze completion**, rather than simply maximizing the number of pellets collected.

A naive policy can learn to collect most of the accessible pellets and then avoid dangerous situations until eventually losing its remaining life.

Therefore, the training process focuses on encouraging the agent to continue making useful decisions until the maze is completely cleared.

## Installation

Clone the repository:

```bash
git clone git@github.com:Im-bad-at-coding-bruhh/Kapman-RL-SB3.git
cd Kapman-RL-SB3
```

Create a Python virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the Python dependencies:

```bash
pip install gymnasium stable-baselines3 sb3-contrib torch numpy
```

Additional dependencies may be required depending on the Kapman environment and system configuration.

## Training

Run the training script:

```bash
python SB3.py
```

Training statistics can be monitored using TensorBoard if logging is enabled:

```bash
tensorboard --logdir kapman_tb_logs
```

## Evaluation

After training, a saved model can be loaded and evaluated using the environment.

The evaluation process is intended to measure:

- Average reward
- Pellets collected
- Pellets remaining
- Ghosts eaten
- Maze completions
- Survival / deaths

## Current Status

🚧 **Active research / experimentation**

The project is still being developed. Current work focuses on improving the agent's ability to transition from:

> "collect as many pellets as possible"

to:

> "complete the entire maze reliably."

Particular attention is being given to exploration, temporal credit assignment, reward shaping, PPO hyperparameters, and the agent's end-game behavior.

## Future Work

- Improve maze completion rate
- Reduce end-game corner-hiding behavior
- Improve exploration
- Experiment with reward shaping
- Experiment with eligibility traces / GAE settings
- Improve temporal observations
- Investigate headless training for faster simulation
- Optimize the Kapman ↔ Python communication loop
- Evaluate different CNN architectures
- Train for longer horizons
- Compare different PPO configurations

## Acknowledgements

This project is built around **KDE Kapman** and uses the game as the underlying environment for reinforcement learning experimentation.

The reinforcement learning implementation uses **Gymnasium**, **Stable-Baselines3**, and **sb3-contrib**.

## License

This repository contains reinforcement learning code and modifications built around the Kapman game environment. Refer to the original Kapman project for the licensing terms applicable to the underlying game.
