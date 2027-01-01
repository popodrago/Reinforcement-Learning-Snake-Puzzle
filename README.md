<div align="center">

# Reinforcement Learning & Robot Simulation

**Sequential Decision-Making · Q-Learning · Imitation Learning · Robot Navigation**

Experiments in learning policies that navigate environments, make decisions and complete multi-step tasks.

[Explore projects](#projects) · [Getting started](#getting-started)

<p>
  <img src="https://img.shields.io/badge/Python-000000?style=for-the-badge&logo=python&logoColor=00FFFF" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-000000?style=for-the-badge&logo=pytorch&logoColor=00FFFF" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/NumPy-000000?style=for-the-badge&logo=numpy&logoColor=00FFFF" alt="NumPy"/>
</p>

</div>

## Overview

This repository explores two approaches to sequential decision-making: learning from interaction and rewards, and learning to imitate expert demonstrations.

I use grid-based simulations to study how agents represent their environment, choose actions, navigate obstacles and complete tasks. The experiments also provide a foundation for exploring autonomous robot behavior.

## Projects

| Project | Learning approach | Documented outcome |
| --- | --- | --- |
| [Robot Delivery Academy](#robot-delivery-academy) | Behavioral cloning with a CNN, vector features and action-history embeddings | **97% validation episode success** |
| [Snake Puzzle — Grid Navigation](#snake-puzzle-grid-navigation) | Tabular Q-learning with epsilon-greedy exploration | Learned route to the goal |

---

### Robot Delivery Academy

**IOAI 2026 preparatory task · Imitation learning**

A simulated delivery robot must navigate an 8 × 8 city grid, avoid obstacles, pick up a package at one depot and deliver it to another. Layouts and starting conditions vary between scenarios.

The supplied expert trajectories and simulator provide the training and evaluation environment. This notebook explores a learned action policy that combines spatial observations, vector features and recent actions rather than relying exclusively on a flattened-grid MLP.

<table>
<tr>
<td align="center" width="50%">
<a href="assets/notebook-outputs/robot-expert-demonstration.gif"><img src="assets/notebook-outputs/robot-expert-demonstration.gif" width="100%" alt="Animated expert demonstration of the delivery robot"/></a>
</td>
<td align="center" width="50%">
<a href="assets/notebook-outputs/robot-learned-policy-rollout.gif"><img src="assets/notebook-outputs/robot-learned-policy-rollout.gif" width="100%" alt="Animated rollout of the trained policy completing a validation delivery"/></a>
</td>
</tr>
<tr>
<td align="center"><strong>Expert demonstration</strong><br/>Training trajectory</td>
<td align="center"><strong>Learned policy</strong><br/>Successful validation episode in 18 steps</td>
</tr>
</table>

These animations are original outputs from the notebook. They show different scenarios, not a matched performance comparison.

#### Dataset and observations

| Dataset component | Size |
| --- | ---: |
| Expert training demonstrations | 400 |
| Training state-action examples | 5,327 |
| Validation scenarios | 200 |
| Test scenarios | 1,600 |

The policy receives a six-channel 8 × 8 grid, a 13-dimensional observation vector and the previous six actions. It predicts one of six actions: move north, south, east or west, pick up the package, or drop it off.

#### Model architecture

```mermaid
flowchart TD
    A["Grid observation: 6 × 8 × 8"] --> B["3 convolutional layers + grid embedding"]
    C["13-dimensional vector"] --> D["Vector MLP embedding"]
    E["Previous 6 actions"] --> F["Action embedding + flatten"]
    B --> G["Concatenate features"]
    D --> G
    F --> G
    G --> H["GRU layer (one timestep)"]
    H --> I["6 action logits"]
    I --> J["Action mask + oscillation penalty"]
    J --> K["Selected valid action"]
```

**Implementation highlights**

- CNN layers encode the spatial structure of the grid.
- Vector and action-history embeddings represent additional context.
- A GRU layer processes the combined features at one timestep; the notebook supplies explicit recent-action history rather than maintaining a recurrent hidden state across the episode.
- Action masking removes invalid choices during training and inference.
- A logit penalty discourages repeated opposite-direction movement patterns.
- Supervised behavioral cloning uses expert actions and cross-entropy loss.

The model has 433,062 trainable parameters and the notebook records 30 training epochs.

#### Evaluation

<table>
<tr>
<td align="center" width="33%"><strong>97.0%</strong><br/>Validation episode success</td>
<td align="center" width="33%"><strong>98.0%</strong><br/>Training action accuracy</td>
<td align="center" width="33%"><strong>17.21</strong><br/>Mean episode steps</td>
</tr>
</table>

| Metric (200 validation episodes) | Random policy | Learned policy |
| --- | ---: | ---: |
| Episode success rate | 3.5% | **97.0%** |
| Average episode steps | 119.035 | **17.21** |
| Average invalid pickup/drop-off attempts | 39.055 | **0.0** |

The random policy samples uniformly from all six actions without action masking; the learned policy masks invalid actions. The comparison illustrates the complete policy behavior rather than isolating the effect of the architecture. The notebook labels the trained policy "MLP" in its evaluation printout, but the actual implemented model combines convolutions, embeddings and a GRU.

| Epoch | Training loss | Training action accuracy |
| ---: | ---: | ---: |
| 1 | 0.8612 | 74.8% |
| 5 | 0.2857 | 92.3% |
| 10 | 0.2086 | 94.4% |
| 20 | 0.1543 | 96.5% |
| 30 | 0.1091 | **98.0%** |

#### Failure analysis

Of the 200 validation scenarios, 194 were completed and 6 failed:

| Failure type | Episodes |
| --- | ---: |
| Timeout before pickup | 4 |
| Timeout after pickup | 2 |

Understanding the failed episodes is important: a model can predict individual actions correctly yet still fail to complete a multi-step task. Future improvements could focus on planning, generalization to new layouts and recovery from navigational loops.

**Learning approach:** behavioral cloning is supervised imitation learning, not reward-based reinforcement learning. These results come from the saved validation evaluation, not an independently verified test or competition ranking.

[View notebook](Robot%20Simulation.ipynb)

---

### Snake Puzzle: Grid Navigation

This notebook implements tabular Q-learning to navigate a 10 × 10 maze from a start cell to a goal while avoiding blocked cells and grid boundaries.

<div align="center">
  <a href="assets/notebook-outputs/q-learning-maze-path.png">
    <img src="assets/notebook-outputs/q-learning-maze-path.png" width="70%" alt="Maze visualization showing a learned path from the start to the goal"/>
  </a>
  <p><em>Saved visualization of the route extracted from the learned Q-table.</em></p>
</div>

#### Environment and training

| Setting | Value |
| --- | ---: |
| Training episodes | 5,000 |
| Learning rate (alpha) | 0.1 |
| Discount factor (gamma) | 0.9 |
| Initial exploration rate (epsilon) | 0.5 |
| Minimum exploration rate | 0.01 |
| Exploration decay per episode | 0.995 |

| Event | Reward |
| --- | ---: |
| Reach the goal | +50 |
| Hit an obstacle or boundary | -10 |
| Make a valid intermediate move | -1 |

The agent explores with an epsilon-greedy policy, updates state-action values using the Q-learning rule, and gradually reduces random exploration. The resulting path is extracted using Q-values, validity checks and a visited-state guard.

```mermaid
flowchart LR
    A["Observe state"] --> B["Select action"]
    B --> C["Transition + reward"]
    C --> D["Update Q-table"]
    D --> A
```

The saved figure shows a route that reaches the goal. It does not establish optimality or a measured success rate across repeated runs.

[View notebook](Reinforcement%20Learning%20With%20Snake%20Puzzle.ipynb) · [Open in Kaggle](https://www.kaggle.com/code/mugishapacifique/reinforcement-learning-snake-puzzle-game-rl?scriptVersionId=390193950)

---

## Getting Started

Open either notebook directly on GitHub or use the linked notebook environment. The maze task uses a predefined grid and NumPy; the robot delivery task requires the IOAI 2026 preparatory demonstration and scenario files.

**Main tools:** Python, NumPy, PyTorch, Matplotlib, Pillow and Kaggle.

## Next Steps

- Evaluate the Q-learning policy across repeated runs and plot reward history.
- Compare the learned robot policy against a random policy that also masks invalid actions.
- Explore recovery from timeouts, alternative planning methods and generalization to new layouts.
- Investigate reward-based reinforcement learning and imitation-learning approaches for more complex robot simulations.

## Results and Attribution

The robot simulator and original task materials are based on the official [IOAI 2026 preparatory notebook](https://github.com/IOAI-official/IOAI-2026/blob/main/Home%20Task/Home-Task-2.ipynb). The repository documents experiments with the supplied simulator and demonstrations, not the creation of the original task itself.

All figures, animations and scores are from saved notebook outputs rather than newly reproduced experiments. See the [figure sources](assets/notebook-outputs/README.md) for provenance.

---

<div align="center">
  <a href="https://github.com/popodrago">Mugisha Pacifique</a> · <a href="https://www.kaggle.com/mugishapacifique">Kaggle</a>
</div>
