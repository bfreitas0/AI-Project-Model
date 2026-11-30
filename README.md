# Learning to navigate a hazardous gridworld

This project tests how exploration during training affects two reinforcement learning algorithms, Q-learning and SARSA, on 10×10 grids. A random-action agent provides a baseline in the main demonstration. Each agent starts at (0, 0) and can move one cell in four directions. Reaching the goal earns +100 and entering a hazard earns −100. Both end the episode. An ordinary move costs 1 reward point and a blocked move costs 10. After 200 moves the episode times out.

## Project structure

| File | Purpose |
|---|---|
| `visualization.py` | Generates playable grids, applies movement and reward rules, and displays the environment. |
| `agent.py`, `training.py` | Select actions and update a table of action values over successive episodes. |
| `main.py` | Trains both agents and evaluates them alongside the random baseline. |
| `maps.py`, `exploration_experiment.py` | Define the benchmarks and compare exploration rates across training seeds. |
| `learning_curve.py`, `route_plot.py` | Plot training rewards and evaluation paths. |
| `test_agent.py` | Checks Q-learning and SARSA updates against numerical examples. |

## Run the project

From the repository folder, create a Python environment and install the two dependencies. These versions were tested with Python 3.10.7 on macOS.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.2.6 matplotlib==3.10.9
python test_agent.py
python main.py
```

The test checks both update rules, including terminal transitions. The main program generates its demonstration grid with `Environment(seed=0)`. The exploration experiment uses two fixed benchmark grids to compare agents on identical layouts. The main program prints the map and a comparison of random actions, Q-learning and SARSA. It saves **learning_curve.png** (training rewards) and **routes.png** (one example test route per trained agent). The table reports goals, hazards, timeouts, mean episode reward, and mean steps among successful attempts.

## Reproduce the exploration experiment

```sh
python exploration_experiment.py easy
python exploration_experiment.py hard
```

Both scripts default to 5,000 training episodes. For a shorter run, use `python main.py 100` or `python exploration_experiment.py 100 hard`.

Each command tests training exploration rates 0.05, 0.10, 0.30 and 0.50. To select a subset, append the rates after the map name. Rerunning replaces the three output files for that map. Use at least 100 episodes for the 100-episode smoothing window.

Both benchmark layouts are defined in `maps.py`. On the fixed hard map, eight adjacent hazards lie between the start and goal on row zero. An 11-move route runs along the edge of the hazards. A longer route gives the agent more room to explore without stepping into a hazard.

For each map, algorithm and rate, we train a fresh agent for 5,000 episodes with each of three seeds (0, 1, 2). Learning rate is 0.1 and discount is 0.95. The state includes row, column and moves remaining. Q-learning updates using the highest next-action score. SARSA uses the score of the next action actually selected during training.

Evaluation freezes the learned scores and sets exploration to zero. We run 50 attempts per trained agent. Tied best actions are still broken randomly. Each setting therefore has **three independently trained agents and 150 test attempts**.

| Output for each map | How to read it |
|---|---|
| exploration_results_easy.csv / exploration_results_hard.csv | One row per algorithm, rate and training seed. Goals + hazards + timeouts should equal 50. Mean reward includes failures. |
| exploration_curve_easy.png / exploration_curve_hard.png | Average training reward across the three seeds, smoothed over the last 100 episodes. |
| exploration_routes_easy.png / exploration_routes_hard.png | First evaluation episode from seed 0 for each setting. Repeated visits can overlap on the drawing. |

## Measured evaluation results

Each cell shows goals out of 150 attempts and average reward across those attempts. Epsilon applies during training only.

| Training epsilon | Easy Q-learning | Easy SARSA | Hard Q-learning | Hard SARSA |
|---|---|---|---|---|
| 0.05 | 150/150, 88.3 | 150/150, 85.7 | 150/150, 87.3 | 150/150, 82.7 |
| 0.1 | 150/150, 89.0 | 150/150, 85.7 | 150/150, 87.3 | 150/150, 83.3 |
| 0.3 | 150/150, 90.3 | 150/150, 82.3 | 150/150, 88.0 | 127/150, 0.9 |
| 0.5 | 150/150, 88.3 | 150/150, 69.7 | 64/150, -111.6 | 17/150, -191.0 |

At 0.30 on the hard map, SARSA recorded 50, 50 and 27 goals across the three training seeds. All 23 failures came from one trained policy. At 0.50 both algorithms lost reliability on this map. These findings describe two layouts and three training seeds per setting.
