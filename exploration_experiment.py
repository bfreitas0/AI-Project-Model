import csv
import sys

import matplotlib.pyplot as plt
import numpy as np

from agent import Agent
from main import TEST_ATTEMPTS, run_test_episode
from maps import EASY_MAP, HARD_MAP
from route_plot import plot_route_grid, route_title
from training import train
from visualization import Environment

DEFAULT_EPSILONS = [0.05, 0.1, 0.3, 0.5]
SEEDS = [0, 1, 2]
ALGORITHMS = [("q_learning", "Q-learning"), ("sarsa", "SARSA")]
WINDOW = 100


def main():
    args = sys.argv[1:]
    episodes = 5000
    if args and args[0] not in ("easy", "hard"):
        episodes = int(args.pop(0))
    map_name = args.pop(0) if args else "easy"
    epsilons = [float(value) for value in args] or DEFAULT_EPSILONS

    np.random.seed(0)
    env = Environment()
    if map_name == "hard":
        env.grid = HARD_MAP.copy()
    elif map_name == "easy":
        env.grid = EASY_MAP.copy()
    else:
        raise ValueError("Choose 'easy' or 'hard'")

    csv_name = f"exploration_results_{map_name}.csv"
    graph_name = f"exploration_curve_{map_name}.png"
    routes_name = f"exploration_routes_{map_name}.png"

    rows = []
    histories = {}
    routes = {}

    for algorithm, _ in ALGORITHMS:
        for epsilon in epsilons:
            histories[algorithm, epsilon] = []

            for seed in SEEDS:
                np.random.seed(seed)
                agent = Agent(epsilon=epsilon)
                rewards = train(env, agent, algorithm, episodes)
                histories[algorithm, epsilon].append(rewards)

                agent.epsilon = 0
                results = [run_test_episode(env, agent.choose_action)
                           for _ in range(TEST_ATTEMPTS)]
                outcomes = [outcome for outcome, _, _, _ in results]

                if seed == SEEDS[0]:
                    outcome, total_reward, _, path = results[0]
                    routes[algorithm, epsilon] = (path, outcome, total_reward)

                rows.append({
                    "algorithm": algorithm,
                    "epsilon": epsilon,
                    "seed": seed,
                    "episodes": episodes,
                    "goals": outcomes.count("goal"),
                    "hazards": outcomes.count("hazard"),
                    "timeouts": outcomes.count("timeout"),
                    "mean_reward": np.mean([reward for _, reward, _, _ in results]),
                })

    with open(csv_name, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    attempts = TEST_ATTEMPTS * len(SEEDS)
    print(f"Map: {map_name}, {episodes} training episodes, seeds {SEEDS}, "
          f"{TEST_ATTEMPTS} test attempts per seed\n")
    print(f"{'Method':<12}{'Epsilon':>8}{'Success':>10}{'Hazard':>9}"
          f"{'Timeout':>9}{'Avg reward':>12}")
    for algorithm, label in ALGORITHMS:
        for epsilon in epsilons:
            group = [row for row in rows
                     if row["algorithm"] == algorithm and row["epsilon"] == epsilon]
            goals = sum(row["goals"] for row in group)
            hazards = sum(row["hazards"] for row in group)
            timeouts = sum(row["timeouts"] for row in group)
            reward = np.mean([row["mean_reward"] for row in group])
            print(f"{label:<12}{epsilon:>8}{goals / attempts:>10.0%}"
                  f"{hazards / attempts:>9.0%}{timeouts / attempts:>9.0%}"
                  f"{reward:>12.1f}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    weights = np.ones(WINDOW) / WINDOW
    for ax, (algorithm, label) in zip(axes, ALGORITHMS):
        for epsilon in epsilons:
            mean_rewards = np.mean(histories[algorithm, epsilon], axis=0)
            averages = np.convolve(mean_rewards, weights, mode="valid")
            ax.plot(np.arange(WINDOW, episodes + 1), averages,
                    label=f"epsilon = {epsilon}")
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.set_title(label)
        ax.set_xlabel("Training episode")
        ax.legend()
    axes[0].set_ylabel(f"Average reward over the last {WINDOW} episodes\n"
                       f"(mean of {len(SEEDS)} seeds)")
    fig.tight_layout()
    fig.savefig(graph_name, dpi=200)
    plt.close(fig)

    panels = []
    for epsilon in epsilons:
        panel_row = []
        for algorithm, label in ALGORITHMS:
            path, outcome, total_reward = routes[algorithm, epsilon]
            title = route_title(f"{label}, epsilon {epsilon}",
                                path, outcome, total_reward)
            panel_row.append((title, path))
        panels.append(panel_row)
    plot_route_grid(env.grid, panels, routes_name)

    print(f"\nSaved {csv_name}, {graph_name}, and {routes_name}")


if __name__ == "__main__":
    main()
