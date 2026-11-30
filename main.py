import sys

import numpy as np

from agent import Agent
from training import train
from visualization import Environment, showGrid
from learning_curve import plot_learning_curves
from route_plot import plot_routes

EPISODE_LIMIT = 200
TEST_ATTEMPTS = 50


def run_test_episode(env, choose_action):
    position = env.reset()
    path = [position]
    total_reward = 0
    done = False

    while not done:
        state = (*position, EPISODE_LIMIT - env.steps)
        position, reward, done = env.step(choose_action(state))
        path.append(position)
        total_reward += reward

    tile = env.grid[position]
    if tile == 3:
        outcome = "goal"
    elif tile == 2:
        outcome = "hazard"
    else:
        outcome = "timeout"

    return outcome, total_reward, env.steps, path


def evaluate(env, name, choose_action):
    results = [run_test_episode(env, choose_action) for _ in range(TEST_ATTEMPTS)]
    outcomes = [outcome for outcome, _, _, _ in results]
    success_steps = [steps for outcome, _, steps, _ in results if outcome == "goal"]
    mean_steps = f"{np.mean(success_steps):.1f}" if success_steps else "N/A"

    print(f"{name:<12}"
          f"{outcomes.count('goal'):>3}/{TEST_ATTEMPTS}   "
          f"{outcomes.count('hazard'):>6}   "
          f"{outcomes.count('timeout'):>7}   "
          f"{np.mean([reward for _, reward, _, _ in results]):>10.1f}   "
          f"{mean_steps:>10}")


def main():
    episodes = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] != "--show" else 5000
    env = Environment(seed=0)
    np.random.seed(0)
    print("Grid (0 empty, 1 wall, 2 hazard, 3 goal; row 0 is printed first):")
    print(env.grid)

    agents = {}
    histories = {}
    for algorithm in ("q_learning", "sarsa"):
        agent = Agent()
        rewards = train(env, agent, algorithm, episodes)
        histories[algorithm] = rewards
        print(f"Trained {algorithm} for {episodes} episodes; "
              f"mean reward over last 100: {np.mean(rewards[-100:]):.1f}")
        agent.epsilon = 0
        agents[algorithm] = agent

    print()
    print(f"{'Method':<12}{'Goal':>6}   {'Hazard':>6}   {'Timeout':>7}   "
          f"{'Avg reward':>10}   {'Avg steps':>10}")
    evaluate(env, "Random", lambda state: np.random.randint(4))
    for algorithm, agent in agents.items():
        evaluate(env, algorithm, agent.choose_action)

    plot_learning_curves(histories)
    print("Saved training graph to learning_curve.png")

    routes = {}
    for algorithm, agent in agents.items():
        outcome, total_reward, _, path = run_test_episode(env, agent.choose_action)
        routes[algorithm] = (path, outcome, total_reward)
    plot_routes(env.grid, routes)
    print("Saved route picture to routes.png")

    if "--show" in sys.argv:
        showGrid(env.grid, (0, 0))


if __name__ == "__main__":
    main()
