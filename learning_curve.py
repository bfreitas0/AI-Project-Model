import matplotlib.pyplot as plt
import numpy as np


def plot_learning_curves(histories):
    fig, ax = plt.subplots(figsize=(9, 5))

    for method, label in [("q_learning", "Q-learning"), ("sarsa", "SARSA")]:
        rewards = histories[method]
        window = 100 if len(rewards) >= 100 else 1
        weights = np.ones(window) / window

        averages = np.convolve(rewards, weights, mode="valid")
        episodes = np.arange(window, len(rewards) + 1)
        ax.plot(episodes, averages, label=label)

    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_title("Q-learning and SARSA on the same grid")
    ax.set_xlabel("Training episode")
    ax.set_ylabel(
        "Average reward over the last 100 episodes"
        if len(histories["q_learning"]) >= 100
        else "Reward per episode"
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig("learning_curve.png", dpi=200)
    plt.close(fig)