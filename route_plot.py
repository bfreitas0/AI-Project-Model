import matplotlib.colors as colors
import matplotlib.pyplot as plt
import numpy as np


def draw_route(ax, grid, path, title):
    cmap = colors.ListedColormap(["#202938", "#64748b", "#ef4444", "#22c55e"])
    norm = colors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)
    goal_row, goal_col = np.argwhere(grid == 3)[0]
    rows = [row for row, _ in path]
    cols = [col for _, col in path]

    ax.imshow(grid, cmap=cmap, norm=norm)
    ax.invert_yaxis()
    ax.plot(cols, rows, color="#38bdf8", linewidth=3, marker="o", markersize=5)

    ax.text(cols[0], rows[0], "S", color="black", fontsize=14,
            fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="circle", facecolor="#eab308"))
    ax.text(goal_col, goal_row, "G", color="black", fontsize=14,
            fontweight="bold", ha="center", va="center")

    ax.set_xticks(np.arange(grid.shape[1]))
    ax.set_yticks(np.arange(grid.shape[0]))
    ax.set_xticks(np.arange(-0.5, grid.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, grid.shape[0], 1), minor=True)
    ax.grid(which="minor", color="#475569", linewidth=1)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    ax.set_title(title)


def route_title(label, path, outcome, total_reward):
    return f"{label}: {outcome}, {len(path) - 1} moves, reward {total_reward}"


def plot_routes(grid, routes):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    for ax, (method, label) in zip(axes, [("q_learning", "Q-learning"), ("sarsa", "SARSA")]):
        path, outcome, total_reward = routes[method]
        draw_route(ax, grid, path, route_title(label, path, outcome, total_reward))

    fig.tight_layout()
    fig.savefig("routes.png", dpi=200)
    plt.close(fig)


def plot_route_grid(grid, panels, filename):
    # panels is a list of rows; each row is a list of (title, path).
    fig, axes = plt.subplots(len(panels), len(panels[0]),
                             figsize=(6 * len(panels[0]), 6 * len(panels)),
                             squeeze=False)

    for axes_row, panel_row in zip(axes, panels):
        for ax, (title, path) in zip(axes_row, panel_row):
            draw_route(ax, grid, path, title)

    fig.tight_layout()
    fig.savefig(filename, dpi=200)
    plt.close(fig)
