import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as colors

def createGrid():

    grid = np.zeros((10, 10), dtype=int)

    grid[2, 3] = 1
    grid[3, 3] = 1
    grid[4, 3] = 1

    grid[4, 5] = 2
    grid[5, 7] = 2
    grid[2, 8] = 2

    grid[8, 8] = 3

    return grid

def showGrid(grid, agentPosition):

    cmap = colors.ListedColormap([
        '#202938',  # Empty space
        '#64748b',  # Wall
        '#ef4444',  # Hazard
        '#22c55e',  # Goal
        '#eab308'   # Starting position
    ])

    bounds = [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5]
    norm = colors.BoundaryNorm(bounds, cmap.N)

    fig, ax = plt.subplots(figsize=(8, 8))

    fig.patch.set_facecolor('#111827')
    ax.set_facecolor('#111827')

    ax.imshow(grid, cmap=cmap, norm=norm)
    ax.invert_yaxis()

    row, col = agentPosition
    ax.scatter(
        col, row,
        color='#38bdf8',
        s=250,
        marker='o',
        edgecolors='white',
        linewidths=2,
        zorder=5
    )
    rows, cols = grid.shape

    ax.set_xticks(np.arange(cols))
    ax.set_yticks(np.arange(rows))

    ax.set_xticklabels(np.arange(cols), color='white')
    ax.set_yticklabels(np.arange(rows), color='white')

    ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)

    ax.grid(which='minor', color='#475569', linewidth=1.5)
    ax.grid(which='major', visible=False)

    ax.tick_params(which='minor', bottom=False, left=False)

    ax.set_title(
        "HAZARDOUS WORLD",
        color='white',
        fontsize=18,
        fontweight='bold',
        pad=20
    )

    ax.set_xlabel("X Coordinate", color='white', fontsize=11)
    ax.set_ylabel("Y Coordinate", color='white', fontsize=11)

    for spine in ax.spines.values():
        spine.set_color('#64748b')
        spine.set_linewidth(2)

    plt.tight_layout()
    plt.show()

def moveAgent(position, action, grid):

    row, col = position

    if action == 0:
        row += 1

    elif action == 1:
        row -= 1

    elif action == 2:
        col -= 1

    elif action == 3:
        col += 1

    if row < 0 or row >= grid.shape[0]:
        return position

    if col < 0 or col >= grid.shape[1]:
        return position

    if grid[row, col] == 1:
        return position

    return (row, col)

def main():

    grid = createGrid()

    agent_position = (0, 4)

    showGrid(grid, agent_position)


if __name__ == "__main__":
    main()