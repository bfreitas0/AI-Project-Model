import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as colors
from collections import deque


def isReachable(grid, start, goal):
    # BFS: can the agent get from start to goal without touching a
    # wall or a hazard? (Hazards end the episode, so a safe path must avoid them.)
    queue, seen = deque([start]), {start}
    rows, cols = grid.shape

    while queue:
        r, c = queue.popleft()

        if (r, c) == goal:
            return True

        for dr, dc in [(1, 0), (-1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc

            if (0 <= nr < rows and 0 <= nc < cols
                    and (nr, nc) not in seen
                    and grid[nr, nc] in (0, 3)):
                seen.add((nr, nc))
                queue.append((nr, nc))

    return False


def createGrid(seed=None):

    rng = np.random.default_rng(seed)

    # Every cell except the starting position
    freeCells = [(r, c) for r in range(10) for c in range(10) if (r, c) != (0, 0)]

    while True:

        grid = np.zeros((10, 10), dtype=int)

        # Pick 10 walls + 8 hazards + 1 goal, all distinct cells
        picks = rng.choice(len(freeCells), size=10 + 8 + 1, replace=False)
        cells = [freeCells[i] for i in picks]

        # Place walls
        for cell in cells[:10]:
            grid[cell] = 1

        # Place hazards
        for cell in cells[10:18]:
            grid[cell] = 2

        # Place goal
        goal = cells[18]
        grid[goal] = 3

        # Only accept grids that have a safe path from start to goal
        if isReachable(grid, (0, 0), goal):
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


def getReward(position, previousPosition, grid):

    row, col = position

    # Agent did not move (bumped into a wall or the edge)
    if position == previousPosition:
        return -10

    # Identify the tile
    tile = grid[row, col]

    if tile == 2:
        return -100

    elif tile == 3:
        return 100

    else:
        return -1


def isEpisodeDone(position, grid, steps):

    row, col = position

    # Reached the goal
    if grid[row, col] == 3:
        return True

    # Entered a hazard
    if grid[row, col] == 2:
        return True

    # Maximum number of steps reached
    if steps >= 200:
        return True

    return False

class Environment:

    def __init__(self, seed=None):
        self.grid = createGrid(seed)   # created once; pass a seed to reproduce a layout
        self.agentPosition = (0, 0)
        self.steps = 0
        self.done = False

    def reset(self):
        self.agentPosition = (0, 0)
        self.steps = 0
        self.done = False

        return self.agentPosition

    def step(self, action):

        if self.done:
            raise RuntimeError("Episode is finished. Call reset() first.")

        previousPosition = self.agentPosition

        self.agentPosition = moveAgent(
            self.agentPosition,
            action,
            self.grid
        )

        self.steps += 1

        reward = getReward(
            self.agentPosition,
            previousPosition,
            self.grid
        )

        self.done = isEpisodeDone(
            self.agentPosition,
            self.grid,
            self.steps
        )

        return self.agentPosition, reward, self.done

def main():

    env = Environment()

    state = env.reset()

    print("Starting position:", state)

    showGrid(env.grid, state)

    action = 3

    nextState, reward, done = env.step(action)

    print("Next position:", nextState)
    print("Reward:", reward)
    print("Episode finished:", done)

    showGrid(env.grid, nextState)


if __name__ == "__main__":
    main()