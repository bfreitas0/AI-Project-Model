import numpy as np
import pandas as pd
import sys
from scipy.stats import norm
import matplotlib.pyplot as plt
import matplotlib.colors as colors

def showGrid(grid):
    cmap = colors.ListedColormap(
        ['whitesmoke', 'gray', 'red', 'green', 'gold']
    )

    bounds = [0, 1, 2, 3, 4, 5]
    norm = colors.BoundaryNorm(bounds, cmap.N)

    fig, ax = plt.subplots()

    ax.imshow(grid, cmap=cmap, norm=norm)

    rows, cols = grid.shape

    ax.set_xticks(np.arange(cols))
    ax.set_yticks(np.arange(rows))

    ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)

    ax.grid(which='minor', color='black', linewidth=1)
    ax.grid(which='major', visible=False)

    ax.tick_params(which='minor', bottom=False, left=False)

    plt.show()


def main():
    grid = np.zeros((10, 10), dtype=int)

    showGrid(grid)


if __name__ == "__main__":
    main()
