from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

from data import Data

GRAPHICS = Path(__file__).parent.parent / "output" / "graphics"


def scatter_zones(fig, ax, data_points, step, r=None, label="distance from center", unit="", cmap="turbo"):
    if r is None:
        r = np.linalg.norm(data_points, axis=1)
    zone = (r // step).astype(int)
    n_zones = zone.max() + 1
    order = np.argsort(r)
    if cmap == "turbo":
        cmap = plt.get_cmap("turbo", n_zones)
    else:
        cmap = ListedColormap(plt.get_cmap(cmap)(np.linspace(0.25, 1, n_zones)))
    if cmap.name == "turbo":
        alpha = 0.3
    else:
        alpha = 0.6
    sc = ax.scatter(*data_points[order].T, c=zone[order], cmap=cmap, vmin=-0.5, vmax=n_zones - 0.5, s=1, alpha=alpha)
    cb = fig.colorbar(sc, ax=ax, ticks=range(n_zones), shrink=0.7)
    cb.ax.set_yticklabels([f"{i * step}-{(i + 1) * step}{unit}" for i in range(n_zones)])
    cb.set_label(label)


def save_correlation_matrix(data, folder=GRAPHICS):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    C = data.correlation_matrix()
    pd.DataFrame(C, index=data.features, columns=data.features).to_csv(folder / "correlation.csv")

    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(C, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(data.features)), data.features, rotation=90, fontsize=7)
    ax.set_yticks(range(len(data.features)), data.features, fontsize=7)
    fig.colorbar(im)
    ax.set_title("Correlation matrix")
    fig.tight_layout()
    fig.savefig(folder / "correlation.png", dpi=120)
    plt.close(fig)


def plot_pca(data, k, folder=GRAPHICS, step=2):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    data_projected, explained = data.pca(k)

    fig = plt.figure(figsize=(8, 6))
    if k == 3:
        ax = fig.add_subplot(projection="3d")
    else:
        ax = fig.add_subplot()
    if k == 1:
        ax.hist(data_projected[:, 0], bins=200)
        ax.set_ylabel("count")
    else:
        scatter_zones(fig, ax, data_projected, step)
        ax.set_ylabel(f"PC2 ({explained[1]:.1%})")
    ax.set_xlabel(f"PC1 ({explained[0]:.1%})")
    if k == 3:
        ax.set_zlabel(f"PC3 ({explained[2]:.1%})")
    ax.set_title(f"PCA {k}D: {explained.sum():.1%} of variance")
    fig.savefig(folder / f"pca_{k}d.png", dpi=120)
    plt.close(fig)


def plot_pca_angles(data, folder=GRAPHICS, step=2):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    data_projected, explained = data.pca(3)
    views = [(20, 0), (20, 60), (20, 120), (20, 180), (60, 45), (-40, 45), (0, 0), (0, 90), (90, 0)]

    fig = plt.figure(figsize=(15, 15))
    for i, (elev, azim) in enumerate(views):
        ax = fig.add_subplot(3, 3, i + 1, projection="3d")
        scatter_zones(fig, ax, data_projected, step)
        ax.view_init(elev=elev, azim=azim)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_zlabel("PC3")
        ax.set_title(f"vertical angle {elev}°, horizontal angle {azim}°", pad=22)
    fig.suptitle(f"PCA 3D: {explained.sum():.1%} of variance")
    fig.tight_layout()
    fig.savefig(folder / "pca_3d_angles.png", dpi=100)
    plt.close(fig)


def plot_distributions(data, bins=100):
    data_standardized = data.standardize()
    n = data_standardized.shape[1]
    cols = 7
    rows = int(np.ceil(n / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.2 * rows))
    for i, ax in enumerate(axes.flat):
        if i < n:
            ax.hist(data_standardized[:, i], bins=bins)
            ax.set_title(data.features[i], fontsize=9)
            ax.tick_params(labelsize=7)
        else:
            ax.axis("off")
    fig.tight_layout()
    plt.show()


def save_distributions(data, folder="distributions", bins=100):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    data_standardized = data.standardize()

    for i, name in enumerate(data.features):
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(data_standardized[:, i], bins=bins)
        ax.set_title(f"{name} (z-score)")
        fig.savefig(folder / f"{name}.png", dpi=100)
        plt.close(fig)


if __name__ == "__main__":
    d = Data()
    save_correlation_matrix(d)
    for k in (1, 2, 3):
        plot_pca(d, k)
    plot_pca_angles(d)
