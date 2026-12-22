from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from model import Model
from plot import GRAPHICS, scatter_zones


class Mahalanobis(Model):

    def __init__(self, data, k):
        super().__init__(data)
        self.k = k

    @property
    def name(self):
        return f"pca{self.k}d"

    def predict(self):
        data_projected, _ = self.data.pca(self.k)
        z_score = data_projected / data_projected.std(axis=0)
        return np.sqrt(np.sum(z_score ** 2, axis=1))

    def scale(self, raw):
        return raw / raw.max()

    def plot(self, folder=GRAPHICS, step=1, threshold=4, upper=None):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        data_projected, explained = self.data.pca(self.k)
        distance = self.predict()

        fig = plt.figure(figsize=(8, 6))
        if self.k == 3:
            ax = fig.add_subplot(projection="3d")
        else:
            ax = fig.add_subplot()
        scatter_zones(fig, ax, data_projected, step, r=distance, label="distance from center (std)", unit="σ",
                      cmap="YlOrRd")
        anomalies = distance >= threshold
        band = f">= {threshold}σ"
        if upper is not None:
            anomalies &= distance < upper
            band = f"{threshold}-{upper}σ"
        ax.scatter(*data_projected[anomalies].T, marker="x", c="black", s=25, linewidths=1, label=f"anomaly ({band})")
        ax.legend(loc="upper left")
        ax.set_xlabel(f"PC1 ({explained[0]:.1%})")
        ax.set_ylabel(f"PC2 ({explained[1]:.1%})")
        if self.k == 3:
            ax.set_zlabel(f"PC3 ({explained[2]:.1%})")
        ax.set_title(f"PCA {self.k}D colored by Mahalanobis distance")
        suffix = "" if upper is None else f"_{threshold}-{upper}"
        fig.savefig(folder / f"pca_{self.k}d_mahalanobis{suffix}.png", dpi=120)
        plt.close(fig)
        return anomalies.mean()
