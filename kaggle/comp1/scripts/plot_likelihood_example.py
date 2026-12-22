import matplotlib.pyplot as plt
import numpy as np

from plot import GRAPHICS

groups = {
    "N (normal, 99.8%)": {"center": np.array([0.0, 0.0]), "spread": 1.0, "share": 0.998},
    "T (tiny, 0.2%)": {"center": np.array([6.0, 0.0]), "spread": 0.5, "share": 0.002},
}
points = {"A": (0.5, 0), "C": (4.5, 0), "D": (6, 2), "B": (6.2, 0)}


def log_density(xy, group):
    d2 = ((xy - group["center"]) ** 2).sum(axis=-1)
    s2 = group["spread"] ** 2
    return np.log(group["share"]) - np.log(2 * np.pi * s2) - d2 / (2 * s2)


N, T = groups.values()
score = lambda xy: log_density(xy, T) - log_density(xy, N)

xs, ys = np.meshgrid(np.linspace(-3, 9, 400), np.linspace(-4, 4, 300))
grid = np.stack([xs, ys], axis=-1)

fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

ax = axes[0]
for (name, g), color in zip(groups.items(), ["tab:blue", "tab:orange"]):
    ax.contour(xs, ys, np.exp(log_density(grid, g)), levels=6, colors=color, linewidths=1)
    ax.plot(*g["center"], marker="+", color=color, markersize=14, label=name)
for name, p in points.items():
    ax.plot(*p, "ko")
    ax.annotate(name, p, textcoords="offset points", xytext=(6, 6), fontsize=13, weight="bold")
ax.set_title("The two groups (density contours)")
ax.set_aspect("equal")
ax.legend(loc="upper left")

ax = axes[1]
s = np.clip(score(grid), -30, 30)
im = ax.pcolormesh(xs, ys, s, cmap="RdBu_r", vmin=-30, vmax=30, shading="auto")
ax.contour(xs, ys, score(grid), levels=[0], colors="black", linewidths=1.5, linestyles="--")
for name, p in points.items():
    v = score(np.array(p, dtype=float))
    ax.plot(*p, "ko")
    ax.annotate(f"{name}: {v:+.1f}", p, textcoords="offset points", xytext=(6, 6), fontsize=12, weight="bold")
ax.set_title("Score = log density T - log density N   (dashed line: score 0, the border)")
ax.set_aspect("equal")
fig.colorbar(im, ax=ax, label="score (clipped to ±30)")

fig.tight_layout()
GRAPHICS.mkdir(parents=True, exist_ok=True)
fig.savefig(GRAPHICS / "likelihood_example.png", dpi=120)
print(f"saved {GRAPHICS / 'likelihood_example.png'}")
for name, p in points.items():
    print(f"{name} {p}: score {score(np.array(p, dtype=float)):+.1f}")
