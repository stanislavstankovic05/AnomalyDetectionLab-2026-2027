import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from data import Data
from plot import GRAPHICS

BLUE = "#2a6f97"
ORANGE = "#e07a1f"
GREY = "#c3c9d1"
data = Data()
x = data.standardize()[:, data.features.index("f07")]
n = len(x)
rng = np.random.default_rng(0)
gauss = rng.normal(size=n)
student = rng.standard_t(5, size=n)

fig, ax = plt.subplots(1, 3, figsize=(18, 5.4))
bins = np.linspace(-15, 15, 121)
for a in ax[:2]:
    a.hist(gauss, bins, color=BLUE, alpha=0.55, label="Gauss")
    a.hist(student, bins, color=ORANGE, alpha=0.55, label="Student-t (5 degrees of freedom)")
    a.set_xlabel("distance from the center")
    a.legend(loc="upper right", fontsize=9)
ax[0].set_xlim(-6, 6)
ax[0].set_ylabel("number of points")
ax[0].set_title("1. Normal scale: they look almost the same")
ax[1].set_yscale("log")
ax[1].set_ylim(0.7, 2e5)
ax[1].set_ylabel("number of points (log scale)")
ax[1].set_title("2. Log scale: Student-t has far-out points,\nGauss stops at about 4-5")

bins = np.linspace(-15, 15, 121)
width = bins[1] - bins[0]
grid = np.linspace(-15, 15, 600)
v, loc, scale = stats.t.fit(x)
ax[2].hist(x, bins, color=GREY, label="real data (f07)")
ax[2].plot(grid, n * width * stats.norm.pdf(grid, x.mean(), x.std()), color=BLUE, lw=2.5, label="best Gauss")
ax[2].plot(grid, n * width * stats.t.pdf(grid, v, loc, scale), color=ORANGE, lw=2.5,
           label=f"best Student-t ({v:.1f} degrees of freedom)")
ax[2].set_yscale("log")
ax[2].set_ylim(0.7, 2e5)
ax[2].set_xlabel("f07 (z-score)")
ax[2].set_ylabel("number of rows (log scale)")
ax[2].set_title("3. Our data, feature f07")
ax[2].legend(loc="upper right", fontsize=9)
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
GRAPHICS.mkdir(parents=True, exist_ok=True)
fig.savefig(GRAPHICS / "student_t_example.png", dpi=110)
print(f"dof {v:.2f}; beyond 5 from center: gauss {(abs(gauss) > 5).sum()}, student {(abs(student) > 5).sum()}, f07 {(abs(x) > 5).sum()};",
      f"expected for f07: gauss {n * 2 * stats.norm.sf(5):.2f}, student {n * (stats.t.sf(5, v, loc, scale) + stats.t.cdf(-5, v, loc, scale)):.0f}")
