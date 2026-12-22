import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm
from sklearn.mixture import GaussianMixture

from data import Data
from plot import GRAPHICS

BLUE = "#257de0"
ORANGE = "#f47230"
GREY = "#b8b8b8"
INK = "#191919"
INK2 = "#666666"

data_whitened = Data().whiten_features()
gmm = GaussianMixture(25, random_state=0).fit(data_whitened)
w = gmm.weights_
mu = gmm.means_
tiny = np.argmin(w)

u = mu[tiny] / np.linalg.norm(mu[tiny])
x = data_whitened @ u
rest = data_whitened - np.outer(x, u)
v = np.linalg.eigh(np.cov(rest, rowvar=False))[1][:, -1]
y = data_whitened @ v
stripe = x > 4

fig, ax = plt.subplots(2, 2, figsize=(16, 11))

a = ax[0, 0]
sample = np.random.default_rng(0).choice(np.where(~stripe)[0], 40000, replace=False)
a.scatter(x[sample], y[sample], s=2, color=GREY, alpha=0.4, linewidths=0, label="normal points (40k sample)")
a.scatter(x[stripe], y[stripe], s=10, color=ORANGE, linewidths=0, label=f"beyond 4 on this axis ({stripe.sum()} points)")
normal = np.arange(len(w)) != tiny
a.scatter(mu[normal] @ u, mu[normal] @ v, s=w[normal] * 6000, facecolor="none", edgecolor=BLUE, linewidth=2,
          label="normal blob centers (size = share)")
a.scatter(mu[tiny] @ u, mu[tiny] @ v, s=120, marker="X", color=INK, label=f"tiny blob center ({w[tiny]:.2%})")
a.axvline(4, color=INK2, ls="--", lw=1)
a.set_xlabel("direction of the tiny blob")
a.set_ylabel("main direction of the rest")
a.set_title("1. The data in 2D: blobs sit in the center, the anomalies form a long stripe")
a.legend(loc="upper right", fontsize=9, markerscale=0.6)

a = ax[0, 1]
edges = np.arange(-6, 46, 1.0)
h, _ = np.histogram(x, edges)
centers = edges[:-1] + 0.5
a.bar(centers, np.where(h > 0, h, np.nan), width=0.9, color=np.where(centers > 4, ORANGE, BLUE))
gauss = len(x) * (norm.cdf(edges[1:], x.mean(), x.std()) - norm.cdf(edges[:-1], x.mean(), x.std()))
ok = gauss > 0.05
a.plot(centers[ok], gauss[ok], color=INK, ls="--", lw=2, label="what a Gauss bell would give")
a.set_yscale("log")
a.set_xlabel("position along the tiny-blob direction")
a.set_ylabel("points per unit (log scale)")
a.set_title(f"2. Along this direction: the cloud ends at ~4, then a flat stripe up to ~40\n"
            f"({stripe.sum()} points beyond 4; a Gauss bell would leave ~{len(x) * norm.sf(4, x.mean(), x.std()):.0f})")
a.legend(loc="upper right")

a = ax[1, 0]
r = np.linalg.norm(data_whitened, axis=1)
edges = np.arange(0, 61, 1.0)
h, _ = np.histogram(r, edges)
centers = edges[:-1] + 0.5
a.bar(centers, np.where(h > 0, h, np.nan), width=0.9, color=BLUE)
fit = (centers >= 10) & (centers <= 20)
slope, inter = np.polyfit(centers[fit], np.log(h[fit]), 1)
line = np.arange(8, 61)
a.plot(line, np.exp(inter + slope * line), color=ORANGE, lw=2.5,
       label=f"exponential fit on 10-20: N(r) ∝ e^({slope:.2f}·r), halves every {np.log(2) / -slope:.1f} units")
a.set_yscale("log")
a.set_xlabel("distance from the center")
a.set_ylabel("points per unit (log scale)")
a.set_title("3. All directions: the cloud thins out exponentially;\nbeyond ~20 there are more points than the exponential predicts")
a.legend(loc="upper right")

a = ax[1, 1]
d = np.linalg.norm(mu, axis=1)
slope2, inter2 = np.polyfit(d[normal], np.log(w[normal]), 1)
a.scatter(d[normal], w[normal] * 100, s=60, color=BLUE, label="normal blobs")
a.scatter(d[tiny], w[tiny] * 100, s=120, marker="X", color=ORANGE, label="tiny blob (the anomaly group)")
line = np.linspace(0, 20, 100)
a.plot(line, np.exp(inter2 + slope2 * line) * 100, color=INK2, ls="--", lw=2,
       label=f"exponential fit on normal blobs: share ∝ e^({slope2:.2f}·d)")
a.set_yscale("log")
a.set_xlabel("distance of the blob center from the center")
a.set_ylabel("share of the points (%, log scale)")
a.set_title("4. Blobs get smaller the further out they are;\nthe tiny blob is far away, with no blobs in between")
a.legend(loc="upper right")

for a in ax.flat:
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
GRAPHICS.mkdir(parents=True, exist_ok=True)
fig.savefig(GRAPHICS / "tail_example.png", dpi=110)
print(f"tiny blob {w[tiny]:.3%} at distance {d[tiny]:.1f}; beyond 4: {stripe.sum()}; radial slope {slope:.3f}; blob slope {slope2:.3f}")
