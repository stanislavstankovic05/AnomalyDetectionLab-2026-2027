import matplotlib.pyplot as plt
import numpy as np
from sklearn.mixture import GaussianMixture

from data import Data
from plot import GRAPHICS

GREY = "#b8b8b8"
ORANGE = "#f47230"
BLUE = "#257de0"
INK = "#191919"
D = 37
N = 234_385
rng = np.random.default_rng(0)


def normal_cloud(n):
    big = rng.random(n) < 0.71
    X = rng.normal(size=(n, D)) * np.where(big, 0.9, 1.2)[:, None]
    X[~big, 1] += 1.5
    stretched = rng.random(n) < 0.05
    X[stretched] *= 1 + rng.exponential(0.6, stretched.sum())[:, None]
    return X


def chain_of_blobs():
    parts = []
    for i, (where, count) in enumerate(zip([6, 10, 15, 21, 28, 36], [256, 128, 64, 32, 16, 8])):
        B = rng.normal(size=(count, D)) * (0.8 + 0.3 * i)
        B[:, 0] += where
        parts.append(B)
    return np.vstack(parts)


def flat_stripe():
    S = rng.normal(size=(520, D)) * 0.9
    S[:350, 0] = rng.uniform(5, 23, 350)
    S[350:490, 0] = rng.uniform(26, 36, 140)
    S[490:, 0] = rng.uniform(5, 40, 30)
    S[490:, 1:] *= 5
    return S


def real_data():
    data_whitened = Data().whiten_features()
    gmm = GaussianMixture(25, random_state=0).fit(data_whitened)
    u = gmm.means_[np.argmin(gmm.weights_)]
    u /= np.linalg.norm(u)
    rest = data_whitened - np.outer(data_whitened @ u, u)
    vecs = np.linalg.eigh(np.cov(rest, rowvar=False))[1]
    return np.column_stack([data_whitened @ u, data_whitened @ vecs[:, -1], data_whitened @ vecs[:, -2], np.linalg.norm(data_whitened, axis=1)])


rows = []
simulated = [
    ("SIMULATED - idea 1: a chain of smaller and smaller blobs", chain_of_blobs()),
    ("SIMULATED - idea 2: the cloud thins out + a separate flat stripe", flat_stripe()),
]
for title, tail in simulated:
    X = np.vstack([normal_cloud(N - len(tail)), tail])
    rows.append((title, np.column_stack([X[:, 0], X[:, 1], X[:, 2], np.linalg.norm(X, axis=1)])))
rows.append(("REAL DATA", real_data()))

fig = plt.figure(figsize=(18, 17))
for r, (title, P) in enumerate(rows):
    x, y, z, dist = P.T
    out = x > 4
    a = fig.add_subplot(3, 3, 3 * r + 1, projection="3d")
    keep = np.where(~out)[0]
    keep = rng.choice(keep, 30000, replace=False)
    a.scatter(x[keep], y[keep], z[keep], s=1, color=GREY, alpha=0.3)
    a.scatter(x[out], y[out], z[out], s=6, color=ORANGE)
    a.view_init(elev=20, azim=-70)
    a.set_xlabel("tail direction")
    a.set_ylabel("direction 2")
    a.set_zlabel("direction 3")
    a.set_title(f"{title}\n3D view (3 of the 37 directions)", fontsize=11, loc="left")
    a = fig.add_subplot(3, 3, 3 * r + 2)
    edges = np.arange(-8, 46, 1.0)
    h, _ = np.histogram(x, edges)
    c = edges[:-1] + 0.5
    a.bar(c, np.where(h > 0, h, np.nan), width=0.9, color=np.where(c > 4, ORANGE, BLUE))
    a.set_yscale("log")
    a.set_ylim(0.7, 3e5)
    a.set_xlabel("position along the tail direction")
    a.set_ylabel("points per unit (log)")
    a.set_title(f"along the tail: {out.sum()} points beyond 4", fontsize=11)
    a = fig.add_subplot(3, 3, 3 * r + 3)
    edges = np.arange(0, 61, 1.0)
    h, _ = np.histogram(dist, edges)
    a.bar(edges[:-1] + 0.5, np.where(h > 0, h, np.nan), width=0.9, color=BLUE)
    a.set_yscale("log")
    a.set_ylim(0.7, 3e5)
    a.set_xlabel("distance from the center (all 37 dimensions)")
    a.set_ylabel("points per unit (log)")
    a.set_title("37D: distance from the center", fontsize=11)

for a in fig.axes:
    if a.name != "3d":
        a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
GRAPHICS.mkdir(parents=True, exist_ok=True)
fig.savefig(GRAPHICS / "mockup_tail.png", dpi=100)
print("saved", GRAPHICS / "mockup_tail.png")
