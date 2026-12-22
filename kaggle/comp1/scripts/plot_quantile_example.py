import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import kurtosis, norm

from data import Data
from plot import GRAPHICS

d = Data()
data_standardized = d.standardize()
quantiles = d.reshape("quantile")
i = int(np.argmax(kurtosis(data_standardized, axis=0)))
name = d.features[i]
x = data_standardized[:, i]
q = quantiles[:, i]
order = np.argsort(x)
place = np.empty(len(x))
place[order] = (np.arange(len(x)) + 0.5) / len(x)

picks = [np.argmin(np.abs(place - p)) for p in (0.5, 0.84, 0.99)] + [np.argmax(x)]
labels = ["middle (50%)", "84%", "99%", "most extreme"]
colors = ["#2a9d8f", "#e9c46a", "#f4a261", "#e63946"]

fig, ax = plt.subplots(1, 3, figsize=(18, 5.5))

ax[0].hist(x, bins=300, color="#8d99ae")
ax[0].set_yscale("log")
ax[0].set_title(f"1. BEFORE: {name} (z-score)\nlong tail, far from a bell curve")
ax[0].set_xlabel("value (in std)")
ax[0].set_ylabel("number of rows (log scale)")

ax[1].plot(x[order], place[order] * 100, color="#264653", lw=2)
ax[1].set_title("2. STEP 1: sort, give each value its place\n(0% = lowest, 100% = highest)")
ax[1].set_xlabel("original value")
ax[1].set_ylabel("place in sorted order (%)")

xs = np.linspace(-5, 5, 400)
ax[2].hist(q, bins=150, density=True, color="#8d99ae", label="after transform")
ax[2].plot(xs, norm.pdf(xs), color="#264653", lw=2, label="perfect bell curve")
ax[2].set_title("3. STEP 2: place  ->  same place on a bell curve\nAFTER: a clean bell, order kept")
ax[2].set_xlabel("new value")
ax[2].legend(loc="upper left")

for j, c, lab in zip(picks, colors, labels):
    ax[0].axvline(x[j], color=c, lw=2, label=f"{lab}: {x[j]:.1f}")
    ax[1].plot(x[j], place[j] * 100, "o", color=c, ms=10)
    ax[1].annotate(f"{lab}\n{x[j]:.1f} -> {place[j]*100:.3f}%", (x[j], place[j] * 100),
                   textcoords="offset points", xytext=(15, -25), color=c, fontsize=9)
    ax[2].axvline(q[j], color=c, lw=2, label=f"{lab}: {q[j]:.1f}")
ax[0].legend(fontsize=9)
ax[2].legend(fontsize=9, loc="upper left")

fig.suptitle("Quantile transform: each value is swapped for the bell-curve value at the same place",
             fontsize=14)
fig.tight_layout()
GRAPHICS.mkdir(parents=True, exist_ok=True)
fig.savefig(GRAPHICS / "quantile_example.png", dpi=110)
print(name, [(lab, round(x[j], 2), round(place[j] * 100, 4), round(q[j], 2)) for j, lab in zip(picks, labels)])
