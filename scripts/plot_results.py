"""Read the saved Scala evaluation and compare neighborhood sizes."""
from pathlib import Path
import re

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
log = (root / "output/metrics.txt").read_text()
fig, ax = plt.subplots(figsize=(8.8, 4.4), layout="constrained")
for method, label, marker, color, offset in [
    ("TF-IDF", "TF-IDF", "o", "#176d83", 11),
    ("BoW", "Word counts", "s", "#aa4920", -17),
]:
    pairs = re.findall(rf"^{method} k=(\d+): .*f1=([\d.]+)", log, re.M)
    data = sorted((int(k), float(f1)) for k, f1 in pairs)
    ks, scores = zip(*data)
    ax.plot(ks, scores, marker=marker, lw=2, ms=7, color=color, label=label)
    for k, f1 in data:
        ax.annotate(f"{f1:.3f}", (k, f1), xytext=(0, offset),
                    textcoords="offset points", ha="center", color=color)
ax.set_title("Spam detection by number of neighbors", loc="left", fontsize=16, pad=14)
ax.set(xlabel="Number of neighbors (k)", ylabel="Spam F1 score", xticks=ks,
       xlim=(.5, 9.5), ylim=(.78, .96), yticks=[.80, .84, .88, .92, .96])
ax.legend(loc="upper right", frameon=False, ncol=2)
ax.grid(axis="y", color=".88", ls="--")
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)

mpl.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "results"})
target = root / "images/results.svg"
target.parent.mkdir(exist_ok=True)
fig.savefig(target, bbox_inches="tight", pad_inches=.22, metadata={"Date": None})
