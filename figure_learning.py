"""Draws results/learning.png from results/surrogate.json."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

d = json.load(open("results/surrogate.json"))
INK, SOFT = "#191919", "#666666"
BEST = 30.5                                        # chip 312/455/93 nm from search.py, computed with the settings of the training data
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": INK, "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": "#d0d0d0"})
fig, (a, b, c) = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")

sizes = [256, 512, 1024]
for name, color, style, up in (("random trees", "#00b894", ":", 3), ("nearest chips", "#6a4ce2", "--", -9),
                               ("Gaussian process", "#f47230", "-", -10), ("deep network", "#257de0", "-", 3)):
    v = [d["test"][str(n)][name]["median"] for n in sizes]
    a.plot(sizes, v, color=color, ls=style, lw=2, marker="o", ms=6, label=name)
    a.annotate(f"{name} {v[-1]:.1f} %", (sizes[-1], v[-1]), (9, up), textcoords="offset points", color=INK, fontsize=9)
a.set(xscale="log", xlim=(230, 2700), ylim=(0, 16), xlabel="Simulated chips used for training", ylabel="Median error on 256 unseen chips (%)")
a.set_xticks(sizes, sizes)
a.minorticks_off()
a.set_title("The network is as good as a Gaussian process", loc="left", fontsize=11.5)

t, p = (np.array(d["test"]["scatter"][k]) for k in ("true", "predicted"))
b.plot([.6, 40], [.6, 40], color=SOFT, lw=1, ls=(0, (3, 3)))
b.scatter(t, p, s=16, color="#257de0", alpha=.55, lw=0)
b.set(xscale="log", yscale="log", xlim=(.6, 40), ylim=(.6, 40), xlabel="Simulated gain", ylabel="Gain predicted by the network")
for axis in (b.set_xticks, b.set_yticks):
    axis([1, 3, 10, 30], ["×1", "×3", "×10", "×30"])
b.minorticks_off()
b.set_title("Unseen chips (dashed line = perfect)", loc="left", fontsize=11.5)

for guide, color, style, name in (("evenly spread", "#666666", ":", "evenly spread chips"), ("Gaussian process", "#f47230", "--", "Gaussian process chooses"),
                                  ("network", "#257de0", "-", "network chooses")):
    runs = [v for k, v in d["repeat"].items() if k.startswith(guide)]
    for n, h in enumerate(runs):
        c.plot([x["chips"] - 256 for x in h], [x["250"] for x in h], color=color, ls=style, lw=1.8, marker="o", ms=5, label=None if n else name)
    print(guide, [round(h[-1]["250"], 1) for h in runs])
c.axhline(BEST, color=INK, lw=1, ls=(0, (1, 2)))
c.annotate(f"×{BEST} = older search (876 simulations)", (0, BEST), (0, 4), textcoords="offset points", fontsize=9)
c.set(ylim=(0, 36), xlabel="Simulations after the first 256", ylabel="Best gain found, lines and gaps ≥ 250 nm")
c.set_xticks([0, 32, 64, 96, 128])
c.set_title("Searching from three different starts", loc="left", fontsize=11.5)
c.legend(frameon=False, loc="lower right")
for x in (a, b, c):
    x.grid(color="#ececec")
    x.set_axisbelow(True)
    x.spines[["top", "right"]].set_visible(False)
fig.savefig("results/learning.png", dpi=150, facecolor="white")
