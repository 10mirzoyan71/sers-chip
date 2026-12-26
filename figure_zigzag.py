"""Draws results/zigzag.png from results/zigzag.json."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

d = json.load(open("results/zigzag.json"))
INK, SOFT = "#191919", "#666666"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": INK, "axes.labelcolor": SOFT,
                     "xtick.color": INK, "ytick.color": SOFT, "axes.edgecolor": "#d0d0d0"})
rows = [("film fine, straight", "Straight lines"), ("film fine, 15 deg, 1500 nm", "Zigzag 15°\n1500 nm long"),
        ("film fine, 30 deg, 1500 nm", "Zigzag 30°\n1500 nm long"), ("film fine, 45 deg, 3000 nm", "Zigzag 45°\n3000 nm long"),
        ("film fine, 45 deg, 800 nm", "Zigzag 45°\n800 nm long")]
fig, ax = plt.subplots(figsize=(8.6, 4.2), layout="constrained")
x = np.arange(len(rows))
for i, (name, c) in enumerate((("Laser polarised across the chip", "#257de0"), ("Laser polarised along the chip", "#f47230"), ("Unpolarised laser", "#00b894"))):
    v = [float(np.exp(np.log(d[k][i]).mean())) for k, _ in rows]
    ax.bar(x + (i - 1) * .27, v, .25, color=c, label=name)
    for a, b in zip(x + (i - 1) * .27, v):
        ax.text(a, b + .7, f"{b:.0f}", ha="center")
    print(name, np.round(v, 1))
ax.set_xticks(x, [r[1] for r in rows])
ax.set(ylabel="Raman signal compared with flat gold", ylim=(0, 60))
ax.set_title("A long 45° zigzag is as good as straight lines and does not care about the laser polarisation", loc="left", fontsize=11.5)
ax.legend(frameon=False, loc="upper right")
ax.grid(axis="y", color="#ececec")
ax.set_axisbelow(True)
ax.tick_params(length=0)
ax.spines[["top", "right"]].set_visible(False)
fig.savefig("results/zigzag.png", dpi=170, facecolor="white")
