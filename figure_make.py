"""Draws results/fine_lines.png (how fine must the lines be, what does a DVD give) and layout/chip.png (the pattern file, read back)."""
import csv
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
import layout

INK, SOFT, BLUE, ORANGE, GREEN = "#191919", "#666666", "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 11, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": INK, "ytick.color": SOFT, "axes.edgecolor": "#d0d0d0"})

fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
d = json.load(open("results/fine_lines.json"))
x = [200, 250, 300, 350, 400, 500]
y = [d[f"at least {f}"][0] for f in x]
a.plot(x + [1000], y + [6.7], "-", color=BLUE, lw=2)
a.plot(x + [1000], y + [6.7], "o", color=BLUE, ms=8, mec="white", mew=1.5)
for p, q in zip(x + [1000], y + [6.7]):
    a.annotate(f"×{q:.0f}", (p, q), (8, 7), textcoords="offset points")
a.set(xlabel="Smallest line or gap that can be made (nm)", ylabel="Best Raman signal compared with flat gold", ylim=(0, 36), xlim=(150, 1080))
a.set_title("350 nm is fine enough, 500 nm is not", loc="left")
d = json.load(open("results/dvd.json"))
for share, c in ((.4, BLUE), (.5, ORANGE), (.6, GREEN)):
    v = np.array(d["gain"]["740"])[:, d["shares"].index(share)]
    b.plot(d["depths"], v, color=c, lw=2)
    k = int(np.argmax(v))
    b.annotate(f"raised part {share:.0%}", (d["depths"][k], v[k]), (6, 5), textcoords="offset points")
b.axvspan(86, 106, color="#eeeeee", lw=0, zorder=0)
b.text(96, 29.3, "measured on DVD-R", ha="center", color=SOFT, fontsize=10)
b.axvline(29.4, color="#bbbbbb", lw=1.2, zorder=0)
b.text(31, 29.3, "one DVD-RW", color=SOFT, fontsize=10)
b.set(xlabel="Depth of the grooves (nm)", ylim=(0, 32), xlim=(18, 182))
b.set_title("DVD with 50 nm of gold (period 740 nm)", loc="left")
for s in (a, b):
    s.grid(axis="y", color="#ececec")
    s.set_axisbelow(True)
    s.tick_params(length=0)
    s.spines[["top", "right"]].set_visible(False)
fig.savefig("results/fine_lines.png", dpi=170, facecolor="white")

cells, _ = layout.read("layout/chip.gds")
gains = [r["calculated_gain"] for r in csv.DictReader(open("layout/fields.csv", encoding="utf-8"))]
fig, ax = plt.subplots(4, 5, figsize=(11, 10.4), layout="constrained")
for i, (s, (kind, line, gap, angle, length)) in enumerate(zip(ax.flat, layout.FIELDS)):
    s.set(xlim=(0, 6000), ylim=(0, 6000), xticks=[], yticks=[], aspect="equal", facecolor="#a87a14")
    s.spines[:].set_visible(False)
    for name, x0, y0, nx, ny, dx, dy in cells[f"FIELD{i + 1}"][1]:
        unit = cells[name][0][0][1]
        # the corner of the field, 6 x 6 micrometres; zigzags from 3 um further in, where they fill the picture
        shift = 6000 // dx * dx if angle not in (0, 90) else 0
        s.add_collection(PolyCollection([unit + (c * dx - shift, r * dy) for c in range(min(nx, 6000 // dx * 2 + 4)) for r in range(min(ny, 6000 // dy + 2))], color="#e3b341", lw=0))
    size = "flat gold, reference" if not line else f"{line} / {gap} nm" + (f", {angle}°, {length} nm" if length else ", turned" if angle else "")
    s.set_title(f"{i + 1}. {size}\n×{float(gains[i]):.0f}" + (" (reference)" if not line else " calculated"), fontsize=10.5, loc="left")
fig.suptitle("Pattern file: 20 fields of 0.5 mm, each picture shows 6 × 6 µm. Light = raised line, dark = groove, line / gap", x=.005, ha="left", fontsize=13)
fig.savefig("layout/chip.png", dpi=120, facecolor="white")
