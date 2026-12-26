"""Draws results/gain.png from results/verify.json."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

d = json.load(open("results/verify.json"))
INK, SOFT, C = "#191919", "#666666", ("#257de0", "#f47230")
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": INK, "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": INK, "axes.edgecolor": "#d0d0d0"})
mean = lambda s, k: float(np.exp(np.log(d["gains"][f"{s}|{k}|as designed"][:3]).mean()))
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.3), width_ratios=(1.15, 1), layout="constrained")

rows = [("spacer", "No pattern:\n80 nm clear layer on gold"), ("1000", "Lines and gaps\n≥ 1000 nm"), ("500", "Lines and gaps\n≥ 500 nm"), ("250", "Lines and gaps\n≥ 250 nm")]
for j, (s, name) in enumerate((("film", "Thin film, 5–100 nm above the chip"), ("cell", "Cell-like layer, 3 µm thick"))):
    y = np.arange(4) + (.19 if j else -.19)
    v = [mean(s, k) for k, _ in rows]
    a.barh(y, v, .34, color=C[j], label=name)
    for yy, x in zip(y, v):
        a.text(x + .4, yy, f"×{x:.1f}", va="center", color=INK)
a.axvline(1, color=SOFT, lw=1, ls=(0, (3, 3)))
a.set_yticks(range(4), [r[1] for r in rows])
a.invert_yaxis()
a.set(xlim=(0, 37), xlabel="Raman signal compared with flat gold (dashed line = 1)")
a.set_title("Only fine lines beat a plain clear layer clearly", loc="left", fontsize=11.5)
a.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, .52))

for (k, name), (c, style) in zip((("250", "≥ 250 nm lines"), ("1000", "≥ 1000 nm lines"), ("spacer", "80 nm clear layer")), (("#191919", "-"), ("#6a4ce2", "--"), ("#00b894", ":"))):
    g = np.array(d["gains"][f"film|{k}|spectrum"])
    b.plot(d["shifts"], g / g.mean(), color=c, ls=style, lw=2.2, label=name)
b.set(ylim=(0, 1.6), xlim=(400, 1800), xlabel="Raman shift (cm⁻¹)", ylabel="Gain / its own average")
b.set_title("How evenly the bands grow (thin film)", loc="left", fontsize=11.5)
b.legend(frameon=False, loc="lower left")
b.grid(axis="y", color="#ececec")
b.set_axisbelow(True)
for x in (a, b):
    x.spines[["top", "right"]].set_visible(False)
a.spines["left"].set_visible(False)
a.tick_params(length=0)
fig.savefig("results/gain.png", dpi=170, facecolor="white")
for k in ("250", "1000", "spacer"):
    g = np.array(d["gains"][f"film|{k}|spectrum"]); print(k, "min %.1f max %.1f max/min %.2f" % (g.min(), g.max(), g.max() / g.min()))
print({f"{s} {k}": round(mean(s, k), 2) for s in ("film", "cell") for k in ("spacer", "1000", "500", "250")}, d["chips"])
