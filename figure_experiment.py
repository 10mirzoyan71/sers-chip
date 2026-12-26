"""Draws results/experiment.png: the simulator against two sets of published measurements."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import experiment
import experiment_tilt as tilt

INK, SOFT = "#191919", "#666666"
COLORS = {300: "#6a4ce2", 400: "#f47230", 500: "#257de0"}
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": INK, "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": "#d0d0d0"})
fig, (a, b, c) = plt.subplots(1, 3, figsize=(13.5, 4.5), layout="constrained")
d, rows = json.loads(tilt.OUT.read_text()), tilt.measured()
deg = lambda sine: np.degrees(np.arcsin(sine))

for p, color in COLORS.items():
    for mode in ("glass", "air"):
        own = [r for r in rows if r["kind"] == "position" and r["period"] == p and r["laser"] == mode]
        x = [deg(r["sine"]) for r in own]
        a.plot(x, [tilt.partner(d, r) for r in own], color=color, lw=2)
        a.scatter(x, [r["value"] for r in own], s=34, color=color, edgecolor="white", lw=.8, zorder=3)
for text, x, y in (("500 nm", 14, 908), ("500 nm", 50.5, 900), ("400 nm", 31, 900), ("400 nm", 55, 757), ("300 nm", 55, 716), ("300 nm", 55, 556)):
    a.annotate(text, (x, y), fontsize=9)
a.set(xlim=(-2, 64), ylim=(490, 930), xlabel="Tilt (degrees)", ylabel="Wavelength of the resonance (nm)")
a.set_title("Gold lines, three periods: resonances agree", loc="left", fontsize=11.5)

own = {p: [r for r in rows if r["kind"] == "signal" and r["period"] == p and r["laser"] == "785"] for p in COLORS}
model = {p: np.array(d["signal"]["cone"][f"785 {p}"]) for p in COLORS}
ratio = [np.log(r["value"] / model[p][round(r["sine"] / .05)]) for p in COLORS for r in own[p]]
scale = np.exp(np.mean(ratio)) / 1000
for p, color in COLORS.items():
    b.plot(deg(tilt.SINES), scale * model[p], color=color, lw=2)
    b.scatter([deg(r["sine"]) for r in own[p]], [r["value"] / 1000 for r in own[p]], s=34, color=color, edgecolor="white", lw=.8, zorder=3, label=f"{p} nm")
b.set(xlim=(-2, 56), ylim=(1, 60), yscale="log", xlabel="Tilt (degrees)", ylabel="Raman signal at 785 nm (thousand counts)")
b.set_yticks([1, 3, 10, 30], ["1", "3", "10", "30"])
b.minorticks_off()
b.legend(frameon=False, loc="upper left", title="Period", alignment="left")
b.set_title("Same chips: right trend, too much contrast", loc="left", fontsize=11.5)

e, periods = json.loads(experiment.OUT.read_text())["predicted"], list(range(100, 801, 100))
flat = experiment.MEASURED["dye TM"][0]
for name, style, text, y in (("dye TM air", "-", "calculated, dye in air", 2.45), ("dye TM water", "--", "calculated, dye in water", 1.55)):
    c.plot(experiment.PERIODS, e[name]["all"], color="#257de0", ls=style, lw=2)
    c.annotate(text, (830, y), ha="right", fontsize=9)
c.annotate("measured", (225, 13.8), va="center", fontsize=9)
c.scatter(periods, [experiment.MEASURED["dye TM"][p] / flat for p in periods], s=34, color=INK, edgecolor="white", lw=.8, zorder=3)
c.set(xlim=(60, 840), ylim=(.7, 20), yscale="log", xlabel="Period (nm)", ylabel="Raman gain against flat gold")
c.set_yticks([1, 2, 5, 10, 20], ["×1", "×2", "×5", "×10", "×20"])
c.minorticks_off()
c.set_title("Other chips, 532 nm laser: gain far too low", loc="left", fontsize=11.5)
for x in (a, b, c):
    x.grid(color="#ececec")
    x.set_axisbelow(True)
    x.spines[["top", "right"]].set_visible(False)
fig.supxlabel("Points = measured by others (Gillibert 2016, Chang 2020), read off their figures.  Lines = this simulator.", fontsize=9.5, color=SOFT)
fig.savefig("results/experiment.png", dpi=150, facecolor="white")
