"""Test of the simulator against somebody else's MEASURED chips: 50 % PMMA lines, 200 nm high, on ITO glass, under 56 nm of gold.

Y.-C. Chang, B.-H. Huang, T.-H. Lin, "Surface-Enhanced Raman Scattering and Fluorescence on Gold Nanogratings",
Nanomaterials 10, 776 (2020), CC BY 4.0, https://doi.org/10.3390/nano10040776. Laser 532 nm, objective NA 0.5.

python experiment.py            -> results/experiment.json: predictions, made before the measured points were read off
python experiment.py walls      -> the same with molecules on the side walls too; an idea tried AFTER seeing the measurement
python experiment.py compare    -> prints measured against predicted. Nothing is fitted anywhere.

dye      Figure 4b: rhodamine on 14 nm of PMMA on the gold, polarised laser (TM: electric field across the lines)
protein  Figure 6b: rhodamine-labelled protein bound to the bare gold, 7-8 nm away from it, under water, circular light
All numbers of the structure come from the paper. Not given there, so assumed here: which medium covered the dye (air and water
are both computed), sharp corners, even coverage of tops and groove floors, the 1360 cm-1 band.
"""
import json
import sys
from pathlib import Path
import numpy as np
from serschip.chip import angles
from serschip.guard import Sensors, check, cool, watched
from serschip.gpu import Stack

OUT = Path(__file__).parent / "results" / "experiment.json"
LASER, BAND, NA = 532.0, 1360.0, 0.5
PMMA, ITO, WATER = 1.49**2, 1.88**2, 1.33
HEIGHT, METAL, WALL = 200.0, 56.0, 15.0
# Johnson & Christy 1972 (refractiveindex.info): wavelength nm, n, k
GOLD = np.array([[495.9, 1.04, 1.833], [520.9, .62, 2.081], [548.6, .43, 2.455], [582.1, .29, 2.863], [616.8, .21, 3.272], [659.5, .14, 3.697]])
PERIODS = [int(p) for p in np.arange(100, 801, 50)]
CASES = {"dye TM air": (14.0, 1.0, 1.0, ("TM",)), "dye TE air": (14.0, 1.0, 1.0, ("TE",)),
         "dye TM water": (14.0, 1.0, WATER, ("TM",)), "dye TE water": (14.0, 1.0, WATER, ("TE",)),
         "protein water": (0.0, 8.0, WATER, ("TE", "TM"))}
# Measured Raman intensity (arbitrary units), read from the published figures by pixel (about +-30 units); period 0 = flat gold.
# The authors give a scatter below 20 %. Figure 6b shows no flat gold.
MEASURED = {"dye TM": {0: 425, 100: 399, 200: 5868, 300: 3680, 400: 4092, 500: 3165, 600: 2046, 700: 2514, 800: 2252},
            "dye TE": {0: 463, 100: 708, 200: 1292, 300: 780, 400: 1017, 500: 878, 600: 1040, 700: 553, 800: 669},
            "protein": {200: 1028, 300: 2671, 400: 1421, 500: 449, 600: 212, 700: 247, 800: 375}}


def gold(wavelength):
    n, k = (np.interp(wavelength, GOLD[:, 0], GOLD[:, i]) for i in (1, 2))
    return (n - 1j * k) ** 2


def grating(period, spacer, distance, eps_top):
    """Layers from the top, cut at the two heights where the molecules are; index of the cut above the groove floor."""
    a, b, w = .25, .75, WALL / period

    def layers(wavelength):
        eg = gold(wavelength)
        cap, wall = (a - w, b + w), [(a - w, a, eg), (a, b, PMMA), (b, b + w, eg)]
        top = [(distance, [], eps_top)] + [(spacer, [(*cap, PMMA)], eps_top)] * (spacer > 0) + [(METAL, [(*cap, eg)], eps_top)]
        low = [(distance, wall, eps_top)] + [(spacer, wall, PMMA)] * (spacer > 0) + [(METAL, [(a, b, PMMA)], eg)]
        return top + [(HEIGHT - METAL - spacer - distance, wall, eps_top)] + low
    return layers, 3 + (spacer > 0)


def flat(spacer, distance, eps_top):
    return lambda wavelength: [(distance, [], eps_top)] + [(spacer, [], PMMA)] * (spacer > 0) + [(METAL, [], gold(wavelength)), (HEIGHT, [], PMMA)]


def walls(period, spacer, distance, eps_top, cap_cuts=6, cuts=14):
    """The same grating cut at many heights: layers, the cuts beside the gold side wall, the place there, the wall length."""
    a, b, w = .25, .75, WALL / period
    ways = [(METAL, cap_cuts, True), (HEIGHT - METAL - spacer, cuts, False)]

    def layers(wavelength):
        eg = gold(wavelength)
        cap, wall = [(a - w, b + w, eg)], [(a - w, a, eg), (a, b, PMMA), (b, b + w, eg)]
        out = [(spacer, [(a - w, b + w, PMMA)], eps_top)] * (spacer > 0)
        for t, n, top in ways:
            out += [(t / n * f, cap if top else wall, eps_top) for f in [.5] + [1] * (n - 1) + [.5]]
        return out + [(spacer, wall, PMMA)] * (spacer > 0) + [(METAL, [(a, b, PMMA)], eg)]
    first = int(spacer > 0)
    at = [(first + 1 + i, METAL / cap_cuts) for i in range(cap_cuts)] + [(first + cap_cuts + 2 + i, ways[1][0] / cuts) for i in range(cuts)]
    return layers, at, min(.75 + w + (spacer + distance) / period, 1.0)


def ratio(period, spacer, distance, n_top, laser, count=15, orders=None, side_walls=False, **cuts):
    """Raman signal of the grating / flat gold for the same number of molecules per area. laser = polarisations of the laser;
    the collected light is not polarised. The light cone is NA 0.5 both ways. side_walls: the walls carry as many molecules
    per area of gold as the tops and the floors, so the grating holds more of them than flat gold."""
    half, w = orders or max(20, int(np.ceil(26 * period / LASER))), WALL / period
    colours = LASER, 1 / (1 / LASER - BAND * 1e-7)
    cone = [(sign * max(s, 1e-6), v) for s, v in angles(NA, n_top, count) for sign in ((1, -1) if s > 1e-9 else (1,))]
    cases = [(lam, s, tm) for lam in colours for tm in (False, True) for s, _ in cone]
    weight = np.array([v for _, v in cone])[None, None, :, None]

    def signal(stack, i, x, layer):
        m = (stack.at_interface(i, x, layer).cpu().numpy().reshape(2, 2, len(cone), len(x)) * weight).sum(2)
        return float((m[0, ["TE TM".split().index(p) for p in laser]].mean(0) * m[1].mean(0)).mean())

    layers, cut = grating(period, spacer, distance, n_top**2)
    g = Stack(period, layers, *zip(*cases), n_top**2, ITO, half)
    f = Stack(100.0, flat(spacer, distance, n_top**2), *zip(*cases), n_top**2, ITO, 1)
    reference, share = signal(f, 0, np.zeros(1), 0), .5 + 2 * w
    out = dict(tops=signal(g, 0, np.linspace(.25 - w, .75 + w, 41), 0) / reference,
               floor=signal(g, cut, np.linspace(.75 + w, 1.25 - w, 43)[1:-1], cut - 1) / reference)
    out["all"] = share * out["tops"] + (1 - share) * out["floor"]
    if side_walls:
        layers, at, x = walls(period, spacer, distance, n_top**2, **cuts)
        g = Stack(period, layers, *zip(*cases), n_top**2, ITO, half)
        length = sum(t for _, t in at)
        out["walls"] = sum(t * signal(g, i, np.array([x]), i - 1) for i, t in at) / length / reference
        out["all"] += 2 * length / period * out["walls"]
    return out


def compare():
    from scipy.stats import spearmanr
    d, periods = json.loads(OUT.read_text()), [p for p in range(200, 801, 100)]
    for key in ("predicted", "with side walls"):
        for name, v in d.get(key, {}).items():
            what = " ".join(name.split()[:-1])
            measured = np.array([MEASURED[what][p] / MEASURED[what].get(0, 1) for p in periods])
            predicted = np.array([v["all"][PERIODS.index(p)] for p in periods])
            r = measured / predicted
            print(f"{key:15s} {name:14s} rank correlation {spearmanr(measured, predicted)[0]:+.2f} (7 periods)", "measured / predicted" if 0 in MEASURED[what] else "(no flat gold: only the shape counts)", r.round(1))


def main(key="predicted"):
    cool()
    s, out = Sensors(), {}
    for name, case in CASES.items():
        rows = []
        for period in PERIODS:
            check(s)
            rows.append(ratio(period, *case, side_walls=key != "predicted"))
        out[name] = {k: [r[k] for r in rows] for k in rows[0]}
        print(f"{name:14s}", " ".join(f"{p}:{v:.1f}" for p, v in zip(PERIODS, out[name]["all"])), flush=True)
        d = json.loads(OUT.read_text()) if OUT.exists() else {}
        OUT.write_text(json.dumps({**d, "periods": PERIODS, key: out}, indent=1))


if __name__ == "__main__":
    with watched(Sensors()):
        compare() if "compare" in sys.argv else main("with side walls" if "walls" in sys.argv else "predicted")
