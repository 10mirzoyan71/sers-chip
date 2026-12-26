"""Second test against MEASURED chips: gold lines, 100 nm wide and 30 nm high, on 30 nm of gold on glass, tilted under the laser.

R. Gillibert et al., "Directional surface enhanced Raman scattering on gold nano-gratings", Nanotechnology 27, 115202 (2016),
https://doi.org/10.1088/0957-4484/27/11/115202, authors' version https://hal.science/hal-01534295.
Periods 300, 400, 500 nm; lasers 633, 660, 785 nm; thiophenol (one layer of molecules on the gold), band 1075 cm-1; objective NA 0.25.

python experiment_tilt.py            -> results/experiment_tilt.json: predictions from the sizes printed in the paper
python experiment_tilt.py compare    -> measured (measured/gillibert2016.csv, read off the figures) against predicted

position  Figure 2b: wavelength of the extinction peaks against the tilt. No free number at all.
signal    Figure 4 a-i: Raman signal against the tilt, in arbitrary units: one scale per laser, the same for its three periods.
Assumed here: smooth gold (Johnson & Christy), sharp corners, no adhesion layer, glass 1.51, molecules 1 nm from the gold.
"""
import csv
import json
import sys
from functools import lru_cache
from pathlib import Path
import numpy as np
from serschip.guard import Sensors, check, cool, watched

HERE = Path(__file__).parent
OUT, MEASURED = HERE / "results" / "experiment_tilt.json", HERE / "measured" / "gillibert2016.csv"
PERIODS, LASERS, BAND, NA, GLASS = (300, 400, 500), (633, 660, 785), 1075.0, 0.25, 1.51**2
LINE, HEIGHT, FILM, NEAR, CUTS = 100.0, 30.0, 30.0, 1.0, 6
SINES = np.arange(17) * .05                                          # the tilts of the paper: sin = 0, 0.05 ... 0.8
WAVES = np.arange(500, 951, 2.5)
# Johnson & Christy 1972 (refractiveindex.info): wavelength nm, n, k
GOLD = np.array([[471.4, 1.31, 1.849], [495.9, 1.04, 1.833], [520.9, .62, 2.081], [548.6, .43, 2.455], [582.1, .29, 2.863], [616.8, .21, 3.272],
                 [659.5, .14, 3.697], [704.5, .13, 4.103], [756.0, .14, 4.542], [821.1, .16, 5.083], [892.0, .17, 5.663], [984.0, .22, 6.350]])


def gold(wavelength):
    n, k = (np.interp(wavelength, GOLD[:, 0], GOLD[:, i]) for i in (1, 2))
    return (n - 1j * k) ** 2


def layers(period, lines=True):
    """From the top, with cuts where the molecules are: a sheet of air, the line in slices, the film."""
    a, b, t = .5 - LINE / 2 / period, .5 + LINE / 2 / period, HEIGHT / CUTS
    slices = [t / 2] + [t] * (CUTS - 1) + [t / 2 - NEAR, NEAR]

    def at(wavelength):
        e = gold(wavelength)
        if not lines:
            return [(NEAR, [], 1.0), (FILM, [], e)]
        return [(NEAR, [], 1.0)] + [(s, [(a, b, e)], 1.0) for s in slices] + [(FILM, [], e)]
    return at


def straight_through(period, wavelength, sine, orders=30, lines=True):
    """Share of TM light that goes straight through, for all pairs of wavelengths and tilts: (wavelength, tilt)."""
    from serschip.gpu import Stack
    w, s = (g.ravel() for g in np.meshgrid(wavelength, sine, indexing="ij"))
    out = []
    for i in range(0, len(w), 600):
        ww, ss = w[i:i + 600], np.maximum(s[i:i + 600], 1e-6)
        stack = Stack(period, layers(period, lines), ww, ss, np.ones(len(ww), bool), 1.0, GLASS, orders if lines else 1)
        middle = np.nonzero(stack.m == 0)[0][0]
        u = stack.U[-1][:, middle].abs().cpu().numpy()
        out.append(u**2 * np.sqrt(GLASS - ss**2) / GLASS / np.sqrt(1 - ss**2))
    return np.concatenate(out).reshape(len(wavelength), len(sine))


def peaks(period, sine, orders=30):
    """Extinction log10(T of the flat film / T of the grating) and its peaks {tilt index: wavelengths}."""
    e = np.log10(straight_through(period, WAVES, sine, orders, lines=False) / straight_through(period, WAVES, sine, orders))
    found = []
    for y in e.T:
        i = np.nonzero((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]))[0] + 1
        top = .5 * (y[i - 1] - y[i + 1]) / (y[i - 1] - 2 * y[i] + y[i + 1])
        found.append([round(float(v), 1) for v in WAVES[i] + top * (WAVES[1] - WAVES[0])])
    return e, found


@lru_cache(maxsize=4)
def surface(period, wavelength, degrees, orders=40):
    """|E|^2 on the gold for every tilt, polarisation TE and TM: (pol, tilt, place), and the length each place stands for (nm)."""
    from serschip.gpu import Stack
    s = np.sin(np.radians(degrees))
    s = np.where(np.abs(s) < 1e-6, 1e-6, s)
    a, b, near = .5 - LINE / 2 / period, .5 + LINE / 2 / period, NEAR / period
    middle = lambda lo, hi, n: lo + (np.arange(n) + .5) * (hi - lo) / n
    parts = [(0, middle(a, b, 25), 0, LINE)] + [(2 + i, np.array([a - near, b + near]), 1 + i, 2 * HEIGHT / CUTS) for i in range(CUTS)]
    parts += [(CUTS + 2, middle(b, 1 + a, 50), CUTS + 1, period - LINE)]
    f = []
    for tm in (False, True):
        for few in np.array_split(s, max(1, len(s) // 25)):           # small portions: all at once would not fit in 8 GB
            stack = Stack(period, layers(period), np.full(len(few), float(wavelength)), few, np.full(len(few), tm), 1.0, GLASS, orders)
            f.append(np.concatenate([stack.at_interface(i, x, layer).cpu().numpy() for i, x, layer, _ in parts], 1))
    return np.concatenate(f).reshape(2, len(s), -1), np.concatenate([np.full(len(x), length / len(x)) for _, x, _, length in parts])


def signal(period, laser, degrees, na=NA, orders=40, step=1.0):
    """Raman signal per area of chip against the tilt: laser TM, collected light of both polarisations through the same cone."""
    t = np.arange(-16, 72.01, step)
    pump, length = surface(period, laser, tuple(t), orders)
    back, _ = surface(period, 1 / (1 / laser - BAND * 1e-7), tuple(t), orders)
    off = np.sin(np.radians(t[np.abs(t) < np.degrees(np.arcsin(na)) + 1e-9])) if na else np.zeros(1)
    w = np.sqrt(np.maximum(na**2 - off**2, 0)) * np.cos(np.arcsin(off)) if na else np.ones(1)
    out = []
    for d in degrees:
        where = d + np.degrees(np.arcsin(off))
        blur = lambda f: sum(q * np.array([np.interp(v, t, c) for c in f.T]) for q, v in zip(w / w.sum(), where))
        out.append(float((blur(pump[1]) * blur(back.mean(0)) * length).sum() / period))
    return out


def measured():
    rows = list(csv.DictReader(MEASURED.open()))
    return [dict(kind=r["kind"], period=int(r["period"]), laser=r["laser"], sine=float(r["sine"]), value=float(r["value"])) for r in rows]


def partner(d, row, window=40):
    """The strongest predicted extinction peak within the window around a measured one (not the most convenient one)."""
    i, e = round(row["sine"] / .05), d["extinction"][str(row["period"])]
    near = [v for v in d["peaks"][str(row["period"])][i] if abs(v - row["value"]) <= window]
    return max(near, key=lambda v: np.interp(v, d["waves"], e[i]), default=np.nan)


def compare():
    d, rows = json.loads(OUT.read_text()), measured()
    print("extinction peaks: measured / strongest predicted within 40 nm")
    every = []
    for p in PERIODS:
        for mode in ("glass", "air"):
            own = [r for r in rows if r["kind"] == "position" and r["period"] == p and r["laser"] == mode]
            pairs = [(r["value"], partner(d, r)) for r in own]
            diff = np.array([b - a for a, b in pairs])
            every += [(p, mode, x) for x in diff]
            print(p, f"{mode:5s}", " ".join(f"{a:.0f}/{b:.0f}" for a, b in pairs), f"| mean {np.nanmean(diff):+.0f}, largest {np.nanmax(np.abs(diff)):.0f}, without partner {np.isnan(diff).sum()}")
    x = np.abs([e[2] for e in every])
    print(f"{len(x)} peaks: median difference {np.nanmedian(x):.0f} nm, {np.mean(x <= 20):.0%} within 20 nm")
    for key in ("cone", "one direction"):
        print("\nRaman signal,", key)
        for laser in LASERS:
            own = {p: [(round(r["sine"] / .05), r["value"]) for r in rows if r["kind"] == "signal" and r["period"] == p and r["laser"] == str(laser)] for p in PERIODS}
            m = {p: np.array([v for _, v in own[p]]) for p in PERIODS}
            c = {p: np.array(d["signal"][key][f"{laser} {p}"])[[i for i, _ in own[p]]] for p in PERIODS}
            scale = np.exp(np.mean(np.concatenate([np.log(m[p] / c[p]) for p in PERIODS])))
            for p in PERIODS:
                r, i = m[p] / (scale * c[p]), [i for i, _ in own[p]]
                print(f"{laser} nm, period {p}: correlation {np.corrcoef(m[p], c[p])[0, 1]:+.2f}, strongest tilt measured {np.degrees(np.arcsin(SINES[i[m[p].argmax()]])):.0f} predicted"
                      f" {np.degrees(np.arcsin(SINES[i[c[p].argmax()]])):.0f} deg, max/min {m[p].max() / m[p].min():.1f} / {c[p].max() / c[p].min():.1f}, typical factor {np.exp(np.abs(np.log(r)).mean()):.2f}")


def main():
    cool()
    s, degrees = Sensors(), np.degrees(np.arcsin(SINES))
    save = lambda: OUT.write_text(json.dumps(d))
    d = dict(sines=SINES.round(2).tolist(), waves=WAVES.tolist(), peaks={}, extinction={}, signal={"cone": {}, "one direction": {}})
    for p in PERIODS:
        check(s)
        e, d["peaks"][str(p)] = peaks(p, SINES)
        d["extinction"][str(p)] = e.T.round(4).tolist()
        print(p, d["peaks"][str(p)], flush=True)
        save()
    for laser in LASERS:
        for p in PERIODS:
            check(s)
            for key, na in (("cone", NA), ("one direction", 0)):
                d["signal"][key][f"{laser} {p}"] = v = signal(p, laser, degrees, na)
                print(key, laser, p, np.round(v, 1).tolist(), flush=True)
                save()


if __name__ == "__main__":
    with watched(Sensors()):
        compare() if "compare" in sys.argv else main()
