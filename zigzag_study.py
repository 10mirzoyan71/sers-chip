"""Zigzag against straight lines, for unpolarised and polarised laser light. Runs on the GPU; finished chips are kept in results/zigzag.json.

python zigzag_study.py straight | zigzag      straight lines and endless segments | real zigzags (about 10 minutes)
Stops by itself when the CPU reaches 90 C (serschip/guard.py). `zigzag 45/800 ...` calculates only the named angle/length.
"""
import os
for v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[v] = "1"
import json
import sys
import time
from pathlib import Path
from serschip.chip import BANDS, LASER, Chip, Flat, stokes
from serschip.gpu import Zigzags
from serschip.guard import Sensors, check, cool, watched
from serschip.zigzag import Zigzag, combine, cone, quarter_map

FINE, COARSE, CELL = Chip(311.8, 454.8, 93.1), Chip(1163.3, 2000, 107.7), Chip(259.9, 418.4, 157.7)
WAVES = [LASER] + [stokes(b) for b in BANDS]
OUT = Path(__file__).parent / "results" / "zigzag.json"
NA = 0.2


def signal(shape, sample, kw, sensors):
    """Raman signal[laser polarisation x, y, mixed][band], averaged over the light cone. One direction at a time on the GPU."""
    maps = {}
    for wave in WAVES:
        for kx, ky, w in cone(NA):
            check(sensors)
            maps[wave] = maps.get(wave, 0) + w * quarter_map(wave, shape, sample, kx, ky, **kw, solver=Zigzags)
        print(end=".", flush=True)                         # one dot per colour, four per chip
    return combine(maps)


def study(cases, sensors):
    """cases {name: (shape, sample, settings)}; the gain against flat gold is saved after every chip."""
    flat = {s: signal(Zigzag(Flat()), s, {}, sensors) for s in {c[1] for c in cases.values()}}
    for name, (shape, sample, kw) in cases.items():
        t, g = time.time(), signal(shape, sample, kw, sensors) / flat[sample]
        old = json.loads(OUT.read_text()) if OUT.exists() else {}
        OUT.write_text(json.dumps({**old, name: g.tolist()}, indent=1))
        print(f"{name:40s}", " | ".join(f"{p} " + " ".join(f"{v:5.1f}" for v in row) for p, row in zip(("across", "along ", "mixed "), g)),
              f"| {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    t = time.time()
    if sys.argv[1] == "straight":
        cases = {f"film fine, {a} deg, long": (Zigzag(FINE, a), "film", dict(orders=12, local=True)) for a in (15, 30, 45)}
        cases |= {f"film coarse, {a} deg, long": (Zigzag(COARSE, a), "film", dict(orders=12, local=True)) for a in (30, 45)}
        cases |= {"cell fine, 45 deg, long": (Zigzag(CELL, 45), "cell", dict(orders=12, local=True))}
        cases |= {f"{n}, straight": (Zigzag(c), s, dict(orders=14)) for n, c, s in (("film fine", FINE, "film"), ("film coarse", COARSE, "film"), ("cell fine", CELL, "cell"))}
    else:
        # long zigzags need many orders along the lines: with ny = 3 the 3000 nm one came out 1.4 to 4 times too weak
        cases = {f"film fine, {a} deg, {l} nm": (Zigzag(FINE, a, l), "film", dict(orders=o, ny=n))
                 for a, l, o, n in ((45, 800, 12, 4), (15, 1500, 12, 6), (30, 1500, 12, 6), (45, 1500, 12, 6), (45, 3000, 10, 10)) if len(sys.argv) < 3 or f"{a}/{l}" in sys.argv}
    cool()
    with watched(Sensors()) as w:
        study(cases, w.sensors)
    print(f"{time.time() - t:.0f} s, hottest CPU {w.hottest} C")
