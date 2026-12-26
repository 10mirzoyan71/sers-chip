"""What would a gold-coated DVD give? A ready-made grating as the cheapest first chip (film sample, 785 nm, unpolarised light).

python dvd.py      writes results/dvd.json
Period and depth differ from disc to disc, so all likely shapes are calculated: a measured gold-coated DVD-RW has 713 nm / 29 nm
(BIO Web Conf. 226, 01006, 2026), DVD-R layers 735-740 nm / 86-106 nm (RSC Adv. 2018, 8, c8ra03191f). Real grooves are rounder.
"""
import os
for v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[v] = "1"
import json
from pathlib import Path
import numpy as np
from serschip.chip import Chip
from serschip.gpu import gain
from serschip.guard import Sensors, check, cool, watched

OUT = Path(__file__).parent / "results" / "dvd.json"
DEPTHS, SHARES, GOLD = range(20, 181, 10), (.35, .4, .45, .5, .55, .6, .65), 50.0      # share = raised part of a period


def main(sensors):
    out = {}
    for period in (713, 740):
        table = []
        for depth in DEPTHS:
            check(sensors)
            row = [gain(Chip(period * s, period * (1 - s), depth, GOLD), "film", count=21, orders=14)[:3] for s in SHARES]
            table.append([float(np.exp(np.log(g).mean())) for g in row])
            print(f"period {period}, depth {depth:3d}:", " ".join(f"{g:5.1f}" for g in table[-1]), flush=True)
        out[str(period)] = table
    OUT.write_text(json.dumps(dict(depths=list(DEPTHS), shares=SHARES, gold=GOLD, gain=out), indent=1))


if __name__ == "__main__":
    cool()
    with watched(Sensors()) as w:
        main(w.sensors)
    print("hottest CPU", w.hottest)
