"""How fine must the printer be? The best straight-line chip for every smallest line or gap from 50 to 500 nm (film sample).

python fine_lines.py       starts from the chips of search.py, runs on the GPU (serschip/guard.py watches the temperature)
python fine_lines.py more  goes on from the last run with smaller steps
Results: results/fine_lines.json, all chips tried: results/pool_fine.csv
"""
import os
import sys
for v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[v] = "1"
import json
import time
from pathlib import Path
import numpy as np
from search import ACCURATE, pick
from serschip.chip import Chip
from serschip.gpu import gain
from serschip.guard import Sensors, check, cool, watched

FEATURES = (50, 100, 150, 200, 250, 300, 350, 400, 500)
LOW, HIGH = np.array([50, 50, 20.0]), np.array([2000, 2000, 300.0])
# with the 7 light angles of search.py some chips come out up to 1.5 times too strong and the search runs after them; 21 are enough
SETTINGS = dict(count=21, orders=14)
OUT = Path(__file__).parent / "results" / "fine_lines.json"


def tried(designs, sensors):
    rows = []
    for d in np.round(designs, 1):
        check(sensors)
        rows.append(np.r_[d, gain(Chip(*d), "film", **SETTINGS)])
    return np.array(rows)


def mean(g):
    return float(np.exp(np.log(g[:3]).mean()))


def main(sensors, more, random=400, children=7):
    t, rng = time.time(), np.random.default_rng(12 if more else 11)
    if more:
        pool = np.loadtxt(OUT.with_name("pool_fine.csv"), delimiter=",", skiprows=1)
    else:
        pool = np.loadtxt(OUT.with_name("pool_film.csv"), delimiter=",", skiprows=1)
        start = {i for f in FEATURES for i in pick(pool, f, "bands", 12)}
        fine = np.exp(rng.uniform(np.log(LOW), np.log([1000, 1000, 300]), (4 * random, 3)))
        pool = tried(np.vstack([pool[sorted(start), :3], fine[fine[:, :2].min(1) < 250][:random]]), sensors)
    print(f"{len(pool)} chips to start with, {time.time() - t:.0f} s", flush=True)
    for r in range(2, 5) if more else range(5):
        new = []
        for f in FEATURES:
            parents = pool[pick(pool, f, "bands", 4), :3]
            if f < 250:                                                # also follow the best chips that really use the finer lines
                parents = np.vstack([parents, pool[[i for i in pick(pool, f, "bands", len(pool)) if pool[i, :2].min() < 250][:4], :3]])
            step = .12 / 1.6**r
            kids = np.clip(np.repeat(parents, children, 0) * np.exp(rng.normal(0, step, (children * len(parents), 3))), LOW, HIGH)
            kids[:, :2] = np.maximum(kids[:, :2], f)
            new.append(kids)
        pool = np.vstack([pool, tried(np.vstack(new), sensors)])
        np.savetxt(OUT.with_name("pool_fine.csv"), pool, delimiter=",", fmt="%.6g", header="line,gap,depth,g1003,g1448,g1602,one_wavelength", comments="")
        print(f"round {r + 1}: {len(pool)} chips, {time.time() - t:.0f} s,", " ".join(f"{f}:{mean(pool[pick(pool, f, 'bands')[0], 3:]):.1f}" for f in FEATURES), flush=True)
    result = {}

    def accurate(chips):
        rows = []
        for d in chips:
            check(sensors)
            rows.append((mean(gain(Chip(*d), "film", **ACCURATE)), *map(float, d)))
        return max(rows)
    for f in FEATURES:
        result[f"at least {f}"] = accurate(pool[pick(pool, f, "bands", 4), :3])
    small = pool[:, :2].min(1)
    for a, b in ((50, 100), (100, 150), (150, 200), (200, 250)):
        rows = np.where((small >= a) & (small < b))[0]
        result[f"between {a} and {b}"] = accurate(pool[rows[np.argsort(-np.log(pool[rows, 3:6]).mean(1))[:4]], :3])
    OUT.write_text(json.dumps(result, indent=1))
    for k, v in result.items():
        print(f"{k:20s} x{v[0]:.1f}  line {v[1]:.0f}, gap {v[2]:.0f}, depth {v[3]:.0f}")
    print(f"{time.time() - t:.0f} s")


if __name__ == "__main__":
    cool()
    with watched(Sensors()) as w:
        main(w.sensors, "more" in sys.argv)
    print("hottest CPU", w.hottest)
