"""Random search plus local refinement of the chip pattern; every evaluated chip is kept in results/pool_<sample>.csv.

python search.py film|cell [--random 400] [--rounds 2] [--children 10] [--workers 7]
python search.py film|cell --final 15    recompute the 15 best chips of every category accurately -> results/final_<sample>.csv
The fast settings of the search miss narrow resonances, so winners are only ever taken from the final file.
"""
import os
for v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[v] = "1"
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from serschip.chip import BANDS, Chip, gain

FEATURES = (100, 250, 500, 1000)       # smallest line or gap the printer can make, nm
FAITHFUL = 1.15                        # largest allowed (best band gain) / (worst band gain)
LOW, HIGH = np.array([100, 100, 20.0]), np.array([2000, 2000, 300.0])
FAST, ACCURATE = dict(count=7, orders=11), dict(count=31, orders=18)
MODES = ("usual", "bands", "faithful")
COLUMNS = ["line", "gap", "depth"] + [f"g{b}" for b in BANDS] + ["one_wavelength"]


def evaluate(job):
    design, sample, settings = job
    return np.r_[design, gain(Chip(*design), sample, **settings)]


def pick(pool, feature, mode, top=1, tolerance=FAITHFUL):
    """Row indices of the best chips: 'usual' = one-wavelength estimate, 'bands' = mean gain, 'faithful' = same with equal bands."""
    g = pool[:, 3:3 + len(BANDS)]
    score = pool[:, -1] if mode == "usual" else np.exp(np.log(g).mean(1))
    ok = pool[:, :2].min(1) >= feature - 1e-6
    if mode == "faithful":
        ok &= g.max(1) / g.min(1) <= tolerance
    order = np.argsort(-np.where(ok, score, -1))
    return [int(i) for i in order[:top] if ok[i]]


def load(sample, kind="pool"):
    f = Path(__file__).parent / "results" / f"{kind}_{sample}.csv"
    return f, (np.loadtxt(f, delimiter=",", skiprows=1, ndmin=2) if f.exists() else np.empty((0, len(COLUMNS))))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("sample", choices=["film", "cell"])
    for n, d in (("random", 400), ("rounds", 2), ("children", 10), ("workers", 7), ("final", 0)):
        a.add_argument("--" + n, type=int, default=d)
    a = a.parse_args()
    path, pool = load(a.sample)
    rng, t = np.random.default_rng(1000 + len(pool)), time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        def run(designs):
            global pool
            rows = list(ex.map(evaluate, [(tuple(d), a.sample, FAST) for d in np.round(designs, 1)], chunksize=2))
            pool = np.vstack([pool, rows]) if rows else pool
            np.savetxt(path, pool, delimiter=",", header=",".join(COLUMNS), comments="", fmt="%.6g")
            print(f"{a.sample}: {len(pool)} chips, {time.time() - t:.0f} s", flush=True)
        if a.final:
            best = sorted({i for f in FEATURES for m in MODES for i in pick(pool, f, m, a.final, 1.3)}, key=lambda i: -pool[i, :2].sum())
            rows = list(ex.map(evaluate, [(tuple(pool[i, :3]), a.sample, ACCURATE) for i in best]))
            np.savetxt(load(a.sample, "final")[0], rows, delimiter=",", header=",".join(COLUMNS), comments="", fmt="%.6g")
            print(f"{a.sample}: {len(rows)} finalists, {time.time() - t:.0f} s")
            raise SystemExit
        if a.random:
            run(np.exp(rng.uniform(np.log(LOW), np.log(HIGH), (a.random, 3))))
        for r in range(a.rounds):
            parents = {(i, f) for f in FEATURES for m in MODES for i in pick(pool, f, m)}
            kids = [np.maximum(np.clip(pool[i, :3] * np.exp(rng.normal(0, .12 / (r + 1), (a.children, 3))), LOW, HIGH), [f, f, 20])
                    for i, f in sorted(parents)]
            run(np.vstack(kids))
