"""Training data for the neural network: gains of evenly spread chips (thin film sample) -> results/dataset.csv.

python dataset.py --until 400      continues where it stopped; every finished chip is written at once
"""
import os
for v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[v] = "1"
import argparse
import time
from pathlib import Path
import numpy as np
from scipy.stats import qmc
from serschip.chip import BANDS, Chip, gain
from serschip.guard import run

FILE = Path(__file__).parent / "results" / "dataset.csv"
LOW, HIGH = np.array([150, 150, 20.0]), np.array([2000, 2000, 300.0])     # line, gap, depth in nm, spread evenly in the logarithm
SETTINGS = dict(count=15, orders=13)


def designs(n):
    u = qmc.Sobol(3, seed=0).random(2048)[:n]
    return np.round(LOW * (HIGH / LOW) ** u, 1)


def work(job):
    i, d = job
    return i, gain(Chip(*d), "film", **SETTINGS)[:3]


def load(file=FILE):
    return np.loadtxt(file, delimiter=",", skiprows=1, ndmin=2) if file.exists() else np.empty((0, 7))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--until", type=int, default=400)
    a.add_argument("--workers", type=int, default=5)
    a, t = a.parse_args(), time.time()
    done = set(load()[:, 0].astype(int))
    D = designs(a.until)
    if not FILE.exists():
        FILE.write_text("index,line,gap,depth," + ",".join(f"g{b}" for b in BANDS) + "\n")
    with FILE.open("a") as f:
        def save(i, g):
            f.write(",".join([str(i)] + [f"{v:.6g}" for v in (*D[i], *g)]) + "\n")
            f.flush()
        run(work, [(i, tuple(D[i])) for i in range(a.until) if i not in done], a.workers, save=save)
    print(len(load()), "chips,", round(time.time() - t), "s")
