"""Disturb the best chips (printing errors, gold, light cone), test convergence, compare with a plain spacer.

python verify.py      writes results/verify.json
"""
import os
for v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[v] = "1"
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from search import ACCURATE, FEATURES, load, pick
from serschip.chip import Chip, Flat, gain

SHIFTS = tuple(range(400, 1801, 100))
SPACER = Flat(80.0)


def work(job):
    tag, chip, sample, kw = job
    return tag, gain(chip, sample, **{**ACCURATE, **kw}).tolist()


if __name__ == "__main__":
    t, jobs, chips = time.time(), [], {}
    for s in ("film", "cell"):
        _, pool = load(s, "final")
        best = {f: Chip(*pool[pick(pool, f, "faithful")[0], :3]) for f in FEATURES}
        chips[s] = {f: [c.line, c.gap, c.depth] for f, c in best.items()}
        jobs += [(f"{s}|{f}|as designed", c, s, {}) for f, c in best.items()] + [(f"{s}|spacer|as designed", SPACER, s, {})]
        for f in (250, 1000):
            c, k = best[f], f"{s}|{f}|"
            jobs += [(k + "converged: orders x1.5", c, s, dict(orders=27, bands=(1448,))), (k + "converged: angles x2", c, s, dict(count=61, bands=(1448,)))]
            for d in (-30, 30):
                jobs += [(k + f"line {d:+d} nm", replace(c, line=c.line + d, gap=c.gap - d), s, {}),
                         (k + f"depth {d // 2:+d} nm", replace(c, depth=c.depth + d // 2), s, {}),
                         (k + f"period {d // 15:+d} %", replace(c, line=c.line * (1 + d / 1500), gap=c.gap * (1 + d / 1500)), s, {})]
            jobs += [(k + f"gold {g} nm", replace(c, metal=float(g)), s, {}) for g in (30, 40, 50, 80)]
            jobs += [(k + "gold loss x2", c, s, dict(loss=2.0))] + [(k + f"NA {na}", c, s, dict(na=na, count=n)) for na, n in ((.1, 17), (.3, 45))]
    for tag, c in (("250", Chip(*chips["film"][250])), ("1000", Chip(*chips["film"][1000])), ("spacer", SPACER)):
        jobs += [(f"film|{tag}|spectrum|{i}", c, "film", dict(bands=SHIFTS[i::3])) for i in range(3)]
    jobs.sort(key=lambda j: -j[1].period * j[3].get("orders", 18) ** 2 * j[3].get("count", 31))
    with ProcessPoolExecutor(14) as ex:
        out = dict(ex.map(work, jobs))
    for k in [k for k in out if k.endswith("spectrum|0")]:
        parts = [out.pop(k[:-1] + str(i))[:-1] for i in range(3)]
        out[k[:-2]] = [parts[i % 3][i // 3] for i in range(len(SHIFTS))]
    Path("results/verify.json").write_text(json.dumps(dict(chips=chips, shifts=SHIFTS, gains=out), indent=1))
    print(len(jobs), "calculations", round(time.time() - t), "s")
    for k, v in sorted(out.items()):
        if "spectrum" not in k:
            print(f"{k:38s}", " ".join(f"{x:6.2f}" for x in v[:-1]))
