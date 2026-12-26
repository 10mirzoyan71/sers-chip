"""A deep network that predicts the Raman gain of a chip from its pattern, and a search that uses it.

python surrogate.py test       accuracy on chips the network has never seen, against simpler methods -> results/surrogate.json
python surrogate.py search     network proposes, simulator checks, network learns; compared with random search -> results/pool_network.csv
python surrogate.py repeat     the same search from three different sets of 256 chips, also with a Gaussian process as the guide
python surrogate.py final      the best chips of that search, simulated accurately; continues where it stopped
"""
import os
for v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[v] = "1"
import json
import sys
import time
from pathlib import Path
import numpy as np
import dataset
from dataset import HIGH, LOW, SETTINGS
from serschip.guard import Sensors, check, cool, watched

TEST_FROM = 1024                                   # chips 1024... of the even sequence are never used for training
OUT = Path(__file__).parent / "results" / "surrogate.json"
POOL = OUT.with_name("pool_network.csv")
FEATURES = (150, 250, 500, 1000)


def scale(d):
    return 2 * np.log(d / LOW) / np.log(HIGH / LOW) - 1


class Ensemble:
    """Eight networks (4 hidden layers of 256) trained together on the GPU; their spread is the uncertainty."""

    def __init__(self, members=8, width=256, steps=3000, seed=0):
        import torch
        self.torch, self.members, self.width, self.steps, self.seed = torch, members, width, steps, seed
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def _forward(self, x):
        torch = self.torch
        phase = x @ self.freq                      # sines let the network follow narrow resonances
        h = torch.cat([x, phase.sin(), phase.cos()], -1).expand(self.members, -1, -1)
        for i, (w, b) in enumerate(self.layers):
            y = h @ w + b
            h = y if i == len(self.layers) - 1 else torch.nn.functional.silu(y) + (h if i else 0)
        return h

    def fit(self, designs, gains, sensors=None):
        torch, n = self.torch, len(designs)
        g = torch.Generator(self.device).manual_seed(self.seed)
        x = torch.tensor(scale(designs), dtype=torch.float32, device=self.device)
        y = torch.tensor(np.log(gains), dtype=torch.float32, device=self.device)
        self.mean, self.std = y.mean(0), y.std(0)
        y = (y - self.mean) / self.std
        self.freq = torch.randn(3, 48, generator=g, device=self.device) * 2.0
        sizes, self.layers = [3 + 96] + [self.width] * 4 + [y.shape[1]], []
        for a, b in zip(sizes, sizes[1:]):
            w = torch.randn(self.members, a, b, generator=g, device=self.device) / a**.5
            self.layers.append((w.requires_grad_(), torch.zeros(self.members, 1, b, device=self.device, requires_grad=True)))
        # every member leaves out its own 15 % of the chips; they decide when that member has learned enough
        keep = torch.rand(self.members, n, generator=g, device=self.device) > .15
        flat = [p for layer in self.layers for p in layer]
        opt = torch.optim.AdamW(flat, lr=2e-3, weight_decay=.03)
        plan = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=self.steps)
        best, saved = torch.full((self.members,), 9e9, device=self.device), [p.detach().clone() for p in flat]
        for step in range(self.steps):
            e = ((self._forward(x + .004 * torch.randn(x.shape, generator=g, device=self.device)) - y) ** 2).mean(-1)
            loss = (e * keep).sum() / keep.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            plan.step()
            if step % 50 == 49:
                if sensors:
                    check(sensors)
                with torch.no_grad():
                    v = (((self._forward(x) - y) ** 2).mean(-1) * ~keep).sum(1) / (~keep).sum(1)
                    better = v < best
                    best = torch.where(better, v, best)
                    for s, p in zip(saved, flat):
                        s[better] = p[better]
        with torch.no_grad():
            for s, p in zip(saved, flat):
                p.copy_(s)
        return self

    def predict(self, designs):
        """Mean and spread of ln(gain)."""
        torch = self.torch
        with torch.no_grad():
            f = [self._forward(c) for c in torch.tensor(scale(designs), dtype=torch.float32, device=self.device).split(20000)]
            f = torch.cat(f, 1) * self.std + self.mean
            return f.mean(0).cpu().numpy(), f.std(0).cpu().numpy()


class Gauss:
    """Gaussian process with the same interface as the network."""

    def fit(self, designs, gains, sensors=None):
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import Matern, WhiteKernel
        self.gp = GaussianProcessRegressor(Matern([.3] * 3, nu=2.5) + WhiteKernel(1e-3), normalize_y=True, n_restarts_optimizer=1, random_state=0)
        self.gp.fit(scale(designs), np.log(gains))
        return self

    def predict(self, designs):
        parts = [self.gp.predict(c, return_std=True) for c in np.array_split(scale(designs), len(designs) // 20000 + 1)]
        return tuple(np.concatenate(v) for v in zip(*parts))


def rivals(d, g, dt):
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.neighbors import KNeighborsRegressor
    x, y, xt = scale(d), np.log(g), scale(dt)
    yield "nearest chips", KNeighborsRegressor(4, weights="distance").fit(x, y).predict(xt)
    yield "random trees", ExtraTreesRegressor(400, random_state=0, n_jobs=2).fit(x, y).predict(xt)
    yield "Gaussian process", Gauss().fit(d, g).predict(dt)[0]
    yield "always the average", np.repeat(y.mean(0)[None], len(xt), 0)


def score(p, t):
    """Typical error factor (median) and the one 90 % of the chips stay below, in percent; R2 of ln(gain)."""
    e = np.abs(np.expm1(np.abs(p - t)))
    return dict(median=100 * float(np.median(e)), p90=100 * float(np.quantile(e, .9)), r2=float(1 - ((p - t) ** 2).mean() / ((t - t.mean(0)) ** 2).mean()))


def save(key, value):
    old = json.loads(OUT.read_text()) if OUT.exists() else {}
    OUT.write_text(json.dumps({**old, key: value}, indent=1))


def test():
    d, s = dataset.load(), Sensors()
    train, held = d[d[:, 0] < TEST_FROM], d[d[:, 0] >= TEST_FROM]
    result = {}
    for n in (256, 512, len(train)):
        part = train[np.argsort(train[:, 0])][:n]
        t = time.time()
        net = Ensemble().fit(part[:, 1:4], part[:, 4:], s)
        seconds = time.time() - t
        p, spread = net.predict(held[:, 1:4])
        rows = {"deep network": score(p, np.log(held[:, 4:]))}
        for name, q in rivals(part[:, 1:4], part[:, 4:], held[:, 1:4]):
            rows[name] = score(q, np.log(held[:, 4:]))
        result[str(n)] = rows
        print(f"\ntrained on {n} chips ({seconds:.0f} s on {net.device}), tested on {len(held)}; hottest now {s.cpu()} C")
        for k, v in rows.items():
            print(f"  {k:20s} median error {v['median']:5.1f} %   90 % below {v['p90']:6.1f} %   R2 {v['r2']:.3f}")
    t = time.time()
    net.predict(np.exp(np.random.default_rng(0).uniform(np.log(LOW), np.log(HIGH), (1_000_000, 3))))
    result["seconds per million chips"] = time.time() - t
    print("one million chips:", round(result["seconds per million chips"], 2), "s")
    result["scatter"] = dict(true=np.exp(np.log(held[:, 4:]).mean(1)).tolist(), predicted=np.exp(p.mean(1)).tolist())
    save("test", result)


def propose(net, known, feature, count, rng):
    """Most promising printable chips by predicted gain plus one spread, kept apart from each other."""
    c = np.exp(rng.uniform(np.log(np.maximum(LOW, [feature, feature, 20])), np.log(HIGH), (300_000, 3)))
    m, s = net.predict(c)
    order, picked = np.argsort(-(m.mean(1) + s.mean(1))), []
    seen = scale(known)
    for i in order[:20000]:
        z = scale(c[i])
        if np.abs(seen - z).max(1).min() > .015:
            picked.append(np.round(c[i], 1))
            seen = np.vstack([seen, z])
            if len(picked) == count:
                break
    return picked


def simulate(jobs, sensors, save=lambda tag, gains: None):
    """{tag: gains of the three bands} for (tag, chip, settings), one chip after the other on the graphics card."""
    from serschip import gpu
    from serschip.chip import Chip
    out = {}
    for tag, chip, settings in jobs:
        check(sensors)
        out[tag] = gpu.gain(Chip(*chip), "film", **settings)[:3]
        save(tag, out[tag])
    return out


def average(rows):
    return np.exp(np.log(rows[:, 3:]).mean(1))


def best(rows):
    """Best mean gain among the chips a printer with this smallest line and gap can make."""
    return {str(f): float(average(rows)[rows[:, :2].min(1) >= f].max()) for f in FEATURES}


def improve(guide, pool, sensors, seed=5, rounds=4, per_feature=8):
    rng, t, history = np.random.default_rng(seed), time.time(), [dict(chips=len(pool), **best(pool))]
    for r in range(rounds):
        model = (Ensemble(steps=1500, seed=r) if guide == "network" else Gauss()).fit(pool[:, :3], pool[:, 3:], sensors)
        new = []
        for f in FEATURES:
            new += propose(model, np.vstack([pool[:, :3], *new]) if new else pool[:, :3], f, per_feature, rng)
        out = simulate([(i, c, SETTINGS) for i, c in enumerate(new)], sensors)
        pool = np.vstack([pool, [np.r_[c, out[i]] for i, c in enumerate(new)]])
        history.append(dict(chips=len(pool), **best(pool)))
        print(guide, {k: round(v, 1) for k, v in history[-1].items()}, f"{time.time() - t:.0f} s", flush=True)
    return pool, history


def spread(start=0):
    """Chips of the even sequence from this place on, without their index."""
    d = dataset.load()
    return d[np.argsort(d[:, 0])][start:, 1:]


def search(start=256):
    d = spread()
    pool, history = improve("network", d[:start], Sensors())
    even = [dict(chips=n, **best(d[:n])) for n in [h["chips"] for h in history] + [len(d)]]
    print("evenly spread chips:", even[-2], even[-1])
    np.savetxt(POOL, pool, delimiter=",", fmt="%.6g", header="line,gap,depth,g1003,g1448,g1602", comments="")
    save("search", dict(network=history, random=even))
    save("accurate", {})


def repeat(start=256, places=(0, 256, 512)):
    """Every finished run is saved at once and not repeated."""
    old = json.loads(OUT.read_text()).get("repeat", {})
    for place in places:
        for guide in ("network", "Gaussian process"):
            if f"{guide} {place}" not in old:
                old[f"{guide} {place}"] = improve(guide, spread(place)[:start], Sensors(), seed=5 + place)[1]          # other candidates too
                save("repeat", old)
        old[f"evenly spread {place}"] = [dict(chips=n, **best(spread(place)[:n])) for n in range(start, start + 129, 32)]
        save("repeat", old)


def final(top=3):
    from search import ACCURATE
    pool, name = np.loadtxt(POOL, delimiter=",", skiprows=1), lambda c: "/".join(f"{v:g}" for v in c)
    known, winners = json.loads(OUT.read_text())["accurate"], {}
    for f in FEATURES:
        ok = pool[pool[:, :2].min(1) >= f]
        winners[f] = [tuple(c) for c in ok[np.argsort(-np.log(ok[:, 3:]).mean(1))[:top], :3]]
    todo = {name(c): c for w in winners.values() for c in w if name(c) not in known}
    simulate([(k, c, ACCURATE) for k, c in todo.items()], Sensors(), lambda k, g: (known.update({k: g.tolist()}), save("accurate", known)))
    for f, w in winners.items():
        best = max(w, key=lambda c: np.log(known[name(c)]).mean())
        g = np.array(known[name(best)])
        print(f">= {f} nm: line/gap/depth {name(best)}  gains {g.round(1)}  mean x{np.exp(np.log(g).mean()):.1f}")


if __name__ == "__main__":
    cool()
    with watched(Sensors()):
        {"test": test, "search": search, "repeat": repeat, "final": final}[sys.argv[1]]()
