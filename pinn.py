"""A physics-informed neural network (PINN) for the light field of ONE chip, compared with the RCWA solver.

python pinn.py [--steps 60 300] [--seeds 1]      -> results/pinn.json

The network never sees a solved example: it is trained only to obey Maxwell's equations. The chip is cut into six boxes
(gold cap, wall and floor, air gap, resist, a thin sheet of air on top), each with its own small network; above the chip and in the glass the field
is a sum of plane waves with unknown amplitudes, so the light leaves exactly as it should. For p-polarised light (TM) the field
is infinite at sharp gold corners; the networks get the known shape of the field there as an input. Training is Gauss-Newton with damping (Levenberg-Marquardt) on fresh random points.
Straight incidence, lengths in units of 1/k0, x = 0 at the middle of a line, time convention exp(+jwt) as in rcwa.py.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch.func import jacrev, vmap
from serschip.chip import GLASS, LASER, RESIST, Chip, Flat, gold
from serschip.guard import Sensors, check, cool, watched
from serschip.rcwa import _q, solve

OUT = Path(__file__).parent / "results" / "pinn.json"
CHIP = Chip(312, 455, 93)
K0 = 2 * np.pi / LASER
WIDTH, HIDDEN = 32, 3
CALM = SHEET = 0.3                                 # softened zone around a gold corner, thickness of the air sheet: 37 nm
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
T = dict(dtype=torch.float64, device=DEVICE)
INPUTS = 6                                         # place in the box (2) and the field shapes around two gold corners (4)
SHAPES = [(INPUTS, WIDTH)] + [(WIDTH, WIDTH)] * (HIDDEN - 1) + [(WIDTH, 2)]
SIZE = sum((a + 1) * b for a, b in SHAPES) + 2 * INPUTS


def corner_shapes(x, z, c):
    """r^t cos(t phi) and r^t sin(t phi) around a corner with their slopes; both solve Laplace's equation, like the field there.
    c = corner x and z, direction into the box (cos, sin), exponent t, 0 or 1 to switch it off or on."""
    dx, dz = x - c[0], z - c[1]
    u, v = dx * c[2] + dz * c[3], dz * c[2] - dx * c[3]
    r, phi, t = torch.sqrt(u * u + v * v + 1e-16), torch.atan2(v, u), c[4]
    f, g = r**t, t * r ** (t - 1)
    a, b = torch.cos((t - 1) * phi) * g, torch.sin((t - 1) * phi) * g
    slope = lambda along, across: (along * c[2] - across * c[3], along * c[3] + across * c[2])
    (ax, az), (bx, bz) = slope(a, -b), slope(b, a)
    return c[5] * torch.stack([f * torch.cos(t * phi), f * torch.sin(t * phi)]), c[5] * torch.stack([ax, bx]), c[5] * torch.stack([az, bz])


def field(theta, p, box):
    """[u, du/dx, du/dz, laplacian u] (real, imaginary) of one network at one point; derivatives are carried through the layers.
    box = middle and 1/half-width in x, 1 if the field must be even around that middle, middle and 1/half-width in z, 2 corners."""
    x, sx, even, sz = p[0] - box[0], box[1], box[2], box[4]
    zero = torch.zeros_like(x)
    h = torch.stack([even * (2 * (x * sx) ** 2 - 1) + (1 - even) * x * sx, (p[1] - box[3]) * sz])
    hx, hz = torch.stack([even * 4 * x * sx**2 + (1 - even) * sx, zero]), torch.stack([zero, sz])
    parts = [(h, hx, hz)]
    for c in (box[5:11], box[11:17]):
        (f, fx, fz), (m, mx, mz) = corner_shapes(p[0], p[1], c), corner_shapes(2 * box[0] - p[0], p[1], c)
        parts.append((f + even * m, fx - even * mx, fz + even * mz))
    first = h, hx, hz, hl = *(torch.cat(q) for q in zip(*parts)), torch.cat([(even * 4 * sx**2)[None], zero.expand(INPUTS - 1)])
    at = 0
    for i, (a, b) in enumerate(SHAPES):
        w, v = theta[at:at + a * b].view(b, a), theta[at + a * b:at + a * b + b]
        at += (a + 1) * b
        h, hx, hz, hl = w @ h + v, w @ hx, w @ hz, w @ hl
        if i < HIDDEN:
            t = torch.tanh(h)
            d = 1 - t * t
            hl = d * hl - 2 * t * d * (hx**2 + hz**2)
            h, hx, hz = t, d * hx, d * hz
    direct = theta[at:].view(2, INPUTS)                              # straight path from the inputs to the answer
    return torch.cat([y + direct @ y0 for y, y0 in zip((h, hx, hz, hl), first)])


def times(a, slot, scale=1.0):
    """Two real rows that multiply entry `slot` (0 u, 1 du/dx, 2 du/dz, 3 laplacian) by the complex number a."""
    m = np.zeros((2, 8))
    m[:, 2 * slot:2 * slot + 2] = [[a.real, -a.imag], [a.imag, a.real]]
    return m * scale


class Problem:
    """Regions, their boxes (x0, x1, z0, z1), and the faces between them, in units of 1/k0."""

    def __init__(self, chip, pol, orders=20):
        eg, self.tm, self.chip, self.pol = complex(gold(LASER)), pol == "TM", chip, pol
        half_period, t = chip.period / 2 * K0, chip.metal * K0
        self.g, self.top = 2 * np.pi / (chip.period * K0), 0.0            # top = height where the plane waves take over
        if isinstance(chip, Flat):
            self.eps, self.boxes = [eg], [(0, 0, half_period, -t, 0)]
            faces = [("top", 0, "z", 0, 0, half_period), (0, "glass", "z", -t, 0, half_period)]
            orders, corners = 1, []
        else:
            h, a, w = chip.depth * K0, chip.line / 2 * K0, half_period
            b, f, self.top = a + chip.side * t, -(h + t), SHEET
            corners = [(b, 0.0, eg / 1.0), (a, -t, eg / RESIST), (b, -h, eg / 1.0), (a, f, eg * 2 / (RESIST + GLASS))]
            self.eps = [eg, eg, eg, 1.0 + 0j, RESIST + 0j, 1.0 + 0j]  # 0 cap, 1 wall, 2 floor, 3 air gap, 4 resist, 5 air on top
            self.boxes = [(0, 0, b, -t, 0), (1, a, b, -h, -t), (2, a, w, f, -h), (3, b, w, -h, 0), (4, 0, a, f, -t), (5, 0, w, 0, SHEET)]
            faces = [("top", 5, "z", SHEET, 0, w), (5, 0, "z", 0, 0, b), (5, 3, "z", 0, b, w), (0, 3, "x", b, -t, 0), (1, 3, "x", b, -h, -t),
                     (0, 1, "z", -t, a, b), (0, 4, "z", -t, 0, a), (4, 1, "x", a, -h, -t), (1, 2, "z", -h, a, b),
                     (3, 2, "z", -h, b, w), (4, 2, "x", a, f, -h), (4, "glass", "z", f, 0, a), (2, "glass", "z", f, a, w)]
        self.faces, self.m, inner = faces, np.arange(orders + 1), []
        for _, x0, x1, z0, z1 in self.boxes:                         # mirror planes: x = 0 and x = half a period
            mirror = 0.0 if x0 == 0 else half_period if x1 == half_period else None
            inner.append([(x0 + x1) / 2, 2 / (x1 - x0), 0.0] if mirror is None else [mirror, 1 / (x1 - x0), 1.0])
            inner[-1] += [(z0 + z1) / 2, 2 / (z1 - z0)]
            near = [c for c in corners if x0 - 1e-9 < c[0] < x1 + 1e-9 and z0 - 1e-9 < c[1] < z1 + 1e-9]
            for x, z, ratio in near:
                into = np.array([(abs(x - x0) < 1e-9) * 1.0 - (abs(x - x1) < 1e-9), (abs(z - z0) < 1e-9) * 1.0 - (abs(z - z1) < 1e-9)])
                k = -ratio.real                                      # square corner between gold and a dielectric: tan(3a) = k tan(a), a = pi t / 4
                inner[-1] += [x, z, *into / np.hypot(*into), 4 / np.pi * np.arctan(np.sqrt((k - 3) / (3 * k - 1))), float(self.tm)]
            inner[-1] += [9.0, 9.0, 1.0, 0.0, 1.0, 0.0] * (2 - len(near))
        self.inner = torch.tensor(inner, **T)
        self.corners = np.array([c[:2] for c in corners])
        kx = self.m * self.g
        self.q = {"top": _q(1.0, kx), "glass": _q(GLASS, kx)}
        self.nc = 4 * len(self.m)

    def flux(self, side):
        e = {"top": 1.0, "glass": GLASS}[side] if isinstance(side, str) else self.eps[side]
        return 1 / complex(e) if self.tm else 1 + 0j

    def waves(self, side, x, axis):
        """Value or z-derivative of the plane waves at the outer faces; columns = amplitudes (real, imaginary)."""
        c = np.cos(np.outer(x, self.m * self.g)) + 0j
        if axis:
            c = c * (-self.q["top"] if side == "top" else self.q["glass"])
        out = np.zeros((len(x), 2, self.nc))
        at = 0 if side == "top" else self.nc // 2
        n = len(self.m)
        out[:, 0, at:at + n], out[:, 0, at + n:at + 2 * n] = c.real, -c.imag
        out[:, 1, at:at + n], out[:, 1, at + n:at + 2 * n] = c.imag, c.real
        return out

    def calm(self, p, power):
        """Weight that falls to zero at the corners, where the true field of sharp gold is infinite (p-polarised light)."""
        if not (self.tm and len(self.corners)):
            return np.ones(len(p))
        d = np.sqrt(((p[:, None] - self.corners[None]) ** 2).sum(-1).min(1))
        return np.minimum(1, d / CALM) ** power

    def sample(self, rng, inside=1000, face=80):
        """Random points and the linear rules that turn network outputs into residuals. Half of the points crowd towards the edges."""
        def crowd(a, b, n):
            u = rng.random(n)
            return a + (b - a) * np.where(rng.random(n) < .5, u, .5 - .5 * np.cos(np.pi * u))
        groups, row, waves, rhs = [], 0, [], []
        area = np.array([(x1 - x0) * (z1 - z0) for _, x0, x1, z0, z1 in self.boxes])
        weight = np.sqrt(area)
        for (r, x0, x1, z0, z1), n in zip(self.boxes, np.maximum(60, (inside * weight / weight.sum()).astype(int))):
            p, e = np.stack([crowd(x0, x1, n), crowd(z0, z1, n)], 1), self.eps[r]
            rule = (times(1 + 0j, 3) + times(e, 0)) * np.sqrt((x1 - x0) * (z1 - z0) / n) / abs(e) ** .5
            groups.append((r, p, rule * self.calm(p, 1.5)[:, None, None], row + np.arange(2 * n).reshape(n, 2)))
            row += 2 * n
        for left, right, axis, at, a, b in self.faces:
            n = max(20, int(face * (b - a) ** .5))
            s, const = crowd(a, b, n), np.full(n, at)
            p = np.stack([s, const] if axis == "z" else [const, s], 1)
            idx, w = row + np.arange(4 * n).reshape(n, 4), 4 * np.sqrt((b - a) / n)
            fluxes = self.flux(left), self.flux(right)
            size = 1 / max(abs(f) for f in fluxes) ** .5
            soft = np.stack([np.ones(n)] * 2 + [self.calm(p, .75)] * 2, 1)
            for side, sign, f in ((left, w, fluxes[0]), (right, -w, fluxes[1])):
                if isinstance(side, str):
                    v, d = self.waves(side, s, 0), self.waves(side, s, 1)
                    d = np.einsum("ij,njk->nik", np.array([[f.real, -f.imag], [f.imag, f.real]]), d) * size
                    waves.append((idx, sign * soft[:, :, None] * np.concatenate([v, d], 1)))
                    if side == "top":                                # incident wave exp(+jz)
                        i, di = np.exp(1j * at), 1j * np.exp(1j * at) * f * size
                        rhs.append((idx, sign * soft * np.array([i.real, i.imag, di.real, di.imag])))
                else:
                    rule = np.concatenate([times(1 + 0j, 0), times(f, 2 if axis == "z" else 1, size)])
                    groups.append((side, p, sign * soft[:, :, None] * rule, idx))
            row += 4 * n
        A, c = np.zeros((row, self.nc)), np.zeros(row)
        for idx, m in waves:
            A[idx.ravel()] += m.reshape(-1, self.nc)
        for idx, v in rhs:
            c[idx] += v
        return [(r, torch.tensor(p, **T), torch.tensor(k, **T), torch.tensor(i, device=DEVICE)) for r, p, k, i in groups], torch.tensor(A, **T), torch.tensor(c, **T)

    def residual(self, theta, amp, batch):
        groups, A, c = batch
        out = c + A @ amp
        for r, p, k, i in groups:
            f = vmap(field, (None, 0, None))(theta[r], p, self.inner[r])
            out = out.index_add(0, i.reshape(-1), torch.einsum("nij,nj->ni", k, f).reshape(-1))
        return out

    def jacobian(self, theta, batch):
        """For every network the rows it touches and its matrix (rows x weights); the plane-wave amplitudes come last."""
        groups, A, _ = batch
        rule = lambda t, p, k, box: k @ field(t, p, box)
        out = []
        for net in range(len(self.eps)):
            mine = [(vmap(jacrev(rule), (None, 0, 0, None))(theta[r], p, k, self.inner[r]).reshape(-1, SIZE), i.reshape(-1)) for r, p, k, i in groups if r == net]
            out.append((torch.cat([i for _, i in mine]), torch.cat([j for j, _ in mine])))      # a row meets a network only once
        rows = torch.nonzero(A.abs().sum(1))[:, 0]
        return out + [(rows, A[rows])]

    def train(self, steps=400, seed=0, sensors=None, log=50, **points):
        rng, gen = np.random.default_rng(seed), torch.Generator("cpu").manual_seed(seed)
        parts = []
        for _ in self.eps:
            for i, (a, b) in enumerate(SHAPES):
                parts += [(torch.randn(a * b, generator=gen, dtype=torch.float64) / a**.5 * (1.5 if i == 0 else 1)), (torch.rand(b, generator=gen, dtype=torch.float64) * 2 - 1) * (i < HIDDEN)]
            parts.append(torch.zeros(2 * INPUTS, dtype=torch.float64))
        theta = torch.cat(parts).to(DEVICE).view(len(self.eps), SIZE)
        amp, damp, history, self.progress, start = torch.zeros(self.nc, **T), 1e-3, [], [], time.time()
        for step in range(steps):
            if sensors:
                check(sensors)
            with torch.no_grad():
                batch = self.sample(rng, **points)
                r = self.residual(theta, amp, batch)
                loss = float(r @ r)
                J = self.jacobian(theta, batch)
                gram = torch.zeros(len(r), len(r), **T)
                for i, j in J:
                    gram[i[:, None], i] += j @ j.T
                for _ in range(8):
                    y = torch.cholesky_solve(r[:, None], torch.linalg.cholesky(gram + damp * torch.eye(len(r), **T)))[:, 0]
                    moved = theta - torch.stack([j.T @ y[i] for i, j in J[:-1]]), amp - J[-1][1].T @ y[J[-1][0]]
                    r2 = self.residual(*moved, batch)
                    new = float(r2 @ r2)
                    if new < loss:
                        (theta, amp), damp = moved, max(damp / 3, 1e-13)
                        break
                    damp *= 6
            history.append(loss)
            if log and (step % log == 0 or step == steps - 1):
                e = self.compare(theta, amp)
                self.progress.append((step, round(time.time() - start, 1), e["field"]))
                print(f"  {self.pol} step {step:4d}  loss {loss:.2e}  damping {damp:.0e}  field error {100 * e['field']:.3g} %  {time.time() - start:.0f} s", flush=True)
        return theta, amp, history, time.time() - start

    def reflected(self, amp):
        """Amplitudes of the reflected orders 0, 1, 2 ... at the top of the lines, as cosines around the middle of a line."""
        a, n = amp.cpu().numpy(), len(self.m)
        return (a[:n] + 1j * a[n:2 * n]) * np.exp(self.q["top"] * self.top)

    def reference(self, half_orders=60):
        R, _, _, m = solve(LASER, self.chip.period, self.chip.layers(gold(LASER), 1.0), 1.0, GLASS, 0.0, half_orders, self.pol)
        c = np.array([R[m == k][0] * (-1.0) ** k * (1 if k == 0 else 2) for k in self.m])
        return c

    def above(self, c, theta=None):
        """Field components at 5-100 nm above the chip, where the sample is; inside the air sheet from its network if theta is given."""
        z, x = np.linspace(5, 100, 20) * K0, np.linspace(0, np.pi / self.g, 80)
        n = len(c)
        up, wave = np.exp(-np.outer(z, self.q["top"][:n])) * c, np.outer(self.m[:n] * self.g, x)
        inc = np.exp(1j * z)[:, None]
        u, ux = inc + up @ np.cos(wave), -(up * self.m[:n] * self.g) @ np.sin(wave)
        uz = 1j * inc - (up * self.q["top"][:n]) @ np.cos(wave)
        if theta is not None and self.top:
            low = z < self.top
            p = torch.tensor(np.stack(np.meshgrid(x, z[low]), -1).reshape(-1, 2), **T)
            with torch.no_grad():
                f = vmap(field, (None, 0, None))(theta[-1], p, self.inner[-1]).cpu().numpy()
            u[low], ux[low], uz[low] = ((f[:, 2 * k] + 1j * f[:, 2 * k + 1]).reshape(low.sum(), -1) for k in range(3))
        return np.stack([uz, ux]) if self.tm else u[None]

    def compare(self, theta, amp):
        truth = self.reference()
        a, b = self.above(self.reflected(amp), theta), self.above(truth)
        ia, ib, r = (abs(a) ** 2).sum(0), (abs(b) ** 2).sum(0), self.reflected(amp)[0]
        return dict(field=float(np.sqrt((abs(a - b) ** 2).sum() / (abs(b) ** 2).sum())), mean_intensity=float(ia.mean()),
                    mean_intensity_rcwa=float(ib.mean()), reflection=float(abs(r) ** 2), reflection_rcwa=float(abs(truth[0]) ** 2))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--steps", type=int, nargs=2, default=[60, 300], metavar=("TE", "TM"))
    a.add_argument("--seeds", type=int, default=1)
    cool()
    a, s, result = a.parse_args(), Sensors(), {"chip": [CHIP.line, CHIP.gap, CHIP.depth], "weights": 6 * SIZE}
    for pol, steps in zip(("TE", "TM"), a.steps):
        p = Problem(CHIP, pol)
        t = time.time()
        truth = p.reference()
        seconds = time.time() - t
        check_rcwa = p.above(p.reference(90))
        own = float(np.sqrt((abs(p.above(truth) - check_rcwa) ** 2).sum() / (abs(check_rcwa) ** 2).sum()))
        runs = []
        for seed in range(a.seeds):
            theta, amp, history, trained = p.train(steps, seed, s, log=20)
            runs.append(dict(**p.compare(theta, amp), seconds=trained, progress=p.progress, loss=history[::10]))
        result[pol] = dict(runs=runs, rcwa_seconds=seconds, rcwa_field_change_60_to_90_orders=own)
        print(pol, {k: v for k, v in runs[-1].items() if k not in ("loss", "progress")}, f"RCWA {seconds:.3f} s, own uncertainty {100 * own:.2g} %, CPU {s.cpu()} C")
        OUT.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    with watched(Sensors()):
        main()
