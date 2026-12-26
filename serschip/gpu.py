"""The same rigorous coupled-wave analysis as rcwa.py, written for the graphics card.

Eigenvalues are slow on a GPU, so the layers are solved without them: a very thin slice is written as a power series and
doubled until it is as thick as the layer (products and linear systems only). All colours, light directions and both
polarisations of a chip are solved together. 64-bit numbers throughout. Conventions as in rcwa.py.
"""
import ctypes
import numpy as np
import torch
from .chip import BANDS, GLASS, LASER, SAMPLES, Flat, X, angles, gold, raman, stokes
from .rcwa import _q, toeplitz
from .zigzag import Solver

try:                                                                   # let the CPU sleep, not spin, while the graphics card works
    _cuda = ctypes.WinDLL("nvcuda")
    _cuda.cuInit(0), _cuda.cuDevicePrimaryCtxSetFlags_v2(0, 4)
except (AttributeError, OSError):
    pass
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
COTH = (1, 1 / 3, -1 / 45, 2 / 945, -1 / 4725, 2 / 93555)               # x coth x and x / sinh x in powers of x^2
CSCH = (1, -1 / 6, 7 / 360, -31 / 15120, 127 / 604800, -73 / 3421440)


def tensor(a):
    return torch.as_tensor(np.asarray(a, complex), device=DEVICE)


def diagonal(v):
    return torch.diag_embed(tensor(v))


def slab(M, Q, d):
    """A layer without eigenvalues. Inside it dU/dz = -P S and dS/dz = -N U; M = 1/P, Q = P N, d = thickness * k0 (real tensor).
    Returns a, b with S_top = a U_top - b U_bottom and S_bottom = b U_top - a U_bottom."""
    eye = torch.eye(Q.shape[-1], dtype=Q.dtype, device=Q.device)
    doublings = max(0, int(np.ceil(np.log2(float((Q.abs().sum(-1).amax(-1).sqrt() * d).max()) / .5))))
    d = (d / 2**doublings)[..., None, None]
    Q = Q * d**2
    a, b = COTH[-1] * eye, CSCH[-1] * eye
    for u, v in zip(COTH[-2::-1], CSCH[-2::-1]):
        a, b = u * eye + Q @ a, v * eye + Q @ b
    a, b = M @ a / d, M @ b / d
    for _ in range(doublings):
        c = b @ torch.linalg.solve(2 * a, b)
        a, b = a - c, c
    return a, b


class Stack:
    """Solves all given (wavelength, sine of the angle, TM?) at once. layers_of(wavelength) as in rcwa.solve.
    R = reflected amplitudes; interface(i) = fields at the lower face of layer i - 1 = upper face of layer i."""

    def __init__(self, period, layers_of, wavelength, sine, tm, eps_top, eps_bottom, half_orders):
        lam, sine, self.tm = np.asarray(wavelength, float), np.asarray(sine, float), np.asarray(tm, bool)
        self.m = m = np.arange(-half_orders, half_orders + 1)
        self.n, self.k0 = np.sqrt(eps_top), 2 * np.pi / lam
        self.kx = kx = self.n * sine[:, None] + m * lam[:, None] / period
        colours, which = np.unique(lam, return_inverse=True)
        stacks = [layers_of(w) for w in colours]
        thick = np.array([t for t, _, _ in stacks[0]])
        E = tensor([[toeplitz(seg, back, m) for _, seg, back in s] for s in stacks])
        A = tensor([[toeplitz([(a, b, 1 / e) for a, b, e in seg], 1 / back, m) for _, seg, back in s] for s in stacks])
        eye = torch.eye(len(m), dtype=torch.complex128, device=DEVICE)
        self.inverse, inverse_a = torch.linalg.solve(E, eye.expand_as(E))[which], torch.linalg.solve(A, eye.expand_as(A))[which]
        p, k = torch.as_tensor(self.tm, device=DEVICE)[:, None, None, None], tensor(kx)[:, None, :, None]
        # S = field along the surface, z downwards in units of 1/k0
        N = torch.where(p, k * self.inverse * k.transpose(-1, -2) - eye, diagonal(kx**2)[:, None] - E[which])
        M, P = torch.where(p, A[which], eye), torch.where(p, inverse_a, eye)
        a, b = slab(M, P @ N, torch.as_tensor(self.k0[:, None] * thick, device=DEVICE))
        v = lambda eps: _q(eps, kx) / np.where(self.tm, eps, 1)[:, None]
        Y, self.Y, self.down = diagonal(v(eps_bottom)), [], []
        for i in reversed(range(len(thick))):
            self.Y.insert(0, Y)
            t = torch.linalg.solve(Y + a[:, i], b[:, i])
            Y = a[:, i] - b[:, i] @ t
            self.down.insert(0, t)
        self.Y.insert(0, Y)
        first, inc = diagonal(v(eps_top)), tensor(np.broadcast_to(m == 0, kx.shape))[..., None]
        self.R = torch.linalg.solve(first + Y, (first - Y) @ inc)[..., 0]
        self.U = [self.R + inc[..., 0]]
        for t in self.down:
            self.U.append((t @ self.U[-1][..., None])[..., 0])

    def at_interface(self, i, x, layer):
        """|E|^2 at the places x (units of the period) of interface i, which must lie in the same material as `layer` there."""
        wave = tensor(np.exp(-2j * np.pi * np.outer(self.m, x)))
        U, tm = self.U[i], torch.as_tensor(self.tm, device=DEVICE)[:, None]
        along = (self.Y[i] @ U[..., None])[..., 0] @ wave * self.n
        across = (self.inverse[:, layer] @ (tensor(self.kx) * U)[..., None])[..., 0] @ wave * self.n
        return torch.where(tm, along.abs() ** 2 + across.abs() ** 2, (U @ wave).abs() ** 2)

    def above(self, x, z):
        """|E|^2 at heights z above the chip: (case, z, x)."""
        wave, q = tensor(np.exp(-2j * np.pi * np.outer(self.m, x))), _q(self.n**2, self.kx)
        c = np.sqrt(self.n**2 - self.kx[:, self.m == 0] ** 2)
        up = tensor(np.exp(-self.k0[:, None, None] * z[:, None] * q[:, None])) * self.R[:, None]
        inc = tensor(np.exp(1j * self.k0[:, None] * c * z)[..., None] * (self.m == 0))
        k, tm = tensor(self.kx)[:, None], torch.as_tensor(self.tm, device=DEVICE)[:, None, None]
        ex, ez = (inc * tensor(c)[..., None] + up * tensor(1j * q)[:, None]) @ wave / self.n, ((inc + up) * k) @ wave / self.n
        return torch.where(tm, ex.abs() ** 2 + ez.abs() ** 2, ((inc + up) @ wave).abs() ** 2)


_flat = {}


def gain(chip, sample="cell", bands=BANDS, na=0.2, count=9, orders=14):
    """Same number as chip.gain, computed on the graphics card."""
    key = (sample, bands, na, count, orders)
    if key not in _flat:
        _flat[key] = raman(Flat(), sample, bands, na, count, orders)
    n, z = SAMPLES[sample]
    colours = [LASER] + [stokes(b) for b in bands]
    cone = [(max(s, 1e-6), w, s < 1e-9) for s, w in angles(na, n, count)]
    cases = [(lam, s, tm) for lam in colours for tm in (False, True) for s, _, _ in cone]
    stack = Stack(chip.period, lambda lam: chip.layers(gold(lam), n**2), *zip(*cases), n**2, GLASS, max(16, int(np.ceil(orders * chip.period / LASER))))
    f = stack.above(X, z).reshape(len(colours), 2, len(cone), len(z), len(X)).mean(1)
    weight = torch.tensor([w for _, w, _ in cone], dtype=torch.float64, device=DEVICE)[:, None, None]
    once = torch.tensor([float(o) for _, _, o in cone], dtype=torch.float64, device=DEVICE)[:, None, None]
    mirrored = torch.roll(f.flip(-1), 1, -1)
    maps = (weight * (f + (1 - once) * mirrored)).sum(1)
    signal = [float((maps[0] * maps[i + 1]).mean()) for i in range(len(bands))] + [float((maps[0] ** 2).mean())]
    return np.array(signal) / _flat[key]


class Zigzags(Solver):
    """zigzag.Solver with the layers and the final system solved on the graphics card."""

    def through(self, layers, Y):
        Y = tensor(Y)
        for thickness, segments, background in reversed(layers):
            P, Q = (tensor(m) for m in self.matrices(segments, background))
            a, b = slab(torch.linalg.inv(P), P @ Q, torch.tensor(self.k0 * thickness, dtype=torch.float64, device=DEVICE))
            t = torch.linalg.solve(Y + a, b)
            Y = a - b @ t
            self.down.append(t)
        return Y

    def pass_down(self, part, U):
        return (part @ tensor(U)).cpu().numpy()

    def respond(self):
        W, V, e, h = (tensor(m) for m in (self.W1, self.V1, self.e_inc, self.h_inc))
        return torch.linalg.solve(V + self.Y @ W, -(self.Y @ e + h)).cpu().numpy()
