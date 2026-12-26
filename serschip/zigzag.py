"""Zigzag lines: coupled-wave analysis in sheared coordinates x' = x - s(y), where the lines become straight.

s(y) is a triangle wave with slope +-a, so the metal walls stay at constant x' and Li's rules apply exactly there; the
shear enters only through the matrix S (Fourier matrix of s'(y)). Same time convention and layer format as rcwa.py.
Fields are (Ex, Ey) with H scaled so that curl E = k0 H and curl H = k0 eps E.
"""
from dataclasses import dataclass
import numpy as np
from .chip import BANDS, GLASS, LASER, SAMPLES, Chip, Flat, gold, stokes
from .rcwa import toeplitz


@dataclass(frozen=True)
class Zigzag:
    chip: Chip                 # line and gap are measured across the line
    angle: float = 0.0         # tilt of the segments, degrees
    length: float = 1000.0     # period along y, nm

    @property
    def slope(self):
        return float(np.tan(np.radians(self.angle)))

    @property
    def px(self):
        return self.chip.period * float(np.hypot(1, self.slope))


def _line_integral(c0, c1, y0, y1):
    """Integral of exp(2j pi (c0 + c1 y)) from y0 to y1."""
    return (y1 - y0) * np.exp(2j * np.pi * (c0 + c1 * (y0 + y1) / 2)) * np.sinc(c1 * (y1 - y0))


class Solver:
    """tilt=True keeps one slope everywhere: straight lines turned by the angle (used as a test)."""

    def __init__(self, wavelength, px, py, slope, layers, eps_top, eps_bottom, kx0, ky0, mx, ny, tilt=False):
        self.k0, self.eps_top, self.kx0, self.ky0 = 2 * np.pi / wavelength, eps_top, kx0, ky0
        self.m, self.n = np.arange(-mx, mx + 1), np.arange(-ny, ny + 1)
        self.px, self.py, self.slope, self.tilt = px, py, slope, tilt
        nx, nn = len(self.m), len(self.n)
        d = np.subtract.outer(self.n, self.n)
        up = _line_integral(0, d, 0, .5) - _line_integral(0, d, .5, 1)          # +1 on the first half, -1 on the second
        s = slope * (np.eye(nn) if tilt else up)
        self.s = s
        self.kx, self.ky = np.repeat(kx0 + self.m * wavelength / px, nn), np.tile(ky0 + (slope * kx0 if tilt else 0) + self.n * wavelength / py, nx)
        self.sizes = nx, nn

        self.W1, self.V1, self.q1 = self.uniform(eps_top)
        W2, V2, _ = self.uniform(eps_bottom)
        self.down = []
        self.Y2 = np.linalg.solve(W2.T, V2.T).T
        self.Y = self.through(layers, self.Y2)

    @staticmethod
    def modes(P, Q):
        q2, W = np.linalg.eig(P @ Q)
        q = np.sqrt(q2 + 0j)
        q = np.where(abs(q.real) > 1e-7 * abs(q), np.where(q.real < 0, -q, q), np.where(q.imag < 0, -q, q))
        return W, Q @ W / q, q

    def uniform(self, eps):
        """Uniform regions do not mix the x orders: solve order by order."""
        (nx, nn), (P, Q) = self.sizes, self.matrices([], eps)
        W, V, q = np.zeros_like(P, complex), np.zeros_like(P, complex), np.zeros(len(P), complex)
        for i in range(nx):
            j = np.r_[i * nn:(i + 1) * nn, (nx + i) * nn:(nx + i + 1) * nn]
            W[np.ix_(j, j)], V[np.ix_(j, j)], q[j] = self.modes(P[np.ix_(j, j)], Q[np.ix_(j, j)])
        return W, V, q

    def matrices(self, segments, background):
        """P and Q of a layer: dE/dz = -P H and dH/dz = -Q E for the components in the plane, z upwards in units of 1/k0."""
        (nx, nn), s, kx, ky = self.sizes, self.s, self.kx[:, None], self.ky[:, None]
        eps1 = toeplitz(segments, background, self.m)
        inv1 = np.linalg.inv(toeplitz([(a, b, 1 / e) for a, b, e in segments], 1 / background, self.m))
        one, two, b = np.eye(nx), np.eye(nn), np.eye(nn) + s @ s
        sbs, KxKy, S, Ei = s @ np.linalg.inv(b) @ s, np.diag(self.kx * self.ky), np.kron(one, s), np.kron(np.linalg.inv(eps1), two)
        P = np.block([[kx * Ei * self.ky - S, np.eye(nx * nn) - kx * Ei * self.kx], [ky * Ei * self.ky - np.kron(one, b), S - ky * Ei * self.kx]])
        Q = np.block([[KxKy - np.kron(inv1, s), np.kron(eps1, two - sbs) + np.kron(inv1, sbs) - np.diag(self.kx**2)],
                      [np.diag(self.ky**2) - np.kron(inv1, b), np.kron(inv1, s) - KxKy]])
        return P, Q

    def through(self, layers, Y):
        """Carries Y (H = -Y E) from the lower face of the layers to the upper one."""
        eye = np.eye(len(Y))
        for thickness, segments, background in reversed(layers):
            W, V, q = self.modes(*self.matrices(segments, background)) if segments else self.uniform(background)
            X = np.exp(-self.k0 * q * thickness)
            YW = Y @ W
            G = np.linalg.solve(V + YW, V - YW)
            Pm = X[:, None] * G * X
            top = W @ (eye + Pm)
            Y = np.linalg.solve(top.T, (V @ (eye - Pm)).T).T
            self.down.append((top, W @ ((eye + G) * X)))
        return Y

    def incident(self):
        """Two plane waves of unit intensity: electric field nearest to x and to y. Physical (E, H), shape (3, 2)."""
        n = np.sqrt(self.eps_top)
        k = np.array([self.kx0, self.ky0, np.sqrt(self.eps_top - self.kx0**2 - self.ky0**2)]) / n
        ex = np.array([1, 0, 0]) - k[0] * k
        ex /= np.linalg.norm(ex)
        E = np.stack([ex, np.cross(k, ex)], 1)
        return E, -1j * n * np.cross(k, E, axisa=0, axisb=0).T

    def shift(self, y):
        """s(y) in nm; y in periods."""
        y = np.asarray(y) % 1
        return self.slope * self.py * np.where(y < .5, y - .25, .75 - y) * (not self.tilt)

    def reflect(self):
        nx, nn = self.sizes
        a = -self.kx0 * self.k0 / (2 * np.pi)                       # exp(-j k0 kx0 s(y)) = exp(2j pi a s)
        c = a * self.slope * self.py
        if self.tilt:
            g = (self.n == 0).astype(complex)                      # one slope: the phase is already in ky
        else:
            g = _line_integral(-c / 4, self.n + c, 0, .5) + _line_integral(3 * c / 4, self.n - c, .5, 1)
        E, H = self.incident()
        pad = lambda v: np.kron((self.m == 0)[:, None], v)
        f = lambda F: np.vstack([pad(np.outer(g, F[0])), pad(np.outer(g, F[1]) + np.outer(self.s @ g, F[0]))])
        self.e_inc, self.h_inc = f(E), f(H)
        return self.respond()

    def respond(self):
        return np.linalg.solve(self.V1 + self.Y @ self.W1, -(self.Y @ self.e_inc + self.h_inc))

    def fluxes(self):
        """Power going down for both waves: incident, just above the structure, just below it."""
        flux = lambda e, h: (np.split(e, 2)[0] * np.conj(1j * np.split(h, 2)[1]) - np.split(e, 2)[1] * np.conj(1j * np.split(h, 2)[0])).real.sum(0)
        r = self.reflect()
        U = self.e_inc + self.W1 @ r
        inc, above = flux(self.e_inc, self.h_inc), flux(U, self.h_inc + self.V1 @ r)
        for part in reversed(self.down):
            U = self.pass_down(part, U)
        return inc, above, flux(U, -self.Y2 @ U)

    def pass_down(self, part, U):
        return part[1] @ np.linalg.solve(part[0], U)

    def intensity(self, x, y, z):
        """|E|^2 for both incident waves, shape (2, z, y, x'); z = height above the lines in nm."""
        nx, nn = self.sizes
        r, N = self.reflect(), nx * nn
        ew, hw = self.W1, self.V1
        S = np.kron(np.eye(nx), self.s)
        ez = (-1j * self.kx[:, None] * hw[N:] + 1j * self.ky[:, None] * hw[:N]) / self.eps_top
        parts = ew[:N], ew[N:] - S @ ew[:N], ez
        px, py = np.exp(-2j * np.pi * np.outer(self.m, x)), np.exp(-2j * np.pi * np.outer(self.n, y))
        E0, _ = self.incident()
        kz = np.sqrt(self.eps_top - self.kx0**2 - self.ky0**2)
        shift = np.exp(-1j * self.k0 * self.kx0 * self.shift(y))
        decay = np.exp(-self.k0 * np.outer(z, self.q1))
        out = np.zeros((2, len(z), len(y), len(x)))
        for p in range(2):
            for c in range(3):
                f = ((decay * r[:, p]) @ parts[c].T).reshape(len(z), nx, nn)
                f = np.einsum("zmn,mx,ny->zyx", f, px, py, optimize=True)
                f = f + (E0[c, p] * np.exp(1j * self.k0 * kz * z))[:, None, None] * shift[None, :, None]
                out[p] += abs(f) ** 2
        return out


X, Y = np.arange(32) / 32, np.arange(16) / 16


def cone(na, radii=3, turns=4):
    """Directions (kx0, ky0, weight) in one quarter of a filled light cone; the other quarters follow from symmetry."""
    if na == 0:
        return [(0.0, 0.0, 1.0)]
    t, w = np.polynomial.legendre.leggauss(radii)
    return [(na * np.sqrt((1 + a) / 2) * np.cos(p), na * np.sqrt((1 + a) / 2) * np.sin(p), b / 2 / turns)
            for a, b in zip(t, w) for p in (np.arange(turns) + .5) * np.pi / 2 / turns]


def quarter_map(wavelength, shape, sample, kx0, ky0, orders=12, ny=4, loss=1.0, local=False, solver=Solver):
    """Intensity (2 polarisations, z, y, x') averaged over the four mirror directions (+-kx0, +-ky0).
    local=True: every segment is treated as endless straight lines turned by the angle (no corners); one y point is enough."""
    n, z = SAMPLES[sample]
    flat = isinstance(shape.chip, Flat)
    straight = flat or shape.angle == 0
    mx = 0 if flat else max(10, int(np.ceil(orders * shape.px / LASER)))
    if local:
        g = [solver(wavelength, shape.px, shape.length, s * shape.slope, shape.chip.layers(gold(wavelength, loss), n**2), n**2, GLASS,
                    kx0, ky0, mx, 0, tilt=True).intensity(X, Y[:1], z) for s in (1, -1)]
        g = (g[0] + g[1]) / 2                             # +angle seen by ky0 is -angle seen by -ky0
        return (g + np.roll(g[..., ::-1], 1, axis=3)) / 2
    f = solver(wavelength, shape.px, shape.length, shape.slope, shape.chip.layers(gold(wavelength, loss), n**2), n**2, GLASS,
               kx0, ky0, mx, 0 if straight else ny).intensity(X, Y, z)
    f = (f + np.roll(f[:, :, ::-1], 1, axis=2)) / 2                                             # mirror y -> -y
    return (f + np.roll(np.roll(f[..., ::-1], 1, axis=3), len(Y) // 2, axis=2)) / 2             # x -> -x with half a zigzag


def combine(maps, bands=BANDS):
    """maps[wavelength] = cone-averaged intensity. Raman signal per band for laser light polarised along x, along y, and mixed."""
    pump = maps[LASER]
    return np.array([[(p * maps[stokes(b)].mean(0)).mean() for b in bands] for p in (pump[0], pump[1], pump.mean(0))])
