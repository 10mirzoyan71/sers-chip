"""Rigorous coupled-wave analysis of a 1D grating (light in the plane across the lines), TE and TM.

Time convention exp(+jwt): a lossy index is n - jk. Lengths in nm. Li's factorisation rules for TM.
A layer is (thickness, [(x0, x1, eps), ...], eps_background) with x in units of the period.
"""
import numpy as np


def toeplitz(segments, background, orders):
    d = np.subtract.outer(orders, orders)
    out = background * np.eye(len(orders), dtype=complex)
    for x0, x1, value in segments:
        w = x1 - x0
        out += (value - background) * w * np.sinc(d * w) * np.exp(1j * np.pi * d * (x0 + x1))
    return out


def _q(eps, kx):
    """j*kz of a uniform medium: decaying (Re > 0) or travelling away (Im > 0)."""
    kz = np.sqrt(eps - kx**2 + 0j)
    return 1j * np.where(kz.imag > 0, -kz, kz)


def solve(wavelength, period, layers, eps_top, eps_bottom, sin_angle, half_orders, pol):
    """Reflected and transmitted amplitudes (Ey for TE, Hy for TM; incident = 1)."""
    m = np.arange(-half_orders, half_orders + 1)
    n_top = np.sqrt(eps_top)
    k0, kx = 2 * np.pi / wavelength, n_top * sin_angle + m * wavelength / period
    eye, tm = np.eye(len(m)), pol == "TM"
    v = lambda eps: _q(eps, kx) / (eps if tm else 1)
    Y = np.diag(v(eps_bottom))          # S = -Y U at the lower face
    down = []
    for thickness, segments, background in reversed(layers):
        E = toeplitz(segments, background, m)
        if tm:
            A = toeplitz([(a, b, 1 / e) for a, b, e in segments], 1 / background, m)
            q2, W = np.linalg.eig(np.linalg.solve(A, kx[:, None] * np.linalg.solve(E, np.diag(kx)) - eye))
        else:
            q2, W = np.linalg.eig(np.diag(kx**2) - E)
        q = np.sqrt(q2 + 0j)
        q = np.where(q.real < 0, -q, q)
        V = (A @ W if tm else W) * q
        X = np.exp(-k0 * q * thickness)
        YW = Y @ W
        G = np.linalg.solve(V + YW, V - YW)
        P = X[:, None] * G * X
        top = W @ (eye + P)
        Y = np.linalg.solve(top.T, (V @ (eye - P)).T).T
        down.append((top, W @ ((eye + G) * X)))
    v1, inc = v(eps_top), (m == 0).astype(complex)
    R = np.linalg.solve(np.diag(v1) + Y, (np.diag(v1) - Y) @ inc)
    U = inc + R
    for top, bottom in reversed(down):
        U = bottom @ np.linalg.solve(top, U)
    return R, U, kx, m


def efficiencies(wavelength, period, layers, eps_top, eps_bottom, sin_angle, half_orders, pol):
    R, T, kx, m = solve(wavelength, period, layers, eps_top, eps_bottom, sin_angle, half_orders, pol)
    p = lambda eps: (_q(eps, kx) / (eps if pol == "TM" else 1)).imag
    p0 = p(eps_top)[m == 0]
    return abs(R) ** 2 * p(eps_top) / p0, abs(T) ** 2 * p(eps_bottom) / p0, m


def intensity_above(wavelength, period, layers, eps_top, eps_bottom, sin_angle, half_orders, pol, x, z):
    """|E|^2 at heights z (nm) above the highest point; the incident wave alone would give 1. Shape (z, x)."""
    R, _, kx, m = solve(wavelength, period, layers, eps_top, eps_bottom, sin_angle, half_orders, pol)
    n, k0, q = np.sqrt(eps_top), 2 * np.pi / wavelength, _q(eps_top, kx)
    c = n * np.sqrt(1 - sin_angle**2)
    phase = np.exp(-2j * np.pi * np.outer(m, x))
    up = np.exp(-k0 * np.outer(z, q)) * R
    inc = np.exp(1j * k0 * c * z)[:, None] * (m == 0)
    if pol == "TE":
        return abs((inc + up) @ phase) ** 2
    ex = (inc * c + up * 1j * q) @ phase / n
    ez = ((inc + up) * kx) @ phase / n
    return abs(ex) ** 2 + abs(ez) ** 2
