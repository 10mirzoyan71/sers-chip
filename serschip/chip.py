"""The chip (glass / resist lines / thin gold), the sample on it and the Raman gain against flat gold."""
from dataclasses import dataclass
import numpy as np
from .rcwa import intensity_above

LASER = 785.0
BANDS = (1003, 1448, 1602)                     # cm-1: Phe, CH2, "1602" of yeast
GLASS, RESIST = 1.51**2, 1.61**2
# Gold, Johnson & Christy 1972: wavelength nm, n, k
GOLD = np.array([[704.5, .13, 4.103], [756.0, .14, 4.542], [821.1, .16, 5.083], [892.0, .17, 5.663], [984.0, .22, 6.350]])
# name: (refractive index around the chip, heights above the lines in nm where the sample is)
SAMPLES = {"film": (1.0, np.linspace(5, 100, 20)), "cell": (1.4, np.linspace(20, 3000, 90))}
X = np.linspace(0, 1, 40, endpoint=False)


def stokes(shift_cm):
    return 1 / (1 / LASER - shift_cm * 1e-7)


def gold(wavelength, loss=1.0):
    n, k = (np.interp(wavelength, GOLD[:, 0], GOLD[:, i]) for i in (1, 2))
    return (n * loss - 1j * k) ** 2


@dataclass(frozen=True)
class Chip:
    line: float                # printed resist line, nm
    gap: float                 # printed gap, nm
    depth: float               # resist height, nm
    metal: float = 60.0        # gold on flat faces, nm
    side: float = 0.3          # gold on the side walls / gold on flat faces

    @property
    def period(self):
        return self.line + self.gap

    def layers(self, eps_gold, eps_top):
        """From the top: gold cap; line with gilded walls; gold floor around the foot of the line. Line centred at x = 0.5."""
        half, wall = self.line / 2 / self.period, self.side * self.metal / self.period
        a, b = .5 - half, .5 + half
        wall = min(wall, a)
        cap, shell = [(a - wall, b + wall, eps_gold)], [(a - wall, a, eps_gold), (a, b, RESIST), (b, b + wall, eps_gold)]
        h, t = self.depth, self.metal
        if h > t:
            return [(t, cap, eps_top), (h - t, shell, eps_top), (t, [(a, b, RESIST)], eps_gold)]
        return [(h, cap, eps_top), (t - h, [], eps_gold), (h, [(a, b, RESIST)], eps_gold)][::2 if h == t else 1]      # no layer of zero thickness


@dataclass(frozen=True)
class Flat:
    """No pattern: gold film, optionally under a flat transparent spacer (the rival that needs no lithography)."""
    spacer: float = 0.0
    metal: float = 60.0
    period: float = 100.0

    def layers(self, eps_gold, eps_top):
        return [(self.spacer, [], RESIST), (self.metal, [], eps_gold)][self.spacer == 0:]


def angles(na, n_top, count):
    """In-plane angles of a filled cone and their weights; the -angle half follows from the mirror symmetry."""
    if na == 0:
        return [(0.0, 1.0)]
    k = np.arange(1, count + 1) * np.pi / (count + 1)
    s, w = na / n_top * np.cos(k), np.sin(k) ** 2
    return [(abs(a), b) for a, b in zip(s, w / w.sum()) if a > -1e-12]


def mean_intensity(wavelength, chip, n_top, z, na, count, orders, loss=1.0, pols=("TE", "TM")):
    """Intensity map (z, x) averaged over the cone and the polarisation."""
    period, layers = chip.period, chip.layers(gold(wavelength, loss), n_top**2)
    half = 1 if isinstance(chip, Flat) else max(16, int(np.ceil(orders * period / LASER)))
    out = 0
    for pol in pols:
        for s, w in angles(na, n_top, count):
            f = intensity_above(wavelength, period, layers, n_top**2, GLASS, max(s, 1e-6), half, pol, X, z)
            out = out + (w * f if s < 1e-9 else w * (f + np.roll(f[:, ::-1], 1, axis=1)))
    return out / len(pols)


def raman(chip, sample="cell", bands=BANDS, na=0.2, count=9, orders=14, loss=1.0, pols=("TE", "TM")):
    """Raman signal per molecule in every band, and the usual one-wavelength estimate <I(785)^2>.
    The collected light is the reciprocal problem: it grows with the intensity a wave at the Stokes wavelength would make."""
    n, z = SAMPLES[sample]
    pump = mean_intensity(LASER, chip, n, z, na, count, orders, loss, pols)
    return np.array([(pump * mean_intensity(stokes(b), chip, n, z, na, count, orders, loss, pols)).mean() for b in bands]
                    + [(pump**2).mean()])


_flat = {}


def gain(chip, sample="cell", **kw):
    """Signal on the chip / signal on flat gold, per band; the last number is the one-wavelength estimate."""
    key = (sample, tuple(sorted(kw.items())))
    if key not in _flat:
        _flat[key] = raman(Flat(), sample, **kw)
    return raman(chip, sample, **kw) / _flat[key]
