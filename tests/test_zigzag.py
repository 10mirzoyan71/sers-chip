import time
import numpy as np
import pytest
from serschip.chip import Chip, GLASS, X as GRID, gold
from serschip.guard import Stopped, run
from serschip.rcwa import intensity_above
from serschip.zigzag import Solver
from tests.test_physics import thin_film

CHIP, EG = Chip(300, 450, 90), gold(785)
WALLS = CHIP.layers(EG, 1.0)


@pytest.mark.parametrize("slope", [.5, 1.0])
def test_shear_does_not_change_a_flat_film(slope):
    inc, above, _ = Solver(785, 900, 1100, slope, [(60, [], EG)], 1.0, GLASS, .17, 0, 2, 6).fluxes()
    expected = [1 - abs(thin_film(EG, 60, 785, 1.0, np.sqrt(GLASS), .17, pol)) ** 2 for pol in ("TM", "TE")]
    assert above / inc == pytest.approx(expected, rel=2e-3)


def test_straight_lines_match_the_1d_solver():
    z = np.array([5., 60, 700])
    f = Solver(785, CHIP.period, 1000, 0, WALLS, 1.0, GLASS, .12, 0, 14, 0).intensity(GRID, np.array([0.]), z)[:, :, 0]
    for i, pol in enumerate(("TM", "TE")):
        assert np.allclose(f[i], intensity_above(785, CHIP.period, WALLS, 1.0, GLASS, .12, 14, pol, GRID, z), rtol=1e-6)


def test_turned_lines_equal_turned_light():
    a, kx, ky, z = np.radians(35), .11, .06, np.array([5., 60, 700])
    turned = Solver(785, CHIP.period / np.cos(a), 1000, np.tan(a), WALLS, 1.0, GLASS, kx, ky, 14, 0, tilt=True)
    straight = Solver(785, CHIP.period, 1000, 0, WALLS, 1.0, GLASS, kx * np.cos(a) - ky * np.sin(a), kx * np.sin(a) + ky * np.cos(a), 14, 0)
    assert turned.fluxes()[1].sum() == pytest.approx(straight.fluxes()[1].sum(), rel=1e-6)
    f, g = (s.intensity(GRID, np.array([0.]), z).sum(0) for s in (turned, straight))
    assert np.allclose(f, g, rtol=1e-5)


def test_zigzag_without_loss_keeps_the_energy():
    layers = [(150, [(.2, .6, 4.0)], 1.0), (90, [(.1, .5, 2.2)], 1.0)]
    inc, above, below = Solver(785, 900, 1100, .7, layers, 1.0, GLASS, .1, .07, 6, 5).fluxes()
    assert np.all(above / inc < 1)
    assert above == pytest.approx(below, rel=1e-8)


class Hot:
    def __init__(self, temperatures, battery=None):
        self.t, self.b = iter(temperatures), battery

    def cpu(self):
        return next(self.t, 91)

    def battery(self):
        return self.b


def nap(job):
    time.sleep(.2)
    return job, job


def test_guard_stops_at_90_and_keeps_finished_jobs():
    kept = []
    with pytest.raises(Stopped, match="CPU at 91"):
        run(nap, range(200), 2, Hot([60] * 12), lambda tag, value: kept.append(tag))
    assert 0 < len(kept) < 200


def test_guard_stops_on_a_low_battery():
    with pytest.raises(Stopped, match="battery"):
        run(nap, range(5), 2, Hot([60] * 99, 20))
