import numpy as np
import pytest
pytest.importorskip("torch")
import experiment
import experiment_tilt as tilt
from serschip import chip, gpu
from serschip.chip import Chip
from serschip.rcwa import efficiencies, intensity_above
from serschip.zigzag import Solver, Zigzag, quarter_map


@pytest.mark.parametrize("sizes", [(312, 455, 93), (150, 150, 20), (700, 900, 300), (300, 440, 60)])
def test_gpu_gives_the_same_gain(sizes):                       # 60 nm deep = as deep as the gold is thick
    for sample in ("film", "cell"):
        a, b = (m.gain(Chip(*sizes), sample, count=5, orders=10) for m in (chip, gpu))
        assert b == pytest.approx(a, rel=1e-8)


@pytest.mark.parametrize("angle, settings", [(45, dict(orders=8, ny=2)), (30, dict(orders=8, ny=3)), (30, dict(orders=10, local=True)), (0, dict(orders=14))])
def test_zigzag_on_the_gpu_gives_the_same_field(angle, settings):
    shape = Zigzag(Chip(311.8, 454.8, 93.1), angle, 900)
    a, b = (quarter_map(897., shape, "film", .12, .07, **settings, solver=s) for s in (Solver, gpu.Zigzags))
    assert b == pytest.approx(a, rel=1e-7)


def test_zigzag_on_the_gpu_keeps_the_energy():
    layers = [(150, [(.2, .6, 4.0)], 1.0), (90, [(.1, .5, 2.2)], 1.0)]
    inc, above, below = gpu.Zigzags(785, 900, 1100, .7, layers, 1.0, 2.28, .1, .07, 6, 5).fluxes()
    assert np.all(above / inc < 1)
    assert above == pytest.approx(below, rel=1e-8)


@pytest.mark.parametrize("tm", [False, True])
def test_field_inside_the_grooves(tm):
    """Above the lines it equals the old solver; inside a groove it must not depend on how a layer is sliced."""
    layers, cut = experiment.grating(400., 14., 5., 1.0)
    x = np.linspace(.8, 1.2, 9)

    def sliced(wavelength):
        (t, seg, back), rest = layers(wavelength)[3], layers(wavelength)
        return rest[:3] + [(t * .3, seg, back), (t * .7, seg, back)] + rest[4:]
    case = [532.], [.2], [tm], 1.0, experiment.ITO, 25
    whole, parts = gpu.Stack(400., layers, *case), gpu.Stack(400., sliced, *case)
    old = intensity_above(532., 400., layers(532.)[1:], 1.0, experiment.ITO, .2, 25, "TM" if tm else "TE", x, np.array([5.]))[0]
    assert whole.at_interface(0, x, 0).cpu().numpy()[0] == pytest.approx(old, rel=1e-6)
    assert whole.at_interface(cut, x, cut - 1).cpu().numpy() == pytest.approx(parts.at_interface(cut + 1, x, cut).cpu().numpy(), rel=1e-6)


def test_light_through_the_tilted_chip():
    t = tilt.straight_through(400, [700., 850.], [.1, .5], orders=15)
    for i, w in enumerate((700., 850.)):
        for j, s in enumerate((.1, .5)):
            _, through, m = efficiencies(w, 400, tilt.layers(400)(w), 1.0, tilt.GLASS, s, 15, "TM")
            assert t[i, j] == pytest.approx(through[m == 0][0], rel=1e-8)


def test_measured_resonances_of_real_gold_lines():
    """Published measurement, nothing adjusted: 500 nm period, glass side at 0-11 degrees, air side at 30-44 degrees."""
    _, found = tilt.peaks(500, np.array([0, .1, .2, .5, .6, .7]), orders=15)
    for row, value in zip(found, (806, 850, 896, 778, 822, 870)):
        assert min(abs(v - value) for v in row) < 12
