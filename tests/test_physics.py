import numpy as np
import pytest
from serschip.rcwa import efficiencies, intensity_above, solve
from serschip.chip import Chip, GLASS, RESIST, gain, gold, stokes


@pytest.mark.parametrize("pol", ["TE", "TM"])
def test_energy_is_conserved_without_loss(pol):
    layers = [(150, [(.2, .6, 4.0)], 1.0), (90, [(.1, .5, 2.2), (.5, .8, 3.0)], 1.0)]
    r, t, _ = efficiencies(785, 1300, layers, 1.0, GLASS, .17, 25, pol)
    assert r.sum() + t.sum() == pytest.approx(1, abs=1e-9)


def thin_film(eps_film, d, lam, n0, n2, s, pol):
    """Textbook single-film reflection, written independently of the RCWA code."""
    k = [np.sqrt(e - (n0 * s) ** 2 + 0j) for e in (n0**2, eps_film, n2**2)]
    k = [np.where(v.imag > 0, -v, v) for v in k]
    y = k if pol == "TE" else [v / e for v, e in zip(k, (n0**2, eps_film, n2**2))]
    r1, r2 = (y[0] - y[1]) / (y[0] + y[1]), (y[1] - y[2]) / (y[1] + y[2])
    p = np.exp(-4j * np.pi * k[1] * d / lam)
    return (r1 + r2 * p) / (1 + r1 * r2 * p)


@pytest.mark.parametrize("pol", ["TE", "TM"])
def test_flat_gold_film_matches_the_textbook_formula(pol):
    R, _, _, m = solve(785, 1000, [(60, [], gold(785))], 1.4**2, GLASS, .14, 3, pol)
    assert R[m == 0][0] == pytest.approx(complex(thin_film(gold(785), 60, 785, 1.4, np.sqrt(GLASS), .14, pol)), abs=1e-9)


@pytest.mark.parametrize("pol,order,published", [("TE", -1, .7342789), ("TM", 0, .8484781)])
def test_published_metal_grating(pol, order, published):
    """Granet's metallic lamellar grating, n = 0.22 - 6.71j, period = depth = wavelength, 30 degrees.
    Values as quoted in github.com/jamccoy/gratinglab (secondary source; the original papers are closed access)."""
    eps = (0.22 - 6.71j) ** 2
    r, _, m = efficiencies(1000, 1000, [(1000, [(.25, .75, eps)], 1.0)], 1.0, eps, .5, 60, pol)
    assert r[m == order][0] == pytest.approx(published, abs=2e-3)


def test_shallow_grating_absorbs_at_the_surface_plasmon():
    lam, eg = 785, gold(785)
    periods = np.arange(700, 830, 2.0)
    r = [efficiencies(lam, p, Chip(p / 2, p / 2, 20, 120).layers(eg, 1.0), 1.0, GLASS, 0, 20, "TM")[0].sum() for p in periods]
    spp = lam / np.sqrt(eg / (1 + eg)).real
    assert periods[int(np.argmin(r))] == pytest.approx(spp, rel=.02)


def test_flat_gold_standing_wave():
    z = np.linspace(0, 800, 200)
    i = intensity_above(785, 1000, [(60, [], gold(785))], 1.0, GLASS, 0, 2, "TE", np.array([0., .3]), z)
    r = thin_film(gold(785), 60, 785, 1.0, np.sqrt(GLASS), 0, "TE")
    assert np.allclose(i[:, 0], abs(1 + r * np.exp(-4j * np.pi * z / 785)) ** 2)


def test_a_grating_without_depth_is_flat_gold():
    assert np.allclose(gain(Chip(400, 400, 1e-6, 60, 0)), 1, atol=1e-3)


@pytest.mark.parametrize("sample", ["film", "cell"])
@pytest.mark.parametrize("chip", [Chip(300, 300, 60), Chip(1100, 1100, 100)], ids=["fine", "coarse"])
def test_gain_is_converged(chip, sample):
    assert np.allclose(gain(chip, sample), gain(chip, sample, orders=24, count=17), rtol=.12)


def test_stokes_wavelength():
    assert stokes(1448) == pytest.approx(785 / (1 - 785e-7 * 1448))
