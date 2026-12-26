import time
import numpy as np
import pytest
torch = pytest.importorskip("torch")
import dataset
import pinn
import surrogate
from serschip import guard
from serschip.chip import Flat


def test_pinn_derivatives_match_automatic_ones():
    theta, p = torch.randn(pinn.SIZE, **pinn.T), torch.tensor([.7, -.3], **pinn.T)
    for even in (0.0, 1.0):
        box = torch.tensor([.2, 1.3, even, -.1, 2.1, 1.1, .4, -.6, -.8, .63, 1, -.2, -1.1, 0, 1, .57, 1], **pinn.T)
        value = lambda q: pinn.field(theta, q, box)[:2]
        first, second, f = torch.func.jacrev(value)(p), torch.func.jacrev(torch.func.jacrev(value))(p), pinn.field(theta, p, box)
        assert torch.allclose(first.T.reshape(-1), f[2:6])
        assert torch.allclose(second[:, 0, 0] + second[:, 1, 1], f[6:])


@pytest.mark.parametrize("pol", ["TE", "TM"])
def test_pinn_finds_the_field_over_flat_gold(pol):
    problem = pinn.Problem(Flat(), pol)
    theta, amp, history, _ = problem.train(40, log=0)
    assert history[-1] < 1e-2 * history[0]
    assert problem.compare(theta, amp)["field"] < 2e-3


def test_plane_waves_leave_the_chip():
    """Upwards above the chip and downwards in the glass: the sign of the slope."""
    p = pinn.Problem(Flat(), "TM")
    x = np.array([.3])
    for side, z in (("top", 1), ("glass", -1)):
        q = p.q[side][0]
        assert p.waves(side, x, 1)[0, :, 0 if side == "top" else p.nc // 2] == pytest.approx([(-z * q).real, (-z * q).imag])


def test_network_learns_and_knows_its_test_set():
    rng = np.random.default_rng(0)
    d = np.exp(rng.uniform(np.log(dataset.LOW), np.log(dataset.HIGH), (400, 3)))
    g = np.exp(np.stack([np.sin(3 * surrogate.scale(d)[:, 0]) + surrogate.scale(d)[:, i % 3] for i in range(3)], 1))
    net = surrogate.Ensemble(members=4, width=64, steps=600).fit(d[:300], g[:300])
    p, spread = net.predict(d[300:])
    assert surrogate.score(p, np.log(g[300:]))["r2"] > .95
    assert (spread > 0).all()


def test_proposed_chips_are_printable_and_different():
    class Fake:
        def predict(self, c):
            return np.repeat(-c[:, :1] / 1000, 3, 1), np.zeros((len(c), 3))
    known = np.array([[500., 500., 100.]])
    new = np.array(surrogate.propose(Fake(), known, 500, 6, np.random.default_rng(1)))
    assert len(new) == 6 and new[:, :2].min() >= 499.9 and (new <= dataset.HIGH + .1).all()
    z = surrogate.scale(np.vstack([known, new]))
    gaps = np.abs(z[:, None] - z[None]).max(-1)[~np.eye(7, dtype=bool)]
    assert gaps.min() > .014


class Hot:
    def __init__(self, *t):
        self.t = list(t)

    def cpu(self):
        return self.t.pop(0) if len(self.t) > 1 else self.t[0]

    def battery(self):
        return None


def test_guard_stops_at_90_and_waits_when_warm(monkeypatch):
    waits = []
    monkeypatch.setattr(guard.time, "sleep", waits.append)
    assert guard.check(Hot(80, 78, 60)) == 60 and len(waits) == 2
    with pytest.raises(guard.Stopped):
        guard.check(Hot(80, 90))
    with pytest.raises(guard.Stopped):
        guard.run(str, ["never started"], 1, Hot(60, 91))


def test_guard_breaks_off_work_between_two_checks():
    start = time.time()
    with pytest.raises(guard.Stopped, match="CPU at 92"):
        with guard.watched(Hot(60, 92), every=.05):
            while time.time() - start < 20:
                sum(range(1000))
    assert time.time() - start < 5
    with guard.watched(Hot(60, 61, 62), every=.05) as w:
        time.sleep(.12)
    assert w.hottest <= 62 and w.reason is None
