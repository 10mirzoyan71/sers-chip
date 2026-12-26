import numpy as np
import pytest
import layout


def area(p):
    x, y = np.asarray(p, float).T
    return abs((x * np.roll(y, -1) - y * np.roll(x, -1)).sum()) / 2


@pytest.fixture(scope="module")
def chip(tmp_path_factory):
    path = tmp_path_factory.mktemp("gds") / "chip.gds"
    layout.write(path, 500, 1000)
    return layout.read(path)


def test_numbers_of_the_gds_format():
    assert layout.real8(1e-3).hex()[:14] == "3e4189374bc6a7"            # the usual header of files in nanometres
    assert layout.real8(1e-9).hex()[:12] == "3944b82fa09b"
    assert layout.real8(1).hex() == "4110000000000000" and layout.real8(-2).hex() == "c120000000000000"


def test_file_says_nanometres(chip):
    assert chip[1] == pytest.approx([1e-3, 1e-9], rel=1e-12)


def test_every_field_is_on_the_chip_once_and_keeps_its_place(chip):
    cells, _ = chip
    assert sorted(a[0] for a in cells["CHIP"][1]) == sorted(f"FIELD{i + 1}" for i in range(20))
    outlines = [p.min(0).tolist() for i in range(20) for layer, p in cells[f"FIELD{i + 1}"][0] if layer == 3]
    assert len({tuple(o) for o in outlines}) == 20


@pytest.mark.parametrize("i", range(20))
def test_lines_fill_the_field_and_have_the_right_size(chip, i):
    cells, (_, line, gap, angle, length) = chip[0], layout.FIELDS[i]
    (outline,), arrays = [p for layer, p in cells[f"FIELD{i + 1}"][0] if layer == 3], cells[f"FIELD{i + 1}"][1]
    if not line:
        return
    (name, x, y, nx, ny, dx, dy), = arrays
    (_, p), = cells[name][0]
    low, high = p.min(0) + (x, y), p.max(0) + (x + (nx - 1) * dx, y + (ny - 1) * dy)
    assert (low >= outline.min(0)).all() and (high <= outline.max(0)).all()                   # nothing outside the field
    assert (high - low > .98 * 500000).all()                                                  # and hardly anything empty
    assert nx * ny * area(p) / 500000**2 == pytest.approx(line / (line + gap), rel=.015)      # share of raised polymer
    if angle not in (0, 90):
        assert dy == length and np.hypot(*(p[2] - p[1])) * dx * np.cos(np.radians(angle)) == pytest.approx(np.hypot(*(p[2] - p[1])) * (line + gap), rel=2e-3)
        assert (p[2] - p[1])[0] / (p[2] - p[1])[1] == pytest.approx(np.tan(np.radians(angle)), rel=2e-3)
