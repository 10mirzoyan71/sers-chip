"""Writes the pattern file for making the chip: 20 numbered fields on one piece of glass, layout/chip.gds.

python layout.py [--field 500] [--pitch 1000]        sizes in micrometres
GDSII is the usual input of electron-beam and laser writers. Layer 1 = raised polymer lines, layer 2 = numbers and corner marks
(raised too), layer 3 = outline of every field, not to be made. One height for the whole chip, then gold everywhere.
Expected gains of the straight fields are calculated on the GPU, those of the zigzags come from zigzag_study.py.
"""
import os
for v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[v] = "1"
import argparse
import csv
import json
import struct
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
DEPTH, GOLD = 93, 60                                       # nm, the same for all fields
LINE, GAP = 312, 455                                       # the best chip
# number: (kind, line, gap, angle, length along y) in nm and degrees; the last row is for printers that cannot make the fine lines
FIELDS = [("line width", w, LINE + GAP - w, 0, 0) for w in (252, 282, LINE, 342, 372)] \
       + [("period", LINE, p - LINE, 0, 0) for p in (690, 730, 800, 840)] + [("no pattern", 0, 0, 0, 0)] \
       + [("zigzag", LINE, GAP, a, l) for a, l in ((45, 3000), (45, 1500), (30, 1500), (15, 1500))] + [("lines turned by 90", LINE, GAP, 90, 0)] \
       + [("coarser", w, g, 0, 0) for w, g in ((400, 404), (500, 943), (575, 1018), (1163, 2000))] + [("copy of field 3", LINE, GAP, 0, 0)]


def real8(x):
    """GDSII number: sign, power of 16 with offset 64, 56-bit fraction."""
    if x == 0:
        return bytes(8)
    power, m = 64, abs(x)
    while m >= 1:
        m, power = m / 16, power + 1
    while m < 1 / 16:
        m, power = m * 16, power - 1
    return struct.pack(">Q", (power | (128 if x < 0 else 0)) << 56 | round(m * 2**56))


class Gds:
    """Just enough of GDSII: polygons, arrays of a cell, one library in nanometres."""

    def __init__(self):
        self.out = [self._rec(0x0002, struct.pack(">h", 600)), self._rec(0x0102, struct.pack(">12h", *[2026, 1, 1, 0, 0, 0] * 2)),
                    self._rec(0x0206, self._text("SERSCHIP")), self._rec(0x0305, real8(1e-3) + real8(1e-9))]

    @staticmethod
    def _rec(kind, data=b""):
        return struct.pack(">HH", len(data) + 4, kind) + data

    @staticmethod
    def _text(s):
        b = s.encode("ascii")
        return b + b"\0" * (len(b) % 2)

    @staticmethod
    def _xy(points):
        return np.rint(np.asarray(points)).astype(">i4").tobytes()

    def cell(self, name, polygons=(), arrays=()):
        """polygons (layer, points); arrays (cell name, corner, columns, rows, step x, step y)."""
        r = self._rec
        self.out += [r(0x0502, struct.pack(">12h", *[2026, 1, 1, 0, 0, 0] * 2)), r(0x0606, self._text(name))]
        for layer, p in polygons:
            self.out += [r(0x0800), r(0x0D02, struct.pack(">h", layer)), r(0x0E02, struct.pack(">h", 0)), r(0x1003, self._xy([*p, p[0]])), r(0x1100)]
        for ref, (x, y), columns, rows, dx, dy in arrays:
            self.out += [r(0x0B00), r(0x1206, self._text(ref)), r(0x1302, struct.pack(">2h", columns, rows)),
                         r(0x1003, self._xy([(x, y), (x + columns * dx, y), (x, y + rows * dy)])), r(0x1100)]
        self.out.append(r(0x0700))

    def save(self, path):
        Path(path).write_bytes(b"".join(self.out) + self._rec(0x0400))


def box(x, y, w, h):
    return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]


SEGMENTS = dict(zip("0123456789", ("abcdef", "bc", "abged", "abgcd", "fgbc", "afgcd", "afgedc", "abc", "abcdefg", "abcdfg")))


def number(n, x, y, h):
    """Digits made of seven bars, height h."""
    t, w, out = h / 8, h / 2, []
    bars = dict(a=(0, h - t, w, t), g=(0, h / 2 - t / 2, w, t), d=(0, 0, w, t), f=(0, h / 2, t, h / 2), b=(w - t, h / 2, t, h / 2), e=(0, 0, t, h / 2), c=(w - t, 0, t, h / 2))
    for i, digit in enumerate(str(n)):
        out += [box(x + i * h * .75 + a, y + b, c, d) for a, b, c, d in (bars[s] for s in SEGMENTS[digit])]
    return out


def unit(line, gap, angle, length, size):
    """Smallest repeated polygon, its steps along x and y and the number of copies that fill a field of this size (nm)."""
    if angle == 90:
        return box(0, 0, size, line), size, line + gap, 1, size // (line + gap)
    if not angle:
        return box(0, 0, line, size), line + gap, size, size // (line + gap), 1
    wide = 1 / np.cos(np.radians(angle))
    w, step, s = round(line * wide), round((line + gap) * wide), round(np.tan(np.radians(angle)) * length / 2)
    return [(0, 0), (w, 0), (w + s, length / 2), (w, length), (0, length), (s, length / 2)], step, length, (size - s) // step, size // length


def write(path, field, pitch, fields=FIELDS, columns=5):
    g, size, places = Gds(), int(field * 1000), []
    for i, (kind, line, gap, angle, length) in enumerate(fields):
        x, y = (i % columns) * pitch * 1000, -(i // columns) * pitch * 1000
        marks = [(2, p) for p in number(i + 1, x, y + size + 40000, 100000)] + [(3, box(x, y, size, size))]
        if line:
            polygon, dx, dy, nx, ny = unit(line, gap, angle, length, size)
            g.cell(f"UNIT{i + 1}", [(1, polygon)])
        g.cell(f"FIELD{i + 1}", marks, [(f"UNIT{i + 1}", (x, y), int(nx), int(ny), int(dx), int(dy))] if line else [])
        places.append(f"FIELD{i + 1}")
    wide, high = (columns - 1) * pitch * 1000 + size, (-(-len(fields) // columns) - 1) * pitch * 1000 + size
    corners = [(-300e3, size + 300e3, 1, -1), (wide + 300e3, size + 300e3, -1, -1), (-300e3, size - high - 300e3, 1, 1)]          # three corners: shows which way is up
    marks = [(2, [(x, y), (x + a * 200e3, y), (x + a * 200e3, y + b * 20e3), (x + a * 20e3, y + b * 20e3), (x + a * 20e3, y + b * 200e3), (x, y + b * 200e3)]) for x, y, a, b in corners]
    g.cell("CHIP", marks, [(p, (0, 0), 1, 1, 1000, 1000) for p in places])
    Path(path).parent.mkdir(exist_ok=True)
    g.save(path)


def read(path):
    """Reads the file back: {cell: (polygons [(layer, points)], arrays [(cell, x, y, columns, rows, step x, step y)])} and the units."""
    data, i, cells, units = Path(path).read_bytes(), 0, {}, None
    while i < len(data):
        size, kind = struct.unpack(">HH", data[i:i + 4])
        body, i = data[i + 4:i + size], i + size
        text = lambda: body.rstrip(b"\0").decode()
        if kind == 0x0305:
            units = [(-1) ** (v >> 63) * (v & (1 << 56) - 1) / 2**56 * 16.0 ** ((v >> 56 & 127) - 64) for v in struct.unpack(">2Q", body)]
        elif kind == 0x0606:
            polygons, arrays = cells.setdefault(text(), ([], []))
        elif kind == 0x0D02:
            layer = struct.unpack(">h", body)[0]
        elif kind == 0x1206:
            layer, name = None, text()
        elif kind == 0x1302:
            columns, rows = struct.unpack(">2h", body)
        elif kind == 0x1003:
            xy = np.frombuffer(body, ">i4").reshape(-1, 2).astype(int)
            if layer is None:
                arrays.append((name, *map(int, xy[0]), columns, rows, int(xy[1, 0] - xy[0, 0]) // columns, int(xy[2, 1] - xy[0, 1]) // rows))
            else:
                polygons.append((layer, xy[:-1]))
    return cells, units


def expected(fields=FIELDS):
    """Calculated gain against flat gold, unpolarised light: mean of the three bands."""
    from serschip.chip import Chip
    from serschip.gpu import gain
    z = json.loads((HERE / "results" / "zigzag.json").read_text())
    mean = lambda g: float(np.exp(np.log(g[:3]).mean()))
    return [1.0 if not l else mean(z[f"film fine, {a} deg, {n} nm"][2]) if kind == "zigzag" else mean(gain(Chip(l, g, DEPTH, GOLD), "film", count=31, orders=18))
            for kind, l, g, a, n in fields]


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--field", type=int, default=500)
    a.add_argument("--pitch", type=int, default=1000)
    a = a.parse_args()
    write(HERE / "layout" / "chip.gds", a.field, a.pitch)
    with open(HERE / "layout" / "fields.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["field", "what", "line_nm", "gap_nm", "angle_deg", "zigzag_length_nm", "calculated_gain"])
        for i, (row, g) in enumerate(zip(FIELDS, expected())):
            w.writerow([i + 1, *row, f"{g:.1f}"])
            print(i + 1, *row, f"x{g:.1f}")
