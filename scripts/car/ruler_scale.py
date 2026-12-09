"""Pixels per millimetre of a photo from the 1 mm ticks of a ruler.

    python scripts/car/ruler_scale.py <photo> --line x0 y0 x1 y1 [--sweep 40] [--width 2] [--pmin 3 --pmax 8]

Along a line that runs along the ruler, the mean intensity over a thin band (--width px each side) is detrended and its
strongest period between --pmin and --pmax px found (FFT peak, parabolic refinement). With --sweep N the line is shifted
sideways by -N..N px and the shift whose peak stands out most over the spectrum (peak / median) is kept: the band then lies
in the 1 mm ticks and not in the numbers or the 5/10 mm ticks. Prints px/mm, the chosen shift and the peak ratio; also the
2nd-best shifts' periods as a spread. Always check the result against two printed labels: a harmonic (2x, 1.5x) of the tick
period is the common wrong answer.
"""
import argparse

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates


def period(g, x0, y0, x1, y1, width, pmin, pmax):
    L = np.hypot(x1 - x0, y1 - y0); n = int(L)
    t = np.linspace(0, 1, n)
    nx, ny = -(y1 - y0) / L, (x1 - x0) / L
    prof = np.zeros(n)
    for w in range(-width, width + 1):
        prof += map_coordinates(g, [y0 + (y1 - y0) * t + ny * w, x0 + (x1 - x0) * t + nx * w], order=1)
    prof -= np.convolve(prof, np.ones(31) / 31, mode="same")
    prof = prof[20:-20] * np.hanning(len(prof) - 40)
    N = 1 << 18
    F = np.abs(np.fft.rfft(prof, N)); f = np.fft.rfftfreq(N)
    sel = (f > 1 / pmax) & (f < 1 / pmin)
    k = np.flatnonzero(sel)[np.argmax(F[sel])]
    a, b, c = np.log(F[k - 1:k + 2])
    dk = 0.5 * (a - c) / (a - 2 * b + c)
    return 1 / ((k + dk) * f[1]), F[k] / np.median(F[sel])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photo"); ap.add_argument("--line", type=float, nargs=4, required=True)
    ap.add_argument("--sweep", type=int, default=0); ap.add_argument("--width", type=int, default=2)
    ap.add_argument("--pmin", type=float, default=3.0); ap.add_argument("--pmax", type=float, default=8.0)
    ap.add_argument("--unit", type=float, default=1.0,
                    help="mm per period searched: 5 with --pmin/--pmax around 5 mm in px finds the 5 mm long ticks (photos "
                         "taken from far, where the 1 mm ticks are 2-3 px and the FFT locks onto a harmonic)")
    a = ap.parse_args()
    g = np.asarray(Image.open(a.photo).convert("L"), dtype=np.float64)
    x0, y0, x1, y1 = a.line
    L = np.hypot(x1 - x0, y1 - y0); nx, ny = -(y1 - y0) / L, (x1 - x0) / L
    res = []
    for s in range(-a.sweep, a.sweep + 1, 2):
        p, r = period(g, x0 + nx * s, y0 + ny * s, x1 + nx * s, y1 + ny * s, a.width, a.pmin, a.pmax)
        res.append((r, p, s))
    res.sort(reverse=True)
    r, p, s = res[0]
    spread = [round(q, 3) for _, q, _ in res[1:4]]
    p = p / a.unit
    spread = [round(q / a.unit, 3) for q in spread]
    print(f"{p:.4f} px/mm  (shift {s:+d} px, peak/median {r:.0f}, next best {spread}) over {L / p:.0f} mm")


if __name__ == "__main__":
    main()
