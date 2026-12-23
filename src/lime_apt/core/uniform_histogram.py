"""2D histogram on evenly spaced bins, in NumPy, bit-identical to `fast_histogram.histogram2d`
(issue #97): the fallback `analysis.correlation` uses when `fast_histogram` cannot be imported.

`fast_histogram` is a compiled library, and Smart App Control blocks such libraries now and then
on the Windows machine ("DLL load failed while importing _histogram_core"). It stays the first
choice: this version is slower (measured on a dataset of 122 million ions, 8 threads: raw Saxey histogram 0.88 s ->
1.84 s, Saxey significance 100 s -> 108 s; measurement script outside the repository), but gives the same numbers.
This is the same arithmetic as its C code (`_histogram2d` in `fast_histogram/_histogram_core.c`,
version 0.14), so the counts do not change:

- every value is converted to float64 (float32 masses exactly, as its buffered iterator does);
- `norm = n / (max - min)` once per axis, in float64;
- a point counts if `min <= v < max` on both axes (NaN never does); its index is
  `(v - min) * norm`, truncated towards zero (a C `double` to `int` conversion; the value is
  never negative there), and an index equal to `n` -- rounding just below `max` -- goes into
  the last bin;
- the result is float64 of shape `(nx, ny)`, the first axis `x`; counts are whole numbers, exact
  in float64.

The points are counted in chunks of `CHUNK` (NumPy's whole-array operations make temporaries of
the chunk's size, about 40 bytes per point, plus one count array per chunk), so memory does not
grow with the number of points; a caller may pass a memory-mapped array of a whole dataset.
"""

from __future__ import annotations

import numbers

import numpy as np

# Points per chunk. Measured on 4 million pairs, 1000 x 1000 bins (measurement script outside the repository): 2^20 was
# fastest, smaller chunks pay `np.bincount`'s per-call cost over all bins more often.
CHUNK = 1 << 20


def histogram2d(x, y, bins, range) -> np.ndarray:  # the signature of fast_histogram.histogram2d
    """Counts of the points `(x, y)` in `bins` (an int, or `(nx, ny)`) evenly spaced bins over
    `range = [(xmin, xmax), (ymin, ymax)]`; see the module docstring for the arithmetic."""
    if isinstance(bins, numbers.Integral):
        nx = ny = int(bins)
    else:
        nx, ny = (int(b) for b in bins)
    (xmin, xmax), (ymin, ymax) = range
    xmin, xmax, ymin, ymax = float(xmin), float(xmax), float(ymin), float(ymax)
    if not all(np.isfinite(v) for v in (xmin, xmax, ymin, ymax)):
        raise ValueError("the range must be finite")
    if xmax <= xmin or ymax <= ymin:
        raise ValueError("the upper end of a range must be greater than the lower")
    if nx <= 0 or ny <= 0:
        raise ValueError("the number of bins must be strictly positive")
    x = np.atleast_1d(x)
    y = np.atleast_1d(y)
    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y differ in length")
    norm_x = nx / (xmax - xmin)
    norm_y = ny / (ymax - ymin)
    outside = nx * ny  # one extra bin for the points outside the range, dropped at the end
    count = np.zeros(outside + 1)
    for start in np.arange(0, x.shape[0], CHUNK):
        tx = np.array(x[start : start + CHUNK], dtype=np.float64)
        ty = np.array(y[start : start + CHUNK], dtype=np.float64)
        inside = (tx >= xmin) & (tx < xmax) & (ty >= ymin) & (ty < ymax)
        with np.errstate(invalid="ignore"):  # NaN and huge values outside: their index is unused
            tx -= xmin
            tx *= norm_x
            ty -= ymin
            ty *= norm_y
            ix = tx.astype(np.intp)
            iy = ty.astype(np.intp)
        del tx, ty
        np.minimum(ix, nx - 1, out=ix)
        np.minimum(iy, ny - 1, out=iy)
        ix *= ny
        ix += iy
        del iy
        ix[~inside] = outside
        count += np.bincount(ix, minlength=outside + 1)
    return count[:outside].reshape(nx, ny)
