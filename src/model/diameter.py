import math

import numpy as np
from scipy import ndimage as ndi


NATIVE_SIDE = 48
SPACING_MM = 0.75
_PAIRS = 256
_STEP_MM = 0.5
_CENTER = (NATIVE_SIDE - 1) / 2
_RADII_MM = np.arange(0, _CENTER * SPACING_MM, _STEP_MM, dtype=np.float32)


def _coordinates() -> np.ndarray:
    i = np.arange(_PAIRS) + 0.5
    z = i / _PAIRS
    phi = i * np.pi * (3 - np.sqrt(5))
    xy = np.sqrt(1 - z**2)
    rays = np.stack((z, xy * np.sin(phi), xy * np.cos(phi)))
    rays = np.concatenate((rays, -rays), axis=1)
    return (_CENTER + rays[:, :, None] * (_RADII_MM / SPACING_MM)).astype(np.float32)


_COORDS = _coordinates()


def diameter_mm(cube: np.ndarray) -> float:
    valid = cube > -1024
    hu = cube.astype(np.float32).clip(-1000, 300)
    hu[~valid] = 0
    curves = ndi.map_coordinates(hu, _COORDS, order=1)
    observed = np.ones(2 * _PAIRS, dtype=bool)
    if not valid.all():
        support = ndi.map_coordinates(valid.astype(np.float32), _COORDS, order=1)
        observed = (support >= 0.5).all(axis=1)
        curves /= np.maximum(support, 0.5)
    if observed.sum() < 128:
        return math.nan

    curves = ndi.gaussian_filter1d(curves, 1.0, axis=1, mode="nearest")
    core = np.percentile(curves[observed, :5], 70)
    lung = np.percentile(curves[observed, -9:].mean(axis=1), 25)
    if core - lung < 100:
        return math.nan

    level = (core + lung) / 2
    above = curves >= level
    below = ~above

    exits = above[:, :-3] & below[:, 1:-2] & below[:, 2:-1] & below[:, 3:]
    closed = observed & above[:, :5].any(axis=1) & exits.any(axis=1)
    pairs = np.flatnonzero(closed[:_PAIRS] & closed[_PAIRS:])
    if len(pairs) < 32:
        return math.nan
    rows = np.concatenate((pairs, pairs + _PAIRS))
    left = exits[rows].argmax(axis=1)
    a, b = curves[rows, left], curves[rows, left + 1]
    radii = (left + (a - level) / (a - b)) * _STEP_MM
    return float(np.median(radii[:len(pairs)] + radii[len(pairs):]))
