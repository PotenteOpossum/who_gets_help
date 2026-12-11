"""Counter-based random numbers.

Each draw is a fixed function of (seed, month, stream, i, j), so the same
person gets the same draws in every condition run with the same seed.
"""

from __future__ import annotations

import numpy as np

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_S30, _S27, _S31 = np.uint64(30), np.uint64(27), np.uint64(31)
_SCALE = 1.0 / float(1 << 53)

ONSET, AVAILABILITY, ORDER, OFFER, PICK, HELPER_PICK, ASK = 1, 2, 3, 4, 5, 6, 8


def _mix(x: np.ndarray) -> np.ndarray:
    x = x + _GOLDEN
    x = (x ^ (x >> _S30)) * _M1
    x = (x ^ (x >> _S27)) * _M2
    return x ^ (x >> _S31)


def uniform(seed: int, iteration: int, stream: int, i, j=0) -> np.ndarray:
    """Uniform draws in [0, 1), broadcast over i and j."""
    with np.errstate(over="ignore"):
        x = _mix(np.full(1, seed, dtype=np.uint64))
        x = _mix(x ^ np.uint64(iteration))
        x = _mix(x ^ np.uint64(stream))
        x = _mix(x ^ np.asarray(i, dtype=np.uint64))
        x = _mix(x ^ np.asarray(j, dtype=np.uint64))
    return (x >> np.uint64(11)).astype(np.float64) * _SCALE
