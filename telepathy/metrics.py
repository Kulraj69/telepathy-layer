"""How much information actually crosses the link."""
from __future__ import annotations

import math


def itr_bits_per_symbol(accuracy: float, n_symbols: int = 2) -> float:
    """Wolpaw information transfer: bits per selection at a given accuracy."""
    p = min(max(float(accuracy), 1e-9), 1 - 1e-9)
    if n_symbols == 1:
        return 0.0
    return math.log2(n_symbols) + p * math.log2(p) + (1 - p) * math.log2((1 - p) / (n_symbols - 1))


def bits_per_minute(accuracy: float, seconds_per_selection: float, n_symbols: int = 2) -> float:
    return itr_bits_per_symbol(accuracy, n_symbols) * 60.0 / seconds_per_selection
