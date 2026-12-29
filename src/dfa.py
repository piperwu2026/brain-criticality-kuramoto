"""Detrended fluctuation analysis (DFA), implemented from scratch.

DFA estimates the scaling exponent alpha of a time series:
  alpha ~ 0.5  uncorrelated (white) noise
  alpha ~ 1.0  1/f-like long-range correlations
  alpha ~ 1.5  Brownian / random-walk-like signal

This replaces the original experiment's reliance on the external
``nolds`` package (and fixes a bug where the script imported itself
under the name ``noldds`` instead of ``nolds``).
"""

from __future__ import annotations

import numpy as np


def dfa_exponent(
    series: np.ndarray,
    min_window: int = 16,
    max_window: int | None = None,
    n_windows: int = 20,
) -> float:
    """Return the DFA scaling exponent of a 1-D series.

    Parameters
    ----------
    series:
        1-D time series (e.g. an amplitude envelope).
    min_window, max_window:
        Smallest / largest box size, in samples. ``max_window``
        defaults to a quarter of the series length.
    n_windows:
        Number of logarithmically spaced box sizes.
    """
    x = np.asarray(series, dtype=float).ravel()
    if x.size < 4 * min_window:
        raise ValueError(
            f"Series of length {x.size} is too short for DFA "
            f"with min_window={min_window}."
        )
    if not np.all(np.isfinite(x)):
        raise ValueError("Series contains NaN or infinite values.")

    # Integrated profile after removing the mean.
    profile = np.cumsum(x - x.mean())

    if max_window is None:
        max_window = x.size // 4
    windows = np.unique(
        np.logspace(np.log10(min_window), np.log10(max_window), n_windows)
        .astype(int)
    )

    fluctuations = []
    for window in windows:
        n_boxes = x.size // window
        if n_boxes < 2:
            continue
        trimmed = profile[: n_boxes * window].reshape(n_boxes, window)
        t = np.arange(window)
        # Linear detrend of every box, vectorised.
        design = np.vstack([t, np.ones(window)]).T
        coeffs, *_ = np.linalg.lstsq(design, trimmed.T, rcond=None)
        trend = (design @ coeffs).T
        fluctuations.append(np.sqrt(np.mean((trimmed - trend) ** 2)))

    windows = windows[: len(fluctuations)]
    slope, _ = np.polyfit(np.log(windows), np.log(fluctuations), 1)
    return float(slope)
