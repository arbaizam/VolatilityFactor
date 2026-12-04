"""Numba-compiled simulation kernels."""

from __future__ import annotations

import numpy as np
from numba import njit


@njit
def nday_price_sim(
    shocks: np.ndarray,
    coefs: np.ndarray,
    mean: float,
    resid_start: float,
    sigma_start: float,
) -> np.ndarray:
    """Simulate GARCH(1,1) returns from standardized shocks and [omega, alpha, beta]."""
    nsims, horizon = shocks.shape
    returns = np.empty((nsims, horizon), dtype=np.float64)
    omega, alpha, beta = coefs
    for path in range(nsims):
        residual, volatility = resid_start, sigma_start
        for day in range(horizon):
            volatility = np.sqrt(omega + alpha * residual**2 + beta * volatility**2)
            residual = volatility * shocks[path, day]
            returns[path, day] = mean + residual
    return returns
