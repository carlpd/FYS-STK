"""
Analytical solutions and evaluation metrics for the 1D Quantum Harmonic Oscillator (QHO).

Dimensionless time-independent Schrodinger equation (hbar = m = omega = 1):
    -1/2 * d^2 psi / dx^2 + 1/2 * x^2 * psi(x) = E * psi(x)

Exact eigenvalues:  E_n = n + 1/2,   n = 0, 1, 2, ...
Exact eigenfunctions:
    psi_n(x) = (2^n * n! * sqrt(pi))^(-1/2) * H_n(x) * exp(-x^2 / 2)
"""

from __future__ import annotations

import math
import numpy as np
from scipy.special import eval_hermite


def analytical_energy(n: int) -> float:
    """Return exact eigenvalue E_n = n + 0.5 for quantum number n >= 0."""
    if n < 0:
        raise ValueError(f"Quantum number n must be non-negative, got {n}.")
    return float(n) + 0.5


def analytical_wavefunction(x: np.ndarray, n: int) -> np.ndarray:
    """Evaluate the exact normalized n-th QHO eigenfunction psi_n(x)."""
    x = np.asarray(x, dtype=np.float64)
    norm = 1.0 / math.sqrt((2.0**n) * math.factorial(n) * math.sqrt(math.pi))
    return norm * eval_hermite(n, x) * np.exp(-0.5 * x**2)


def align_sign(psi_pred: np.ndarray, psi_true: np.ndarray) -> np.ndarray:
    """
    Resolve the global +/-1 phase ambiguity of real eigenfunctions by aligning
    the sign of psi_pred to have a non-negative inner product with psi_true.
    """
    if np.dot(psi_pred, psi_true) < 0.0:
        return -psi_pred
    return psi_pred


def compute_metrics(
    x: np.ndarray,
    psi_pred: np.ndarray,
    psi_true: np.ndarray,
    E_pred: float,
    E_true: float,
) -> dict[str, float]:
    """
    Compute accuracy metrics comparing a predicted eigenpair against the exact solution.

    Returns MSE, L_inf (max absolute error), R^2 score, overlap fidelity |<pred|true>|^2,
    absolute energy error, and relative energy error.
    """
    psi_p = align_sign(np.asarray(psi_pred, dtype=np.float64), np.asarray(psi_true, dtype=np.float64))
    psi_t = np.asarray(psi_true, dtype=np.float64)

    diff = psi_p - psi_t
    mse = float(np.mean(diff**2))
    l_inf = float(np.max(np.abs(diff)))
    ss_res = float(np.sum(diff**2))
    ss_tot = float(np.sum((psi_t - np.mean(psi_t)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 1.0

    # Continuous L2 overlap via trapezoidal integration
    overlap = float(np.trapezoid(psi_p * psi_t, x))
    norm_p = float(np.sqrt(np.trapezoid(psi_p**2, x)))
    norm_t = float(np.sqrt(np.trapezoid(psi_t**2, x)))
    fidelity = (overlap / (norm_p * norm_t)) ** 2 if (norm_p > 0 and norm_t > 0) else 0.0

    e_abs = abs(float(E_pred) - float(E_true))
    e_rel = e_abs / abs(float(E_true))

    return {
        "mse": mse,
        "l_inf": l_inf,
        "r2": r2,
        "fidelity": fidelity,
        "E_pred": float(E_pred),
        "E_true": float(E_true),
        "E_abs_err": e_abs,
        "E_rel_err": e_rel,
    }


def verify_analytical(L: float = 6.0, n_states: int = 4) -> dict[str, float]:
    """Verify orthonormality and boundary decay of exact QHO states on [-L, L]."""
    x = np.linspace(-L, L, 20001)
    states = [analytical_wavefunction(x, n) for n in range(n_states)]
    max_orth_err = 0.0
    max_boundary_val = 0.0
    for i in range(n_states):
        max_boundary_val = max(max_boundary_val, float(abs(states[i][0])), float(abs(states[i][-1])))
        for j in range(n_states):
            inner = float(np.trapezoid(states[i] * states[j], x))
            expected = 1.0 if i == j else 0.0
            max_orth_err = max(max_orth_err, abs(inner - expected))
    return {
        "max_orthonormality_err": max_orth_err,
        "max_boundary_value_at_L": max_boundary_val,
    }
