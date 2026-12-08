"""
Second-order Finite Difference (FD) solver for the 1D Quantum Harmonic Oscillator
on x in [-L, L] with homogeneous Dirichlet boundary conditions psi(-L) = psi(L) = 0.

Discretization:
    x_i = -L + i * dx,   i = 0, 1, ..., N+1,   dx = 2L / (N + 1)
    Interior points: i = 1, ..., N
    (-1 / (2 dx^2)) * (psi_{i+1} - 2 psi_i + psi_{i-1}) + (1/2) x_i^2 psi_i = E psi_i

This yields a symmetric tridiagonal matrix H of size N x N solved via
scipy.linalg.eigh_tridiagonal in O(N^2) (or O(N) for a few eigenvalues).
"""

from __future__ import annotations

import time
import numpy as np
from scipy.linalg import eigh_tridiagonal

from analytical import align_sign, analytical_energy, analytical_wavefunction, compute_metrics


def solve_qho_fd(
    L: float = 6.0,
    N_interior: int = 400,
    n_states: int = 4,
) -> dict[str, object]:
    """
    Solve the 1D QHO on [-L, L] using 2nd-order centered finite differences.

    Parameters
    ----------
    L : float
        Half-width of the symmetric spatial domain [-L, L].
    N_interior : int
        Number of interior grid points (total grid points = N_interior + 2).
    n_states : int
        Number of lowest eigenstates to compute.

    Returns
    -------
    dict with keys: 'x', 'dx', 'energies', 'wavefunctions', 'elapsed_s'.
    """
    t0 = time.perf_counter()

    x_full = np.linspace(-L, L, N_interior + 2, dtype=np.float64)
    dx = x_full[1] - x_full[0]
    x_int = x_full[1:-1]

    inv_dx2 = 1.0 / (dx * dx)
    diag = inv_dx2 + 0.5 * (x_int**2)
    off_diag = -0.5 * inv_dx2 * np.ones(N_interior - 1, dtype=np.float64)

    energies, eigvecs = eigh_tridiagonal(
        diag,
        off_diag,
        select="i",
        select_range=(0, n_states - 1),
    )

    wavefunctions = np.zeros((n_states, N_interior + 2), dtype=np.float64)
    for n in range(n_states):
        psi = np.zeros(N_interior + 2, dtype=np.float64)
        psi[1:-1] = eigvecs[:, n]
        # Normalize in continuous L2 norm: integral |psi|^2 dx = 1
        norm = np.sqrt(np.trapezoid(psi**2, x_full))
        psi /= norm
        psi_exact = analytical_wavefunction(x_full, n)
        wavefunctions[n] = align_sign(psi, psi_exact)

    elapsed = time.perf_counter() - t0
    return {
        "x": x_full,
        "dx": float(dx),
        "N_interior": int(N_interior),
        "energies": energies,
        "wavefunctions": wavefunctions,
        "elapsed_s": float(elapsed),
    }


def evaluate_fd_on_test_grid(
    fd_result: dict[str, object],
    x_test: np.ndarray,
) -> list[dict[str, float]]:
    """
    Interpolate FD wavefunctions (cubic spline) onto an independent test grid
    and compute accuracy metrics against analytical solutions.
    """
    from scipy.interpolate import CubicSpline

    x_fd = fd_result["x"]
    energies = fd_result["energies"]
    wavefunctions = fd_result["wavefunctions"]

    metrics_list = []
    for n in range(len(energies)):
        cs = CubicSpline(x_fd, wavefunctions[n])
        psi_pred = cs(x_test)
        psi_true = analytical_wavefunction(x_test, n)
        m = compute_metrics(x_test, psi_pred, psi_true, energies[n], analytical_energy(n))
        m["n"] = n
        metrics_list.append(m)
    return metrics_list


def run_fd_convergence_study(
    L: float = 6.0,
    grid_sizes: list[int] | None = None,
    n_states: int = 4,
    x_test: np.ndarray | None = None,
) -> list[dict[str, object]]:
    """Run FD solver over increasing N_interior to measure O(dx^2) convergence."""
    if grid_sizes is None:
        grid_sizes = [20, 40, 80, 160, 320, 640, 1280, 2560]
    if x_test is None:
        x_test = np.linspace(-L, L, 2001)

    results = []
    for N in grid_sizes:
        # Average timing over 5 runs for stability
        times = []
        res = None
        for _ in range(5):
            res = solve_qho_fd(L=L, N_interior=N, n_states=n_states)
            times.append(res["elapsed_s"])
        metrics = evaluate_fd_on_test_grid(res, x_test)
        results.append(
            {
                "N_interior": N,
                "dx": res["dx"],
                "elapsed_s_mean": float(np.mean(times)),
                "elapsed_s_std": float(np.std(times)),
                "states": metrics,
            }
        )
    return results
