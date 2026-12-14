# FYS-STK3155 — Project 3 (Path A)

Solving the 1D time-independent Schrödinger equation for the quantum harmonic oscillator on [-6, 6] using PyTorch neural networks (both hard-constrained and soft-constrained PINN), benchmarked against the analytical solution and a 2nd-order finite-difference solver in C++.

## Structure

- `Code/`
  - `analytical.py` — exact QHO energies/wavefunctions, metrics, and verification.
  - `finite_difference.cpp` — C++ tridiagonal FD solver (Armadillo + LAPACK `dstevr_`). Outputs `Results/fd_cpp_convergence.csv` and `Results/fd_cpp_psi_N*.csv`.
  - `pinn_solver.py` — PyTorch Hard-BC NN and Soft-BC PINN solvers (autograd + Adam/L-BFGS).
  - `run_experiments.py` — runs all seeded experiments (C++ FD + PyTorch benchmarks) and saves `Results/experiment_results.json`.
  - `generate_figures.py` — generates the 12 figures in `Results/figures/` from `experiment_results.json`.
  - `requirements.txt` — Python dependencies.
- `Report/` — `report.pdf` and `report.tex`.

## Installation and Running

Install Python packages:
```bash
pip install -r Code/requirements.txt
```

Compile the C++ solver (requires `g++`, Armadillo, and OpenBLAS):
```bash
cd Code
g++ -O3 -std=c++17 finite_difference.cpp -o finite_difference -larmadillo -lopenblas
```

Run experiments and generate figures from the `Project3/` folder:
```bash
python Code/run_experiments.py
python Code/generate_figures.py
```
