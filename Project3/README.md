# FYS-STK3155 — Project 3 (Path A): Solving the 1D Quantum Harmonic Oscillator with PyTorch

**Course:** FYS-STK3155 — Applied Data Analysis and Machine Learning, University of Oslo (Autumn 2026)

## Project Overview

This project solves the one-dimensional time-independent Schrödinger equation for the quantum harmonic oscillator (QHO) in natural units ($\hbar = m = \omega = 1$) on the truncated box $x \in [-6, 6]$ with Dirichlet boundary conditions $\psi(\pm 6) = 0$. Four methods are implemented and benchmarked across the lowest four eigenstates ($n = 0, 1, 2, 3$):

1. **Analytical solution:** Exact Hermite–Gaussian eigenfunctions $\psi_n(x)$ and eigenvalues $E_n = n + \frac{1}{2}$.
2. **Second-order finite differences (C++):** Symmetric tridiagonal discretisation using Armadillo vectors and LAPACK's `dstevr_` via OpenBLAS (which uses bisection and inverse iteration for a small subset of eigenpairs, scaling linearly as $\mathcal{O}(N)$).
3. **Hard-BC Neural Network (PyTorch):** Feed-forward MLP wrapped in the Lagaris trial envelope $\psi_{\mathrm{hard}}(x;\bm{\theta}) = (1 - (x/L)^2)\,\mathcal{N}(x/L;\bm{\theta})$, enforcing $\psi(\pm L) = 0$ identically.
4. **Soft-BC PINN (PyTorch):** Unconstrained feed-forward MLP $\psi_{\mathrm{soft}}(x;\bm{\theta}) = \mathcal{N}(x/L;\bm{\theta})$ with a boundary penalty $w_{\mathrm{BC}}(\psi(-L)^2 + \psi(L)^2)$ in the loss.

Both neural solvers compute exact spatial derivatives $\psi'(x)$ and $\psi''(x)$ via PyTorch automatic differentiation (`torch.autograd.grad` with `create_graph=True`), discover eigenvalues through the Rayleigh quotient, extract excited states sequentially via orthogonality deflation, and use a two-phase Adam + L-BFGS training schedule in `float64` precision.

---

## Repository Structure

```text
.
├── Code/
│   ├── analytical.py          # Exact QHO eigenpairs, accuracy metrics, and analytical verification
│   ├── finite_difference.cpp  # C++17 tridiagonal FD solver (Armadillo + LAPACK dstevr_)
│   ├── pinn_solver.py         # PyTorch Hard-BC NN & Soft-BC PINN solvers (autograd + Adam/L-BFGS)
│   ├── run_experiments.py     # Seeded master benchmark driver (C++ FD + all PyTorch studies)
│   ├── generate_figures.py    # Generates all 12 single-column PDF/PNG report figures
│   └── requirements.txt       # Pinned Python dependencies
├── Results/
│   ├── experiment_results.json # Full raw and aggregated multi-seed benchmark data
│   ├── fd_cpp_convergence.csv  # C++ FD grid-convergence and timing results (N = 20..2560)
│   ├── fd_cpp_psi_N*.csv       # C++ FD eigenfunctions exported for each grid size
│   └── figures/                # All 12 vector PDF and PNG figures used in the report
├── Report/
│   ├── report.pdf             # Compiled 11-page report
│   ├── report.tex             # Local two-column LaTeX source
│   └── report_revtex.tex      # Overleaf-ready revtex4-2 two-column LaTeX source
└── README.md                  # This file
```

---

## Scripts in `Code/` and What They Produce

| File | Purpose | Outputs Produced |
| :--- | :--- | :--- |
| `analytical.py` | Evaluates exact QHO energies $E_n$ and Hermite–Gaussian wavefunctions $\psi_n(x)$, aligns global sign, computes $\mathrm{MSE}$, $R^2$, $L_\infty$, quantum fidelity, and relative energy error, and verifies box truncation on $[-6, 6]$. | Imported by `pinn_solver.py` and `run_experiments.py` (no standalone output files). |
| `finite_difference.cpp` | C++17 second-order centred finite-difference solver storing only the main diagonal and subdiagonal in Armadillo vectors and calling LAPACK `dstevr_` via OpenBLAS. Benchmarks $N \in \{20, 40, 80, 160, 320, 640, 1280, 2560\}$ (averaged over 10 runs after warm-up) plus $N = 400$. | `Results/fd_cpp_convergence.csv` and `Results/fd_cpp_psi_N*.csv`. |
| `pinn_solver.py` | Implements `WavefunctionNet` (Hard-BC and Soft-BC), four collocation sampling schemes (`uniform`, `chebyshev`, `gaussian`/sinh, `random`), nested `autograd` derivatives + unit test, two-phase Adam + L-BFGS training, and test-grid evaluation. | Imported by `run_experiments.py` (no standalone output files). |
| `run_experiments.py` | Master reproducible benchmark suite. Runs verification checks, builds and executes `finite_difference.cpp`, runs the 5-seed four-state Hard-BC vs. Soft-BC comparison (`seeds = 42, 101, 202, 303, 404`), and runs all 3-seed ground-state sweeps (`seeds = 42, 101, 202`: depth $\times$ width, activations, collocation sampling, $w_{\mathrm{BC}}$, and optimisers). | `Results/experiment_results.json` (plus triggers all C++ FD CSV files). |
| `generate_figures.py` | Reads `Results/experiment_results.json` and produces all 12 single-column figures (`fig1_fd_convergence` through `fig12_runtime_accuracy`) used in the report. | `Results/figures/fig1_*.pdf/.png` through `fig12_*.pdf/.png`. |

---

## Installation & Reproducing the Results

### 1. Python environment
Install the required Python packages from `Code/requirements.txt`:

```bash
pip install -r Code/requirements.txt
```

This installs `torch==2.11.0`, `numpy==2.3.2`, `scipy==1.16.1`, and `matplotlib==3.10.5`.

### 2. C++ finite-difference solver
Compiling `Code/finite_difference.cpp` requires `g++` (C++17), Armadillo, and OpenBLAS:

```bash
cd Code
g++ -O3 -std=c++17 finite_difference.cpp -o finite_difference -larmadillo -lopenblas
```

(`run_experiments.py` also compiles `finite_difference.cpp` automatically if the binary is missing.)

### 3. Run all benchmarks and generate figures
From the project root directory (all random seeds are fixed inside `run_experiments.py`):

```bash
python Code/run_experiments.py
python Code/generate_figures.py
```

Running the full neural benchmark suite takes roughly 5 minutes on a multi-core CPU, and generating all 12 figures takes a few seconds. The compiled report is located at `Report/report.pdf` (Overleaf `revtex4-2` source in `Report/report_revtex.tex`).
