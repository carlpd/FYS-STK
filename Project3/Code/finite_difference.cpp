#include <armadillo>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

/*
 * Direct C/C++ interface to the Fortran LAPACK routine DSTEVR (bundled in OpenBLAS):
 *   d   = double precision (64-bit float)
 *   st  = symmetric tridiagonal matrix
 *   evr = selected eigenvalues & eigenvectors (for a small subset with range == 'I'
 *         and iu < n, LAPACK routes dstevr_ to bisection dstebz + inverse iteration dstein)
 *   _   = trailing underscore added by Fortran compilers to symbol names
 *
 * Fortran passes all arguments by reference, so every scalar is passed as a pointer.
 * `extern "C"` disables C++ name mangling so the linker finds the Fortran symbol.
 */
extern "C" {
void dstevr_(
    const char* jobz,   // 'V': compute eigenvalues AND eigenvectors ('N': eigenvalues only)
    const char* range,  // 'I': compute eigenvalues with 1-based indices [il, iu]
    const int* n,       // Matrix dimension (N_interior)
    double* d,          // Input: main diagonal (length n); overwritten on exit
    double* e,          // Input: subdiagonal (length >= max(1, n), e[0..n-2] used); overwritten
    const double* vl,   // Lower bound of eigenvalue interval (unused when range == 'I')
    const double* vu,   // Upper bound of eigenvalue interval (unused when range == 'I')
    const int* il,      // 1-based index of lowest eigenvalue to compute
    const int* iu,      // 1-based index of highest eigenvalue to compute
    const double* abstol, // Absolute error tolerance (0.0 => LAPACK default high accuracy)
    int* m,             // Output: actual number of eigenvalues found
    double* w,          // Output: lowest m eigenvalues in ascending order (length n)
    double* z,          // Output: corresponding eigenvectors as columns (column-major, n x m)
    const int* ldz,     // Leading dimension of z (>= n)
    int* isuppz,        // Output: support indices of nonzero eigenvector entries (length 2*m)
    double* work,       // Double scratch workspace (length lwork)
    const int* lwork,   // Length of work; pass -1 for a workspace-size query
    int* iwork,         // Integer scratch workspace (length liwork)
    const int* liwork,  // Length of iwork; pass -1 for a workspace-size query
    int* info);         // Output: 0 = success, <0 = illegal argument, >0 = internal error
}

struct FDResult {
    arma::vec x;              // Full grid including boundaries [-L, L] (size N + 2)
    double dx;                // Grid spacing 2L / (N + 1)
    arma::vec energies;       // Lowest n_states eigenvalues
    arma::mat wavefunctions;  // Columns are L2-normalized eigenfunctions (size (N + 2) x n_states)
    double elapsed_ms;        // Wall-clock solve time in milliseconds
};

/**
 * LLM-assisted.
 * Solve the 1D QHO on [-L, L] with N_interior interior grid points in O(N) memory
 * using Armadillo vectors and LAPACK's tridiagonal routine dstevr_
 * (bisection and inverse iteration for the lowest n_states < N_interior eigenpairs).
 */
FDResult solve_qho_fd(double L, arma::uword N_interior, arma::uword n_states) {
    using clock = std::chrono::steady_clock;
    auto t0 = clock::now();

    const arma::uword N_full = N_interior + 2;
    arma::vec x_full = arma::linspace<arma::vec>(-L, L, N_full);
    const double dx = x_full(1) - x_full(0);
    const double inv_dx2 = 1.0 / (dx * dx);

    // O(N) storage: only main diagonal and subdiagonal
    arma::vec x_int = x_full.subvec(1, N_interior);
    arma::vec diag = inv_dx2 + 0.5 * arma::square(x_int);
    arma::vec off_diag(N_interior, arma::fill::value(-0.5 * inv_dx2)); // dstevr expects length >= max(1, N)

    const char jobz = 'V';   // Compute eigenvalues and eigenvectors
    const char range = 'I';  // Compute index range [il, iu]
    const int n = static_cast<int>(N_interior);
    const double vl = 0.0, vu = 0.0;
    const int il = 1;
    const int iu = static_cast<int>(n_states);
    const double abstol = 0.0; // Default high accuracy (2 * safe_min)

    int m = 0;
    arma::vec w(N_interior, arma::fill::zeros);
    arma::mat z(N_interior, n_states, arma::fill::zeros);
    const int ldz = n;
    std::vector<int> isuppz(2 * std::max<int>(1, iu));

    // --- Step 1: LAPACK workspace query (lwork = -1, liwork = -1) ---
    // Fortran routines do not allocate memory dynamically; instead, passing -1
    // asks dstevr_ to return the optimal scratch-buffer sizes in wkopt/iwkopt.
    double wkopt = 0.0;
    int iwkopt = 0;
    int lwork = -1, liwork = -1, info = 0;
    dstevr_(&jobz, &range, &n, diag.memptr(), off_diag.memptr(),
            &vl, &vu, &il, &iu, &abstol,
            &m, w.memptr(), z.memptr(), &ldz, isuppz.data(),
            &wkopt, &lwork, &iwkopt, &liwork, &info);

    lwork = static_cast<int>(wkopt);
    liwork = iwkopt;
    std::vector<double> work(lwork);
    std::vector<int> iwork(liwork);

    // --- Step 2: Solve tridiagonal eigenproblem for indices [il, iu] = [1, n_states] ---
    // Armadillo stores matrices in column-major order (matching Fortran), so
    // z.memptr() receives the orthonormal eigenvectors directly as columns.
    dstevr_(&jobz, &range, &n, diag.memptr(), off_diag.memptr(),
            &vl, &vu, &il, &iu, &abstol,
            &m, w.memptr(), z.memptr(), &ldz, isuppz.data(),
            work.data(), &lwork, iwork.data(), &liwork, &info);

    if (info != 0 || m < static_cast<int>(n_states)) {
        throw std::runtime_error("LAPACK dstevr_ failed with info = " + std::to_string(info));
    }

    arma::vec eigvals = w.head(n_states);

    // Embed boundary zeros and normalize in continuous L2 norm via the trapezoidal rule.
    // Because psi_0 = psi_{N+1} = 0, the trapezoidal integral over [-L, L] equals
    // dx * sum_{i=1}^N psi_i^2 = dx * ||z_k||_2^2 = dx, so dividing by sqrt(dx)
    // yields exact unit trapezoidal L2 norm.
    arma::mat wavefunctions(N_full, n_states, arma::fill::zeros);
    const double inv_sqrt_dx = 1.0 / std::sqrt(dx);
    for (arma::uword k = 0; k < n_states; ++k) {
        arma::vec psi = z.col(k) * inv_sqrt_dx;

        // Deterministic sign convention: positive right-most lobe (matches H_n(x) > 0 for large x)
        if (psi(N_interior - 1) < 0.0) {
            psi = -psi;
        }
        wavefunctions.col(k).subvec(1, N_interior) = psi;
    }

    auto t1 = clock::now();
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();

    return {x_full, dx, eigvals, wavefunctions, elapsed_ms};
}

// LLM-assisted: export grid and normalized wavefunctions to CSV.
void save_wavefunctions_csv(const FDResult& res, const std::string& path) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Failed to open " + path);
    }
    out << std::setprecision(15);
    out << "x";
    for (arma::uword n = 0; n < res.energies.n_elem; ++n) {
        out << ",psi_" << n;
    }
    out << "\n";
    for (arma::uword i = 0; i < res.x.n_elem; ++i) {
        out << res.x(i);
        for (arma::uword n = 0; n < res.energies.n_elem; ++n) {
            out << "," << res.wavefunctions(i, n);
        }
        out << "\n";
    }
}

// LLM-assisted: run grid-convergence and timing benchmark over N = 20..2560.
int main() {
    const double L = 6.0;
    const arma::uword n_states = 4;
    const std::vector<arma::uword> grid_sizes = {20, 40, 80, 160, 320, 640, 1280, 2560};
    const int n_repeats = 10;

    std::cout << "========================================================================\n";
    std::cout << "1D QHO Optimized FD Solver (C++ / Armadillo + LAPACK dstevr_, L = " << L << ")\n";
    std::cout << "========================================================================\n";
    std::cout << std::left
              << std::setw(8)  << "N"
              << std::setw(10) << "dx"
              << std::setw(14) << "E0"
              << std::setw(13) << "E0_rel_err"
              << std::setw(13) << "E3_rel_err"
              << std::setw(12) << "Time (ms)" << "\n";
    std::cout << std::string(70, '-') << "\n";

    std::ofstream conv_csv("../Results/fd_cpp_convergence.csv");
    if (!conv_csv) {
        throw std::runtime_error("Failed to open ../Results/fd_cpp_convergence.csv");
    }
    conv_csv << std::setprecision(15);
    conv_csv << "N_interior,dx,E0,E1,E2,E3,E0_rel_err,E1_rel_err,E2_rel_err,E3_rel_err,elapsed_ms_mean,elapsed_ms_std\n";

    // Warm-up call to avoid cold-start noise
    (void)solve_qho_fd(L, 40, n_states);

    for (arma::uword N : grid_sizes) {
        arma::vec times(n_repeats);
        FDResult res;
        for (int r = 0; r < n_repeats; ++r) {
            res = solve_qho_fd(L, N, n_states);
            times(r) = res.elapsed_ms;
        }
        const double mean_ms = arma::mean(times);
        const double std_ms = arma::stddev(times);

        // Export wavefunctions for every grid size in the convergence study
        save_wavefunctions_csv(res, "../Results/fd_cpp_psi_N" + std::to_string(N) + ".csv");

        std::vector<double> rel_err(n_states);
        for (arma::uword n = 0; n < n_states; ++n) {
            const double E_exact = static_cast<double>(n) + 0.5;
            rel_err[n] = std::abs(res.energies(n) - E_exact) / E_exact;
        }

        std::cout << std::left << std::setw(8) << N
                  << std::fixed << std::setprecision(4) << std::setw(10) << res.dx
                  << std::fixed << std::setprecision(8) << std::setw(14) << res.energies(0)
                  << std::scientific << std::setprecision(2) << std::setw(13) << rel_err[0]
                  << std::scientific << std::setprecision(2) << std::setw(13) << rel_err[3]
                  << std::fixed << std::setprecision(4) << std::setw(12) << mean_ms << "\n";

        conv_csv << N << "," << res.dx;
        for (arma::uword n = 0; n < n_states; ++n) conv_csv << "," << res.energies(n);
        for (arma::uword n = 0; n < n_states; ++n) conv_csv << "," << rel_err[n];
        conv_csv << "," << mean_ms << "," << std_ms << "\n";
    }

    // Export reference N = 400 wavefunctions for wavefunction error plotting
    FDResult rep = solve_qho_fd(L, 400, n_states);
    save_wavefunctions_csv(rep, "../Results/fd_cpp_psi_N400.csv");
    std::cout << "\nSaved Results/fd_cpp_convergence.csv and Results/fd_cpp_psi_N*.csv\n";

    return 0;
}
