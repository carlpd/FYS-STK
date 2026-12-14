from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicSpline

# Ensure local imports work regardless of working directory
CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent
RESULTS_DIR = PROJECT_DIR / "Results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from analytical import (
    analytical_energy,
    analytical_wavefunction,
    compute_metrics,
    verify_analytical,
)
from pinn_solver import evaluate_model_on_grid, train_eigenstate, verify_autograd

L = 6.0
X_TEST = np.linspace(-L, L, 2001, dtype=np.float64)


def run_cpp_fd_study(x_test: np.ndarray, n_states: int = 4) -> tuple[list[dict[str, object]], dict[str, dict[str, list[float]]]]:
    """
    LLM-assisted.
    Build (if needed) and execute the C++ Armadillo + LAPACK dstevr_ FD solver,
    then load its CSV outputs and evaluate accuracy on the independent test grid.
    """
    exe_name = "finite_difference.exe" if os.name == "nt" else "finite_difference"
    exe_path = CODE_DIR / exe_name
    cpp_path = CODE_DIR / "finite_difference.cpp"

    if not exe_path.exists() or cpp_path.stat().st_mtime > exe_path.stat().st_mtime:
        subprocess.run(
            [
                "g++", "-O3", "-std=c++17", str(cpp_path),
                "-o", str(exe_path), "-larmadillo", "-lopenblas",
            ],
            cwd=str(CODE_DIR),
            check=True,
        )

    subprocess.run([str(exe_path)], cwd=str(CODE_DIR), check=True)

    conv_rows: list[dict[str, object]] = []
    conv_csv = RESULTS_DIR / "fd_cpp_convergence.csv"
    with open(conv_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            N = int(row["N_interior"])
            dx = float(row["dx"])
            energies = [float(row[f"E{n}"]) for n in range(n_states)]
            elapsed_s_mean = float(row["elapsed_ms_mean"]) * 1e-3
            elapsed_s_std = float(row["elapsed_ms_std"]) * 1e-3

            psi_data = np.loadtxt(RESULTS_DIR / f"fd_cpp_psi_N{N}.csv", delimiter=",", skiprows=1)
            x_fd = psi_data[:, 0]

            metrics_list = []
            for n in range(n_states):
                psi_fd = psi_data[:, n + 1]
                psi_pred = CubicSpline(x_fd, psi_fd)(x_test)
                psi_true = analytical_wavefunction(x_test, n)
                m = compute_metrics(x_test, psi_pred, psi_true, energies[n], analytical_energy(n))
                m["n"] = n
                metrics_list.append(m)

            conv_rows.append(
                {
                    "N_interior": N,
                    "dx": dx,
                    "elapsed_s_mean": elapsed_s_mean,
                    "elapsed_s_std": elapsed_s_std,
                    "states": metrics_list,
                }
            )

    idx_plot = np.linspace(0, len(x_test) - 1, 601, dtype=int)
    x_plot = x_test[idx_plot]
    fd_plot_waves: dict[str, dict[str, list[float]]] = {}
    for N_rep in [80, 400]:
        psi_data = np.loadtxt(RESULTS_DIR / f"fd_cpp_psi_N{N_rep}.csv", delimiter=",", skiprows=1)
        x_fd = psi_data[:, 0]
        fd_plot_waves[str(N_rep)] = {
            str(n): CubicSpline(x_fd, psi_data[:, n + 1])(x_plot).tolist()
            for n in range(n_states)
        }

    return conv_rows, fd_plot_waves


def _worker_init() -> None:
    """LLM-assisted. Restrict each worker process to 1 thread for fair wall-clock timings."""
    torch.set_num_threads(1)


def _run_four_states_seed(args: tuple[str, int, bool]) -> dict[str, object]:
    """LLM-assisted. Train eigenstates n = 0, 1, 2, 3 sequentially for a given mode and seed."""
    mode, seed, record_history = args
    torch.set_num_threads(1)
    models = []
    state_results = []
    wavefunctions = {}
    histories = {}

    for n in range(4):
        model, info = train_eigenstate(
            n_target=n,
            prev_models=models,
            L=L,
            mode=mode,
            hidden_layers=2,
            hidden_units=48,
            activation="tanh",
            N_c=200,
            placement="uniform",
            w_bc=10.0,
            w_norm=10.0,
            w_orth=25.0,
            adam_epochs=1500,
            adam_lr=1e-2,
            use_lbfgs=True,
            lbfgs_steps=600,
            seed=seed + 1000 * n,
            record_history=record_history,
        )
        models.append(model)
        psi_pred, metrics = evaluate_model_on_grid(model, info["E_pred"], n, X_TEST)
        metrics["bc_max_abs"] = info["bc_max_abs"]
        metrics["pde_residual_mse"] = info["pde_residual_mse"]
        metrics["elapsed_s"] = info["elapsed_s"]
        metrics["n_params"] = info["n_params"]
        metrics["n"] = n
        state_results.append(metrics)

        if record_history:
            # Downsample wavefunction to 601 points for compact JSON storage
            idx = np.linspace(0, len(X_TEST) - 1, 601, dtype=int)
            wavefunctions[str(n)] = psi_pred[idx].tolist()
            histories[str(n)] = info["history"]

    return {
        "mode": mode,
        "seed": seed,
        "states": state_results,
        "wavefunctions": wavefunctions,
        "histories": histories,
    }


def _run_single_config(kwargs: dict[str, object]) -> dict[str, object]:
    """LLM-assisted. Worker helper for single-state (n=0) hyperparameter scans."""
    torch.set_num_threads(1)
    tag = kwargs.pop("tag")
    model, info = train_eigenstate(n_target=0, L=L, **kwargs)
    _, metrics = evaluate_model_on_grid(model, info["E_pred"], 0, X_TEST)
    out = {
        "tag": tag,
        "seed": kwargs["seed"],
        "mse": metrics["mse"],
        "l_inf": metrics["l_inf"],
        "r2": metrics["r2"],
        "E_pred": metrics["E_pred"],
        "E_rel_err": metrics["E_rel_err"],
        "bc_max_abs": info["bc_max_abs"],
        "pde_residual_mse": info["pde_residual_mse"],
        "elapsed_s": info["elapsed_s"],
        "n_params": info["n_params"],
    }
    if kwargs.get("record_history", False):
        out["history"] = info["history"]
    return out


def aggregate_by_tag(records: list[dict[str, object]]) -> dict[str, dict[str, object]]:
    """LLM-assisted. Aggregate multi-seed records by tag into mean, std, median, and raw values."""
    grouped: dict[str, list[dict[str, object]]] = {}
    for r in records:
        grouped.setdefault(str(r["tag"]), []).append(r)

    summary = {}
    scalar_keys = ["mse", "l_inf", "r2", "E_pred", "E_rel_err", "bc_max_abs", "elapsed_s"]
    for tag, items in grouped.items():
        entry: dict[str, object] = {
            "n_seeds": len(items),
            "n_params": items[0]["n_params"],
        }
        for k in scalar_keys:
            vals = np.array([it[k] for it in items], dtype=np.float64)
            entry[f"{k}_mean"] = float(np.mean(vals))
            entry[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            entry[f"{k}_median"] = float(np.median(vals))
        for it in items:
            if "history" in it:
                entry["history"] = it["history"]
                break
        summary[tag] = entry
    return summary


def main() -> None:
    """LLM-assisted."""
    t_start = time.perf_counter()
    print("=" * 72)
    print("Project 3 (Path A): 1D Quantum Harmonic Oscillator (L = 6)")
    print("=" * 72)

    all_results: dict[str, object] = {
        "meta": {
            "L": L,
            "n_test_points": len(X_TEST),
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
        }
    }

    # ------------------------------------------------------------------
    # 0. Verification tests
    # ------------------------------------------------------------------
    print("\n[0/7] Running verification tests...")
    ver_ana = verify_analytical(L=L, n_states=4)
    ver_ag = verify_autograd(L=L)
    all_results["verification"] = {**ver_ana, **ver_ag}
    print(f"  Analytical max orthonormality err : {ver_ana['max_orthonormality_err']:.2e}")
    print(f"  Analytical max |psi_n(+-6)| (n<=3) : {ver_ana['max_boundary_value_at_L']:.2e}")
    print(f"  Autograd d^2/dx^2 max abs err      : {ver_ag['autograd_d2_max_err']:.2e}")

    # ------------------------------------------------------------------
    # 1. Finite Difference convergence study (C++ Armadillo + LAPACK dstevr_)
    # ------------------------------------------------------------------
    print("\n[1/7] Running C++ Finite Difference convergence study...")
    fd_conv, fd_plot_waves = run_cpp_fd_study(x_test=X_TEST, n_states=4)
    all_results["fd_convergence"] = fd_conv

    idx_plot = np.linspace(0, len(X_TEST) - 1, 601, dtype=int)
    x_plot = X_TEST[idx_plot]
    all_results["x_plot"] = x_plot.tolist()
    all_results["analytical_plot"] = {
        str(n): analytical_wavefunction(x_plot, n).tolist() for n in range(4)
    }
    all_results["fd_plot"] = fd_plot_waves
    for row in fd_conv:
        m0 = row["states"][0]
        print(
            f"  FD (C++) N={row['N_interior']:4d} (dx={row['dx']:.4f}): "
            f"E0_rel={m0['E_rel_err']:.2e}, MSE0={m0['mse']:.2e}, t={row['elapsed_s_mean']*1e3:.3f}ms"
        )

    max_workers = min(6, os.cpu_count() or 4)
    print(f"\nUsing ProcessPoolExecutor with {max_workers} single-threaded workers.")

    with ProcessPoolExecutor(max_workers=max_workers, initializer=_worker_init) as pool:
        # ------------------------------------------------------------------
        # 2. Main comparison: Hard-BC NN vs Soft-BC PINN for n = 0, 1, 2, 3 (5 seeds)
        # ------------------------------------------------------------------
        print("\n[2/7] Running main 4-state comparison (Hard-BC & Soft-BC, 5 seeds each)...")
        main_seeds = [42, 101, 202, 303, 404]
        main_tasks = [
            (mode, seed, seed == 42)
            for mode in ("hard", "soft")
            for seed in main_seeds
        ]
        main_raw = list(pool.map(_run_four_states_seed, main_tasks))
        all_results["main_comparison"] = main_raw

        for mode in ("hard", "soft"):
            runs = [r for r in main_raw if r["mode"] == mode]
            print(f"  --- Mode: {mode} (mean +/- std over {len(runs)} seeds) ---")
            for n in range(4):
                mses = [r["states"][n]["mse"] for r in runs]
                erels = [r["states"][n]["E_rel_err"] for r in runs]
                bcs = [r["states"][n]["bc_max_abs"] for r in runs]
                ts = [r["states"][n]["elapsed_s"] for r in runs]
                print(
                    f"    n={n}: E_rel={np.mean(erels):.2e}+/-{np.std(erels, ddof=1):.1e}, "
                    f"MSE={np.mean(mses):.2e}+/-{np.std(mses, ddof=1):.1e}, "
                    f"BC={np.mean(bcs):.2e}, t={np.mean(ts):.2f}s"
                )

        # ------------------------------------------------------------------
        # 3. Network architecture scan: layers x width (Hard-BC, n=0, 3 seeds)
        # ------------------------------------------------------------------
        print("\n[3/7] Running architecture scan (layers in [1,2,3,4] x width in [16,32,64,128])...")
        arch_seeds = [42, 101, 202]
        arch_tasks = []
        for hl in [1, 2, 3, 4]:
            for hu in [16, 32, 64, 128]:
                for s in arch_seeds:
                    arch_tasks.append(
                        {
                            "tag": f"L{hl}_W{hu}",
                            "mode": "hard",
                            "hidden_layers": hl,
                            "hidden_units": hu,
                            "activation": "tanh",
                            "N_c": 200,
                            "placement": "uniform",
                            "adam_epochs": 1200,
                            "adam_lr": 1e-2,
                            "use_lbfgs": True,
                            "lbfgs_steps": 400,
                            "seed": s,
                        }
                    )
        arch_raw = list(pool.map(_run_single_config, arch_tasks))
        all_results["architecture_scan"] = aggregate_by_tag(arch_raw)
        for tag, val in sorted(all_results["architecture_scan"].items()):
            print(
                f"  {tag:8s} ({val['n_params']:5d} params): "
                f"MSE={val['mse_mean']:.2e}+/-{val['mse_std']:.1e}, t={val['elapsed_s_mean']:.2f}s"
            )

        # ------------------------------------------------------------------
        # 4. Activation function study (tanh, sin, silu, sigmoid, relu)
        # ------------------------------------------------------------------
        print("\n[4/7] Running activation function study...")
        act_tasks = []
        for act in ["tanh", "sin", "silu", "sigmoid", "relu"]:
            for s in [42, 101, 202]:
                act_tasks.append(
                    {
                        "tag": act,
                        "mode": "hard",
                        "hidden_layers": 2,
                        "hidden_units": 32,
                        "activation": act,
                        "N_c": 200,
                        "placement": "uniform",
                        "adam_epochs": 1200,
                        "adam_lr": 1e-2,
                        "use_lbfgs": True,
                        "lbfgs_steps": 400,
                        "seed": s,
                    }
                )
        act_raw = list(pool.map(_run_single_config, act_tasks))
        all_results["activation_study"] = aggregate_by_tag(act_raw)
        for act in ["tanh", "sin", "silu", "sigmoid", "relu"]:
            v = all_results["activation_study"][act]
            print(
                f"  {act:8s}: MSE={v['mse_mean']:.2e}+/-{v['mse_std']:.1e}, "
                f"E_rel={v['E_rel_err_mean']:.2e}, t={v['elapsed_s_mean']:.2f}s"
            )

        # ------------------------------------------------------------------
        # 5. Collocation points & placement study
        # ------------------------------------------------------------------
        print("\n[5/7] Running collocation point count & placement study...")
        col_tasks = []
        for placement in ["uniform", "random", "chebyshev", "gaussian"]:
            for nc in [32, 64, 128, 256, 512]:
                for s in [42, 101, 202]:
                    col_tasks.append(
                        {
                            "tag": f"{placement}_{nc}",
                            "mode": "hard",
                            "hidden_layers": 2,
                            "hidden_units": 32,
                            "activation": "tanh",
                            "N_c": nc,
                            "placement": placement,
                            "adam_epochs": 1200,
                            "adam_lr": 1e-2,
                            "use_lbfgs": True,
                            "lbfgs_steps": 400,
                            "seed": s,
                        }
                    )
        col_raw = list(pool.map(_run_single_config, col_tasks))
        all_results["collocation_study"] = aggregate_by_tag(col_raw)

        # ------------------------------------------------------------------
        # 6. Soft-BC PINN boundary weight w_bc scan
        # ------------------------------------------------------------------
        print("\n[6/7] Running Soft-BC boundary weight w_bc study...")
        wbc_tasks = []
        for wbc in [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]:
            for s in [42, 101, 202]:
                wbc_tasks.append(
                    {
                        "tag": f"wbc_{wbc}",
                        "mode": "soft",
                        "hidden_layers": 2,
                        "hidden_units": 32,
                        "activation": "tanh",
                        "N_c": 200,
                        "placement": "uniform",
                        "w_bc": wbc,
                        "adam_epochs": 1200,
                        "adam_lr": 1e-2,
                        "use_lbfgs": True,
                        "lbfgs_steps": 400,
                        "seed": s,
                    }
                )
        wbc_raw = list(pool.map(_run_single_config, wbc_tasks))
        all_results["w_bc_study"] = aggregate_by_tag(wbc_raw)
        for wbc in [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]:
            v = all_results["w_bc_study"][f"wbc_{wbc}"]
            print(
                f"  w_bc={wbc:7.2f}: MSE={v['mse_mean']:.2e}, "
                f"BC={v['bc_max_abs_mean']:.2e}, E_rel={v['E_rel_err_mean']:.2e}"
            )

        # ------------------------------------------------------------------
        # 7. Optimizer & learning rate study
        # ------------------------------------------------------------------
        print("\n[7/7] Running optimizer & learning rate study...")
        opt_configs = [
            ("adam_1e-3", 3000, 1e-3, False, 0),
            ("adam_5e-3", 3000, 5e-3, False, 0),
            ("adam_1e-2", 3000, 1e-2, False, 0),
            ("adam_3e-2", 3000, 3e-2, False, 0),
            ("adam_lbfgs", 1500, 1e-2, True, 500),
        ]
        opt_tasks = []
        for tag, ep, lr, ulb, lbst in opt_configs:
            for s in [42, 101, 202]:
                opt_tasks.append(
                    {
                        "tag": tag,
                        "mode": "hard",
                        "hidden_layers": 2,
                        "hidden_units": 32,
                        "activation": "tanh",
                        "N_c": 200,
                        "placement": "uniform",
                        "adam_epochs": ep,
                        "adam_lr": lr,
                        "use_lbfgs": ulb,
                        "lbfgs_steps": lbst,
                        "seed": s,
                        "record_history": (s == 42),
                    }
                )
        opt_raw = list(pool.map(_run_single_config, opt_tasks))
        all_results["optimizer_study"] = aggregate_by_tag(opt_raw)
        for tag, *_ in opt_configs:
            v = all_results["optimizer_study"][tag]
            print(
                f"  {tag:12s}: MSE={v['mse_mean']:.2e}+/-{v['mse_std']:.1e}, "
                f"E_rel={v['E_rel_err_mean']:.2e}, t={v['elapsed_s_mean']:.2f}s"
            )

    out_path = RESULTS_DIR / "experiment_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    total_time = time.perf_counter() - t_start
    print(f"\nAll experiments completed in {total_time:.1f}s.")
    print(f"Results saved to: {out_path}")


if __name__ == "__main__":
    main()
