"""
Generate publication-quality vector PDF (and PNG preview) figures from
../Results/experiment_results.json for the Project 3 (Path A) report.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent
RESULTS_DIR = PROJECT_DIR / "Results"
FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Consistent publication styling (colorblind-friendly Okabe-Ito palette)
COLORS = {
    "exact": "#111111",
    "fd": "#0072B2",
    "fd_coarse": "#56B4E9",
    "hard": "#D55E00",
    "soft": "#009E73",
    "accent": "#CC79A7",
    "gold": "#E69F00",
}
STATE_COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Computer Modern Roman", "Times New Roman"],
        "mathtext.fontset": "cm",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
    }
)


def save_fig(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG_DIR / f"{name}.pdf")
    fig.savefig(FIG_DIR / f"{name}.png", dpi=220)
    plt.close(fig)
    print(f"  Saved {name}.pdf & .png")


def fig1_wavefunctions_and_errors(data: dict) -> None:
    x = np.array(data["x_plot"])
    ana = {int(k): np.array(v) for k, v in data["analytical_plot"].items()}
    fd80 = {int(k): np.array(v) for k, v in data["fd_plot"]["80"].items()}
    fd400 = {int(k): np.array(v) for k, v in data["fd_plot"]["400"].items()}

    hard_run = next(r for r in data["main_comparison"] if r["mode"] == "hard" and r["seed"] == 42)
    soft_run = next(r for r in data["main_comparison"] if r["mode"] == "soft" and r["seed"] == 42)
    hard_w = {int(k): np.array(v) for k, v in hard_run["wavefunctions"].items()}
    soft_w = {int(k): np.array(v) for k, v in soft_run["wavefunctions"].items()}

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

    # Left: Potential + shifted eigenstates
    ax = axes[0]
    V = 0.5 * x**2
    ax.plot(x, V, color="#777777", lw=1.2, ls=":", label=r"$V(x)=\frac{1}{2}x^2$")
    scale = 0.65
    for n in range(4):
        E_n = n + 0.5
        ax.axhline(E_n, color="#cccccc", lw=0.6, zorder=0)
        ax.plot(x, E_n + scale * ana[n], color=COLORS["exact"], lw=1.8,
                label="Analytical" if n == 0 else None)
        ax.plot(x, E_n + scale * fd400[n], color=COLORS["fd"], lw=1.2, ls="--",
                label="FD ($N=400$)" if n == 0 else None)
        ax.plot(x, E_n + scale * hard_w[n], color=COLORS["hard"], lw=1.2, ls="-.",
                label="Hard-BC NN" if n == 0 else None)
        ax.plot(x, E_n + scale * soft_w[n], color=COLORS["soft"], lw=1.0, ls=":",
                label="Soft-BC PINN" if n == 0 else None)
        ax.text(4.3, E_n + 0.12, f"$n={n}$ ($E_{n}={E_n:.1f}$)", fontsize=7.8, color="#333333")

    ax.set_xlim(-6.0, 6.0)
    ax.set_ylim(-0.2, 5.3)
    ax.set_xlabel("$x$")
    ax.set_ylabel(r"Energy $E_n$ and scaled $\psi_n(x)$")
    ax.set_title("(a) Eigenstates $\\psi_0$–$\\psi_3$ on $[-6, 6]$ (Seed 42)")
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95)

    # Right: Pointwise absolute error for n=0 (solid) and n=3 (dashed)
    ax = axes[1]
    eps = 1e-12
    ax.semilogy(x, np.abs(fd400[0] - ana[0]) + eps, color=COLORS["fd"], lw=1.3, label="FD ($N=400$), $n=0$")
    ax.semilogy(x, np.abs(hard_w[0] - ana[0]) + eps, color=COLORS["hard"], lw=1.4, label="Hard-BC NN, $n=0$")
    ax.semilogy(x, np.abs(soft_w[0] - ana[0]) + eps, color=COLORS["soft"], lw=1.3, label="Soft-BC PINN, $n=0$")
    ax.semilogy(x, np.abs(hard_w[3] - ana[3]) + eps, color=COLORS["hard"], lw=1.1, ls="--", alpha=0.8, label="Hard-BC NN, $n=3$")
    ax.semilogy(x, np.abs(soft_w[3] - ana[3]) + eps, color=COLORS["soft"], lw=1.1, ls="--", alpha=0.8, label="Soft-BC PINN, $n=3$")

    ax.set_xlim(-6.0, 6.0)
    ax.set_ylim(1e-9, 1e-1)
    ax.set_xlabel("$x$")
    ax.set_ylabel(r"Pointwise error $|\psi_{\mathrm{pred}}(x) - \psi_n(x)|$")
    ax.set_title("(b) Pointwise Wavefunction Error ($n=0$ and $n=3$)")
    ax.legend(loc="lower center", ncol=2, frameon=True, framealpha=0.9)

    fig.tight_layout()
    save_fig(fig, "fig1_wavefunctions_and_errors")


def fig2_fd_convergence(data: dict) -> None:
    fd = data["fd_convergence"]
    dxs = np.array([row["dx"] for row in fd])

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))

    # Left: Relative energy error vs dx
    ax = axes[0]
    for n in range(4):
        e_errs = np.array([row["states"][n]["E_rel_err"] for row in fd])
        ax.loglog(dxs, e_errs, marker="o", ms=4.5, lw=1.5, color=STATE_COLORS[n], label=f"$n={n}$")
    # Reference O(dx^2) line
    ref_x = np.array([dxs[0], dxs[-1]])
    ref_y = 0.08 * (ref_x**2)
    ax.loglog(ref_x, ref_y, "k--", lw=1.1, alpha=0.75, label=r"$\mathcal{O}(\Delta x^2)$ ref.")
    ax.set_xlabel(r"Grid spacing $\Delta x$")
    ax.set_ylabel(r"Relative eigenvalue error $|E_n^{\mathrm{FD}} - E_n|/E_n$")
    ax.set_title("(a) FD Eigenvalue Convergence")
    ax.invert_xaxis()
    ax.legend(frameon=True, framealpha=0.9)

    # Right: Wavefunction MSE vs dx
    ax = axes[1]
    for n in range(4):
        mses = np.array([row["states"][n]["mse"] for row in fd])
        ax.loglog(dxs, mses, marker="s", ms=4.5, lw=1.5, color=STATE_COLORS[n], label=f"$n={n}$")
    ref_y4 = 0.015 * (ref_x**4)
    ax.loglog(ref_x, ref_y4, "k--", lw=1.1, alpha=0.75, label=r"$\mathcal{O}(\Delta x^4)$ ref.")
    ax.set_xlabel(r"Grid spacing $\Delta x$")
    ax.set_ylabel(r"Wavefunction Test MSE")
    ax.set_title("(b) FD Wavefunction MSE Convergence")
    ax.invert_xaxis()
    ax.legend(frameon=True, framealpha=0.9)

    fig.tight_layout()
    save_fig(fig, "fig2_fd_convergence")


def fig3_hard_vs_soft_states(data: dict) -> None:
    fd_map = {row["N_interior"]: row for row in data["fd_convergence"]}
    hard_runs = [r for r in data["main_comparison"] if r["mode"] == "hard"]
    soft_runs = [r for r in data["main_comparison"] if r["mode"] == "soft"]

    states = np.arange(4)
    width = 0.20

    def stats(runs, key):
        means, stds = [], []
        for n in range(4):
            vals = [r["states"][n][key] for r in runs]
            means.append(np.mean(vals))
            stds.append(np.std(vals, ddof=1))
        return np.array(means), np.array(stds)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))

    for ax_idx, (key, ylabel, title) in enumerate(
        [
            ("mse", "Wavefunction Test MSE", "(a) Test MSE by Quantum Number $n$"),
            ("E_rel_err", r"Relative Energy Error $|E_{\mathrm{pred}}-E_n|/E_n$", "(b) Eigenvalue Error by Quantum Number $n$"),
        ]
    ):
        ax = axes[ax_idx]
        fd80_v = [fd_map[80]["states"][n][key] for n in range(4)]
        fd400_v = [fd_map[320]["states"][n][key] for n in range(4)]
        h_m, h_s = stats(hard_runs, key)
        s_m, s_s = stats(soft_runs, key)

        ax.bar(states - 1.5 * width, fd80_v, width, color=COLORS["fd_coarse"], label="FD ($N=80$)")
        ax.bar(states - 0.5 * width, fd400_v, width, color=COLORS["fd"], label="FD ($N=320$)")
        h_err = [np.minimum(h_s, 0.72 * h_m), h_s]
        s_err = [np.minimum(s_s, 0.72 * s_m), s_s]
        ax.bar(states + 0.5 * width, h_m, width, yerr=h_err, capsize=3, color=COLORS["hard"], label="Hard-BC NN (5 seeds)")
        ax.bar(states + 1.5 * width, s_m, width, yerr=s_err, capsize=3, color=COLORS["soft"], label="Soft-BC PINN (5 seeds)")

        ax.set_yscale("log")
        ax.set_xticks(states)
        ax.set_xticklabels([f"$n={n}$" for n in states])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(frameon=True, framealpha=0.9, fontsize=7.5)

    fig.tight_layout()
    save_fig(fig, "fig3_hard_vs_soft_states")


def fig4_training_dynamics(data: dict) -> None:
    hard_run = next(r for r in data["main_comparison"] if r["mode"] == "hard" and r["seed"] == 42)
    soft_run = next(r for r in data["main_comparison"] if r["mode"] == "soft" and r["seed"] == 42)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))

    # Left: PDE residual loss vs step for n=0
    ax = axes[0]
    h0 = hard_run["histories"]["0"]
    s0 = soft_run["histories"]["0"]
    ax.semilogy(h0["step"], h0["pde_loss"], color=COLORS["hard"], lw=1.6, label="Hard-BC NN (PDE residual)")
    ax.semilogy(s0["step"], s0["pde_loss"], color=COLORS["soft"], lw=1.5, ls="--", label="Soft-BC PINN (PDE residual)")
    ax.semilogy(s0["step"], np.maximum(s0["bc_loss"], 1e-14), color=COLORS["accent"], lw=1.2, ls=":", label="Soft-BC PINN (BC penalty)")
    ax.axvline(1500, color="#444444", ls="--", lw=1.0)
    ax.text(1525, 1e-1, "L-BFGS\nrefinement", fontsize=8.0, color="#333333")
    ax.set_xlabel("Optimization step")
    ax.set_ylabel("Loss component")
    ax.set_title("(a) Training Convergence ($n=0$)")
    ax.legend(frameon=True, framealpha=0.9, loc="lower left")

    # Right: Rayleigh energy discovery for n=0,1,2,3 (Hard-BC)
    ax = axes[1]
    for n in range(4):
        hn = hard_run["histories"][str(n)]
        ax.plot(hn["step"], hn["energy"], color=STATE_COLORS[n], lw=1.5, label=f"$n={n}$")
        ax.axhline(n + 0.5, color=STATE_COLORS[n], ls=":", lw=0.9, alpha=0.7)
    ax.axvline(1500, color="#444444", ls="--", lw=1.0)
    ax.set_xlabel("Optimization step")
    ax.set_ylabel(r"Rayleigh quotient $E_{\mathrm{RQ}}(\theta)$")
    ax.set_ylim(0.0, 5.2)
    ax.set_title("(b) Simultaneous Eigenvalue Discovery (Hard-BC)")
    ax.legend(frameon=True, framealpha=0.9, ncol=2, loc="upper right")

    fig.tight_layout()
    save_fig(fig, "fig4_training_dynamics")


def fig5_architecture_heatmap(data: dict) -> None:
    arch = data["architecture_scan"]
    layers = [1, 2, 3, 4]
    widths = [16, 32, 64, 128]

    mse_grid = np.zeros((len(layers), len(widths)))
    time_grid = np.zeros((len(layers), len(widths)))
    param_grid = np.zeros((len(layers), len(widths)), dtype=int)

    for i, hl in enumerate(layers):
        for j, hu in enumerate(widths):
            v = arch[f"L{hl}_W{hu}"]
            mse_grid[i, j] = np.log10(max(v["mse_mean"], 1e-15))
            time_grid[i, j] = v["elapsed_s_mean"]
            param_grid[i, j] = v["n_params"]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))

    # Left: log10(MSE)
    im0 = axes[0].imshow(mse_grid, cmap="viridis_r", aspect="auto")
    axes[0].set_xticks(range(len(widths)))
    axes[0].set_xticklabels(widths)
    axes[0].set_yticks(range(len(layers)))
    axes[0].set_yticklabels(layers)
    axes[0].set_xlabel("Hidden units per layer $W$")
    axes[0].set_ylabel("Number of hidden layers $L_h$")
    axes[0].set_title(r"(a) $\log_{10}(\mathrm{Test\ MSE})$ ($n=0$, 3 seeds)")
    axes[0].grid(False)
    for i in range(len(layers)):
        for j in range(len(widths)):
            val = mse_grid[i, j]
            txt_c = "white" if val > np.median(mse_grid) else "black"
            axes[0].text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_c, fontsize=8.5)
    fig.colorbar(im0, ax=axes[0], shrink=0.88, label=r"$\log_{10}(\mathrm{MSE})$")

    # Right: Runtime (s) + parameter count
    im1 = axes[1].imshow(time_grid, cmap="magma_r", aspect="auto")
    axes[1].set_xticks(range(len(widths)))
    axes[1].set_xticklabels(widths)
    axes[1].set_yticks(range(len(layers)))
    axes[1].set_yticklabels(layers)
    axes[1].set_xlabel("Hidden units per layer $W$")
    axes[1].set_ylabel("Number of hidden layers $L_h$")
    axes[1].set_title("(b) Training Time (s) and Parameter Count")
    axes[1].grid(False)
    for i in range(len(layers)):
        for j in range(len(widths)):
            t_val = time_grid[i, j]
            p_val = param_grid[i, j]
            txt_c = "white" if t_val > np.median(time_grid) else "black"
            axes[1].text(j, i, f"{t_val:.1f}s\n({p_val})", ha="center", va="center", color=txt_c, fontsize=7.5)
    fig.colorbar(im1, ax=axes[1], shrink=0.88, label="Wall-clock time (s)")

    fig.tight_layout()
    save_fig(fig, "fig5_architecture_heatmap")


def fig6_activations_and_optimizers(data: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))

    # Left: Activation functions
    ax = axes[0]
    acts = ["tanh", "sin", "silu", "sigmoid", "relu"]
    labels = [r"$\tanh$", r"$\sin$", "SiLU", "Sigmoid", "ReLU"]
    means = [data["activation_study"][a]["mse_mean"] for a in acts]
    stds = [data["activation_study"][a]["mse_std"] for a in acts]
    bar_colors = [COLORS["fd"], COLORS["soft"], COLORS["gold"], COLORS["accent"], "#C0392B"]

    x_pos = np.arange(len(acts))
    act_err = [np.minimum(stds, 0.72 * np.array(means)), stds]
    ax.bar(x_pos, means, yerr=act_err, capsize=3.5, color=bar_colors, alpha=0.9)
    ax.set_yscale("log")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Wavefunction Test MSE ($n=0$)")
    ax.set_title("(a) Activation Function Comparison")
    ax.annotate(
        r"$\mathrm{ReLU}''(x)=0$ a.e.",
        xy=(4, means[4]),
        xytext=(2.3, means[4] * 0.18),
        arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.0),
        fontsize=8.0,
        color="#C0392B",
        fontweight="bold",
    )

    # Right: Optimizers
    ax = axes[1]
    opt_keys = ["adam_1e-3", "adam_5e-3", "adam_1e-2", "adam_3e-2", "adam_lbfgs"]
    opt_labels = ["Adam\n$10^{-3}$", "Adam\n$5\\cdot 10^{-3}$", "Adam\n$10^{-2}$", "Adam\n$3\\cdot 10^{-2}$", "Adam +\nL-BFGS"]
    o_means = np.array([data["optimizer_study"][k]["mse_mean"] for k in opt_keys])
    o_stds = np.array([data["optimizer_study"][k]["mse_std"] for k in opt_keys])
    o_colors = [COLORS["fd_coarse"]] * 4 + [COLORS["hard"]]

    x_pos = np.arange(len(opt_keys))
    opt_err = [np.minimum(o_stds, 0.72 * o_means), o_stds]
    ax.bar(x_pos, o_means, yerr=opt_err, capsize=3.5, color=o_colors, alpha=0.9)
    ax.set_yscale("log")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(opt_labels)
    ax.set_ylabel("Wavefunction Test MSE ($n=0$)")
    ax.set_title("(b) Optimizer & Learning Rate Comparison")

    fig.tight_layout()
    save_fig(fig, "fig6_activations_and_optimizers")


def fig7_collocation_and_wbc(data: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))

    # Left: Collocation points & placement
    ax = axes[0]
    ncs = [32, 64, 128, 256, 512]
    placements = [
        ("uniform", "Uniform", COLORS["fd"], "o"),
        ("random", "Random", COLORS["hard"], "s"),
        ("chebyshev", "Chebyshev", COLORS["soft"], "^"),
        ("gaussian", "Center-dense (sinh)", COLORS["accent"], "D"),
    ]
    for key, label, col, mk in placements:
        ms = [data["collocation_study"][f"{key}_{nc}"]["mse_mean"] for nc in ncs]
        ss = [data["collocation_study"][f"{key}_{nc}"]["mse_std"] for nc in ncs]
        ax.errorbar(ncs, ms, yerr=ss, marker=mk, ms=4.5, lw=1.4, capsize=2.5, color=col, label=label)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(ncs)
    ax.set_xticklabels([str(n) for n in ncs])
    ax.set_xlabel("Number of collocation points $N_c$")
    ax.set_ylabel("Wavefunction Test MSE ($n=0$)")
    ax.set_title("(a) Collocation Count & Sampling Strategy")
    ax.legend(frameon=True, framealpha=0.9)

    # Right: Soft-BC w_bc scan
    ax = axes[1]
    wbcs = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
    mse_m = [data["w_bc_study"][f"wbc_{w}"]["mse_mean"] for w in wbcs]
    mse_s = [data["w_bc_study"][f"wbc_{w}"]["mse_std"] for w in wbcs]
    bc_m = [data["w_bc_study"][f"wbc_{w}"]["bc_max_abs_mean"] for w in wbcs]
    bc_s = [data["w_bc_study"][f"wbc_{w}"]["bc_max_abs_std"] for w in wbcs]

    l1 = ax.errorbar(wbcs, mse_m, yerr=mse_s, marker="o", lw=1.5, capsize=3, color=COLORS["soft"], label="Test MSE")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Boundary penalty weight $w_{\mathrm{BC}}$")
    ax.set_ylabel("Wavefunction Test MSE", color=COLORS["soft"])
    ax.tick_params(axis="y", labelcolor=COLORS["soft"])

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l2 = ax2.errorbar(wbcs, bc_m, yerr=bc_s, marker="s", lw=1.5, ls="--", capsize=3, color=COLORS["hard"], label=r"$\max|\psi(\pm L)|$")
    ax2.set_yscale("log")
    ax2.set_ylabel(r"Boundary violation $\max|\psi(\pm L)|$", color=COLORS["hard"])
    ax2.tick_params(axis="y", labelcolor=COLORS["hard"])
    ax2.grid(False)

    lines = [l1, l2]
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc="upper right", frameon=True, framealpha=0.9)
    ax.set_title(r"(b) Soft-BC PINN Sensitivity to $w_{\mathrm{BC}}$")

    fig.tight_layout()
    save_fig(fig, "fig7_collocation_and_wbc")


def fig8_cost_accuracy_pareto(data: dict) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 3.8))

    # FD points (n=0)
    fd_t = [row["elapsed_s_mean"] for row in data["fd_convergence"]]
    fd_mse = [row["states"][0]["mse"] for row in data["fd_convergence"]]
    ax.loglog(fd_t, fd_mse, "-o", color=COLORS["fd"], lw=1.6, ms=5.5, label="Finite Differences ($N=20\\dots 2560$)")
    for row in [data["fd_convergence"][0], data["fd_convergence"][4], data["fd_convergence"][-1]]:
        ax.annotate(
            f"$N={row['N_interior']}$",
            (row["elapsed_s_mean"], row["states"][0]["mse"]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=7.5,
            color=COLORS["fd"],
        )

    # Hard-BC architecture scan points (n=0)
    arch_t = [v["elapsed_s_mean"] for v in data["architecture_scan"].values()]
    arch_mse = [v["mse_mean"] for v in data["architecture_scan"].values()]
    ax.scatter(arch_t, arch_mse, color=COLORS["hard"], alpha=0.55, s=36, marker="^", label="Hard-BC NN (architecture scan)")

    # Main 2x48 Hard-BC & Soft-BC (n=0)
    hard_runs = [r for r in data["main_comparison"] if r["mode"] == "hard"]
    soft_runs = [r for r in data["main_comparison"] if r["mode"] == "soft"]
    ax.errorbar(
        np.mean([r["states"][0]["elapsed_s"] for r in hard_runs]),
        np.mean([r["states"][0]["mse"] for r in hard_runs]),
        yerr=np.std([r["states"][0]["mse"] for r in hard_runs], ddof=1),
        fmt="D",
        ms=6.5,
        capsize=3,
        color=COLORS["hard"],
        markeredgecolor="black",
        label="Hard-BC NN ($2\\times 48$, main)",
    )
    ax.errorbar(
        np.mean([r["states"][0]["elapsed_s"] for r in soft_runs]),
        np.mean([r["states"][0]["mse"] for r in soft_runs]),
        yerr=np.std([r["states"][0]["mse"] for r in soft_runs], ddof=1),
        fmt="s",
        ms=6.5,
        capsize=3,
        color=COLORS["soft"],
        markeredgecolor="black",
        label="Soft-BC PINN ($2\\times 48$, main)",
    )

    ax.set_xlabel("Wall-clock computation time (s)")
    ax.set_ylabel("Ground-state Test MSE ($n=0$)")
    ax.set_title("Accuracy vs. Computational Cost Pareto Comparison (1D QHO, $L=6$)")
    ax.legend(frameon=True, framealpha=0.95, loc="lower right")

    fig.tight_layout()
    save_fig(fig, "fig8_cost_accuracy_pareto")


def main() -> None:
    res_path = RESULTS_DIR / "experiment_results.json"
    with open(res_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print("Generating publication figures...")
    fig1_wavefunctions_and_errors(data)
    fig2_fd_convergence(data)
    fig3_hard_vs_soft_states(data)
    fig4_training_dynamics(data)
    fig5_architecture_heatmap(data)
    fig6_activations_and_optimizers(data)
    fig7_collocation_and_wbc(data)
    fig8_cost_accuracy_pareto(data)
    print(f"All figures saved to {FIG_DIR}")


if __name__ == "__main__":
    main()
