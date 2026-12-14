from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent
RESULTS_DIR = PROJECT_DIR / "Results"
FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Unified restrained publication palette
COLORS = {
    "exact": "#1C1C1C",
    "fd": "#1F5A8A",
    "fd_coarse": "#6BA3CE",
    "hard": "#C45B2C",
    "hard_soft": "#DC8658",
    "soft": "#2A8C6E",
    "accent": "#7A5195",
    "fail": "#B83B3B",
}
STATE_COLORS = ["#1F5A8A", "#C45B2C", "#2A8C6E", "#7A5195"]

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Computer Modern Roman", "Times New Roman"],
        "mathtext.fontset": "cm",
        "font.size": 9.0,
        "axes.titlesize": 9.8,
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.6,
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
    """LLM-assisted."""
    fig.savefig(FIG_DIR / f"{name}.pdf")
    fig.savefig(FIG_DIR / f"{name}.png", dpi=220)
    plt.close(fig)
    print(f"  Saved {name}.pdf & .png")


def _fmt_sci(val: float) -> str:
    """LLM-assisted."""
    exp = int(np.floor(np.log10(abs(val))))
    mant = val / (10.0**exp)
    return rf"${mant:.1f}\times 10^{{{exp}}}$"


def fig1_fd_convergence(data: dict) -> None:
    """LLM-assisted."""
    fd = data["fd_convergence"]
    dxs = np.array([row["dx"] for row in fd])
    ref_x = np.array([dxs[0], dxs[-1]])

    fig, axes = plt.subplots(2, 1, figsize=(4.8, 4.35), sharex=True)

    ax = axes[0]
    for n in range(4):
        e_errs = np.array([row["states"][n]["E_rel_err"] for row in fd])
        ax.loglog(dxs, e_errs, marker="o", ms=4.2, lw=1.45, color=STATE_COLORS[n], label=f"$n={n}$")
    ax.loglog(ref_x, 0.035 * (ref_x**2), "k--", lw=1.05, alpha=0.75, label=r"$\mathcal{O}(\Delta x^2)$")
    ax.set_ylabel(r"Rel. error $|E_n^{\mathrm{FD}} - E_n|/E_n$")
    ax.set_title("(a) FD Eigenvalue Convergence")
    ax.legend(frameon=True, framealpha=0.92, ncol=2, loc="upper right", fontsize=7.3)

    ax = axes[1]
    for n in range(4):
        mses = np.array([row["states"][n]["mse"] for row in fd])
        ax.loglog(dxs, mses, marker="s", ms=4.2, lw=1.45, color=STATE_COLORS[n], label=f"$n={n}$")
    ax.loglog(ref_x, 4.0e-5 * (ref_x**4), "k--", lw=1.05, alpha=0.75, label=r"$\mathcal{O}(\Delta x^4)$")
    ax.set_xlabel(r"Grid spacing $\Delta x$ (finer $\rightarrow$)")
    ax.set_ylabel("Wavefunction Test MSE")
    ax.set_title("(b) FD Wavefunction MSE Convergence")
    ax.invert_xaxis()
    ax.legend(frameon=True, framealpha=0.92, ncol=2, loc="upper right", fontsize=7.3)

    fig.tight_layout(h_pad=0.7)
    save_fig(fig, "fig1_fd_convergence")


def fig2_eigenstates(data: dict) -> None:
    """LLM-assisted."""
    x = np.array(data["x_plot"])
    ana = {int(k): np.array(v) for k, v in data["analytical_plot"].items()}
    fd400 = {int(k): np.array(v) for k, v in data["fd_plot"]["400"].items()}

    hard_run = next(r for r in data["main_comparison"] if r["mode"] == "hard" and r["seed"] == 42)
    soft_run = next(r for r in data["main_comparison"] if r["mode"] == "soft" and r["seed"] == 42)
    hard_w = {int(k): np.array(v) for k, v in hard_run["wavefunctions"].items()}
    soft_w = {int(k): np.array(v) for k, v in soft_run["wavefunctions"].items()}

    fig, ax = plt.subplots(figsize=(4.8, 3.35))
    V = 0.5 * x**2
    ax.plot(x, V, color="#777777", lw=1.1, ls=":", label=r"$V(x)=\frac{1}{2}x^2$")
    scale = 0.65
    for n in range(4):
        E_n = n + 0.5
        ax.axhline(E_n, color="#cccccc", lw=0.6, zorder=0)
        ax.plot(x, E_n + scale * ana[n], color=COLORS["exact"], lw=1.7,
                label="Analytical" if n == 0 else None)
        ax.plot(x, E_n + scale * fd400[n], color=COLORS["fd"], lw=1.15, ls="--",
                label="FD ($N=400$)" if n == 0 else None)
        ax.plot(x, E_n + scale * hard_w[n], color=COLORS["hard"], lw=1.15, ls="-.",
                label="Hard-BC NN" if n == 0 else None)
        ax.plot(x, E_n + scale * soft_w[n], color=COLORS["soft"], lw=1.1, ls=":",
                label="Soft-BC PINN" if n == 0 else None)
        ax.text(4.05, E_n + 0.12, f"$n={n}$ ($E_{n}={E_n:.1f}$)", fontsize=7.4, color="#333333")

    ax.annotate(
        "Soft-BC skips\nto $\\psi_4$",
        xy=(-2.35, 3.87),
        xytext=(-5.75, 4.35),
        arrowprops=dict(arrowstyle="->", color=COLORS["soft"], lw=0.95),
        fontsize=7.4,
        color=COLORS["soft"],
    )

    ax.set_xlim(-6.0, 6.0)
    ax.set_ylim(-0.2, 5.35)
    ax.set_xlabel("$x$")
    ax.set_ylabel(r"Energy $E_n$ and scaled $\psi_n(x)$")
    ax.set_title("Eigenstates $\\psi_0$–$\\psi_3$ on $[-6, 6]$ (Seed 42)")
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, fontsize=7.2)

    fig.tight_layout()
    save_fig(fig, "fig2_eigenstates")


def fig3_pointwise_error(data: dict) -> None:
    """LLM-assisted."""
    x = np.array(data["x_plot"])
    ana = {int(k): np.array(v) for k, v in data["analytical_plot"].items()}
    fd400 = {int(k): np.array(v) for k, v in data["fd_plot"]["400"].items()}

    hard_run = next(r for r in data["main_comparison"] if r["mode"] == "hard" and r["seed"] == 42)
    soft_run = next(r for r in data["main_comparison"] if r["mode"] == "soft" and r["seed"] == 42)
    hard_w = {int(k): np.array(v) for k, v in hard_run["wavefunctions"].items()}
    soft_w = {int(k): np.array(v) for k, v in soft_run["wavefunctions"].items()}

    def local_rms(err: np.ndarray, half_win: int = 12) -> np.ndarray:
        sq = err**2
        out = np.empty_like(err)
        n_pts = len(err)
        for i in range(n_pts):
            lo = max(0, i - half_win)
            hi = min(n_pts, i + half_win + 1)
            out[i] = np.sqrt(np.mean(sq[lo:hi]))
        return out

    fig, axes = plt.subplots(2, 1, figsize=(4.8, 4.35), sharex=True)
    eps = 1e-11

    panels = [
        (0, "(a) Ground State ($n = 0$, Seed 42)", (1e-8, 8e-3), np.sqrt(2 * 0.5)),
        (2, "(b) Second Excited State ($n = 2$, Seed 42)", (1e-7, 6e-2), np.sqrt(2 * 2.5)),
    ]

    for idx, (n, title, ylims, x_turn) in enumerate(panels):
        ax = axes[idx]
        fd_raw = np.abs(fd400[n] - ana[n]) + eps
        h_raw = np.abs(hard_w[n] - ana[n]) + eps
        s_raw = np.abs(soft_w[n] - ana[n]) + eps

        fd_env = local_rms(fd_raw)
        h_env = local_rms(h_raw)
        s_env = local_rms(s_raw)

        ax.axvspan(-x_turn, x_turn, color="#888888", alpha=0.09, zorder=0)
        # Subtle raw error trace behind clean local RMS envelope
        ax.semilogy(x, fd_raw, color=COLORS["fd"], lw=0.55, alpha=0.16)
        ax.semilogy(x, h_raw, color=COLORS["hard"], lw=0.55, alpha=0.16)
        ax.semilogy(x, s_raw, color=COLORS["soft"], lw=0.55, alpha=0.16)

        ax.semilogy(x, fd_env, color=COLORS["fd"], lw=1.7, label="FD ($N=400$)")
        ax.semilogy(x, h_env, color=COLORS["hard"], lw=1.7, label="Hard-BC NN")
        ax.semilogy(x, s_env, color=COLORS["soft"], lw=1.65, ls="--", label="Soft-BC PINN")

        ax.text(
            0.0,
            ylims[1] * 0.68,
            r"Allowed region $|x| \leq \sqrt{2E_%d}$" % n,
            ha="center",
            va="top",
            fontsize=7.2,
            color="#555555",
        )
        ax.set_xlim(-6.0, 6.0)
        ax.set_ylim(*ylims)
        ax.set_ylabel(r"Local RMS error")
        ax.set_title(title)
        if idx == 0:
            ax.legend(loc="lower center", ncol=3, frameon=True, framealpha=0.94, fontsize=7.0)

    axes[1].set_xlabel("$x$")
    fig.tight_layout(h_pad=0.75)
    save_fig(fig, "fig3_pointwise_error")


def fig4_multistate_comparison(data: dict) -> None:
    """LLM-assisted."""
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

    fig, axes = plt.subplots(2, 1, figsize=(4.8, 4.35), sharex=True)

    for ax_idx, (key, ylabel, title, ylims) in enumerate(
        [
            ("mse", "Wavefunction Test MSE", "(a) Test MSE by Quantum Number $n$", (1e-10, 6e-1)),
            (
                "E_rel_err",
                r"Rel. Energy Error $|E_{\mathrm{pred}}-E_n|/E_n$",
                "(b) Eigenvalue Error by Quantum Number $n$",
                (4e-6, 6e-1),
            ),
        ]
    ):
        ax = axes[ax_idx]
        fd80_v = [fd_map[80]["states"][n][key] for n in range(4)]
        fd320_v = [fd_map[320]["states"][n][key] for n in range(4)]
        h_m, h_s = stats(hard_runs, key)
        s_m, s_s = stats(soft_runs, key)

        ax.bar(states - 1.5 * width, fd80_v, width, color=COLORS["fd_coarse"], label="FD ($N=80$)")
        ax.bar(states - 0.5 * width, fd320_v, width, color=COLORS["fd"], label="FD ($N=320$)")
        h_err = [np.minimum(h_s, 0.72 * h_m), h_s]
        s_err = [np.minimum(s_s, 0.72 * s_m), s_s]
        ax.bar(states + 0.5 * width, h_m, width, yerr=h_err, capsize=2.8, color=COLORS["hard"], label="Hard-BC NN (5 seeds)")
        ax.bar(states + 1.5 * width, s_m, width, yerr=s_err, capsize=2.8, color=COLORS["soft"], label="Soft-BC PINN (5 seeds)")

        if ax_idx == 0:
            ax.annotate(
                "1/5 seeds\nskipped",
                xy=(3 + 1.5 * width, s_m[3] + s_s[3]),
                xytext=(2.32, 6.5e-2),
                arrowprops=dict(arrowstyle="->", color=COLORS["soft"], lw=0.9),
                fontsize=7.3,
                color=COLORS["soft"],
                ha="center",
            )
            ax.legend(frameon=True, framealpha=0.92, fontsize=7.1, loc="upper left")

        ax.set_yscale("log")
        ax.set_ylim(*ylims)
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    axes[1].set_xticks(states)
    axes[1].set_xticklabels([f"$n={n}$" for n in states])

    fig.tight_layout(h_pad=0.7)
    save_fig(fig, "fig4_multistate_comparison")


def fig5_seed_variability(data: dict) -> None:
    """LLM-assisted."""
    fd_map = {row["N_interior"]: row for row in data["fd_convergence"]}
    hard_runs = sorted(
        [r for r in data["main_comparison"] if r["mode"] == "hard"],
        key=lambda r: r["seed"],
    )
    soft_runs = sorted(
        [r for r in data["main_comparison"] if r["mode"] == "soft"],
        key=lambda r: r["seed"],
    )

    states = np.arange(4)
    jitters = np.array([-0.04, -0.02, 0.0, 0.02, 0.04])

    fig, ax = plt.subplots(figsize=(4.8, 3.25))

    fd320_v = [fd_map[320]["states"][n]["mse"] for n in states]
    ax.plot(
        states,
        fd320_v,
        color=COLORS["fd"],
        ls="--",
        lw=1.3,
        marker="D",
        ms=4.4,
        label="FD ($N=320$, deterministic)",
        zorder=2,
    )

    for n in states:
        h_vals = np.array([r["states"][n]["mse"] for r in hard_runs])
        s_vals = np.array([r["states"][n]["mse"] for r in soft_runs])

        h_x = (n - 0.14) + jitters
        s_x = (n + 0.14) + jitters

        ax.scatter(
            h_x,
            h_vals,
            color=COLORS["hard"],
            marker="o",
            s=26,
            alpha=0.88,
            edgecolors="white",
            linewidths=0.4,
            label="Hard-BC NN (5 seeds)" if n == 0 else None,
            zorder=4,
        )
        ax.scatter(
            s_x,
            s_vals,
            color=COLORS["soft"],
            marker="s",
            s=24,
            alpha=0.88,
            edgecolors="white",
            linewidths=0.4,
            label="Soft-BC PINN (5 seeds)" if n == 0 else None,
            zorder=4,
        )

        # Horizontal median markers
        h_med = float(np.median(h_vals))
        s_med = float(np.median(s_vals))
        ax.hlines(
            h_med,
            n - 0.22,
            n - 0.06,
            colors=COLORS["hard"],
            lw=1.8,
            label="Group median" if n == 0 else None,
            zorder=5,
        )
        ax.hlines(
            s_med,
            n + 0.06,
            n + 0.22,
            colors=COLORS["soft"],
            lw=1.8,
            zorder=5,
        )

    # Annotate Soft-BC seed 42 mode-skip (index 0 -> jitter -0.04)
    ax.annotate(
        "Soft-BC seed 42\n(skipped to $\\psi_4$)",
        xy=(3 + 0.14 - 0.04, 1.66e-1),
        xytext=(2.05, 8.0e-2),
        arrowprops=dict(arrowstyle="->", color=COLORS["soft"], lw=0.95),
        fontsize=7.3,
        color=COLORS["soft"],
        ha="center",
    )

    # Annotate Hard-BC seed 101 outlier at n=3 (index 1 -> jitter -0.02)
    ax.annotate(
        "Hard-BC seed 101\n(poor convergence)",
        xy=(3 - 0.14 - 0.02, 5.56e-4),
        xytext=(2.05, 1.6e-3),
        arrowprops=dict(arrowstyle="->", color=COLORS["hard"], lw=0.95),
        fontsize=7.3,
        color=COLORS["hard"],
        ha="center",
    )

    ax.set_yscale("log")
    ax.set_ylim(1e-10, 6e-1)
    ax.set_xlim(-0.45, 3.48)
    ax.set_xticks(states)
    ax.set_xticklabels([f"$n={n}$" for n in states])
    ax.set_ylabel("Wavefunction Test MSE")
    ax.set_title("Per-Seed Test MSE Variability ($2\\times 48$, $\\tanh$)")
    ax.legend(frameon=True, framealpha=0.94, loc="upper left", fontsize=7.1)

    fig.tight_layout()
    save_fig(fig, "fig5_seed_variability")


def fig6_training_dynamics(data: dict) -> None:
    """LLM-assisted."""
    hard_run = next(r for r in data["main_comparison"] if r["mode"] == "hard" and r["seed"] == 42)
    soft_run = next(r for r in data["main_comparison"] if r["mode"] == "soft" and r["seed"] == 42)

    fig, axes = plt.subplots(2, 1, figsize=(4.8, 4.35), sharex=True)

    ax = axes[0]
    h0 = hard_run["histories"]["0"]
    s0 = soft_run["histories"]["0"]
    ax.semilogy(h0["step"], h0["pde_loss"], color=COLORS["hard"], lw=1.5, label="Hard-BC NN (PDE residual)")
    ax.semilogy(s0["step"], s0["pde_loss"], color=COLORS["soft"], lw=1.4, ls="--", label="Soft-BC PINN (PDE residual)")
    ax.semilogy(s0["step"], np.maximum(s0["bc_loss"], 1e-14), color=COLORS["accent"], lw=1.15, ls=":", label="Soft-BC PINN (BC penalty)")
    ax.axvline(1500, color="#444444", ls="--", lw=1.0)
    ax.text(750, 0.9, "Phase 1: Adam", fontsize=7.8, color="#444444", ha="center")
    ax.text(1555, 0.35, "Phase 2:\nL-BFGS", fontsize=7.8, color="#333333", va="top")
    ax.set_ylabel("Loss component")
    ax.set_title("(a) Training Convergence ($n=0$)")
    ax.legend(frameon=True, framealpha=0.92, loc="lower left", fontsize=7.1)

    ax = axes[1]
    for n in range(4):
        hn = hard_run["histories"][str(n)]
        ax.plot(hn["step"], hn["energy"], color=STATE_COLORS[n], lw=1.45, label=f"$n={n}$")
        ax.axhline(n + 0.5, color=STATE_COLORS[n], ls=":", lw=0.85, alpha=0.7)
    ax.axvline(1500, color="#444444", ls="--", lw=1.0)
    ax.set_xlabel("Optimisation step")
    ax.set_ylabel(r"Rayleigh quotient $E_{\mathrm{RQ}}(\boldsymbol{\theta})$")
    ax.set_ylim(0.0, 5.2)
    ax.set_title("(b) Eigenvalue Discovery Across States (Hard-BC)")
    ax.legend(frameon=True, framealpha=0.92, ncol=2, loc="upper right", fontsize=7.3)

    fig.tight_layout(h_pad=0.7)
    save_fig(fig, "fig6_training_dynamics")


def fig7_architecture_heatmap(data: dict) -> None:
    """LLM-assisted."""
    arch = data["architecture_scan"]
    layers = [1, 2, 3, 4]
    widths = [16, 32, 64, 128]

    mse_grid = np.zeros((len(layers), len(widths)))
    time_grid = np.zeros((len(layers), len(widths)))

    for i, hl in enumerate(layers):
        for j, hu in enumerate(widths):
            v = arch[f"L{hl}_W{hu}"]
            mse_grid[i, j] = np.log10(max(v["mse_mean"], 1e-15))
            time_grid[i, j] = v["elapsed_s_mean"]

    best_i, best_j = np.unravel_index(np.argmin(mse_grid), mse_grid.shape)

    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    im = ax.imshow(mse_grid, cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(len(widths)))
    ax.set_xticklabels(widths)
    ax.set_yticks(range(len(layers)))
    ax.set_yticklabels(layers)
    ax.set_xlabel("Hidden units per layer $W$")
    ax.set_ylabel("Number of hidden layers $L_h$")
    ax.set_title(r"Architecture Scan: $\log_{10}(\mathrm{MSE})$ and Runtime ($n=0$)")
    ax.grid(False)

    for i in range(len(layers)):
        for j in range(len(widths)):
            val = mse_grid[i, j]
            t_val = time_grid[i, j]
            txt_c = "white" if val > np.median(mse_grid) else "black"
            ax.text(j, i, f"{val:.2f}\n({t_val:.1f}s)", ha="center", va="center", color=txt_c, fontsize=7.8)

    ax.add_patch(
        Rectangle(
            (best_j - 0.5, best_i - 0.5),
            1.0,
            1.0,
            fill=False,
            edgecolor="#D62728",
            lw=2.2,
            zorder=4,
        )
    )
    fig.colorbar(im, ax=ax, shrink=0.90, label=r"$\log_{10}(\mathrm{Test\ MSE})$")

    fig.tight_layout()
    save_fig(fig, "fig7_architecture_heatmap")


def fig8_activations(data: dict) -> None:
    """LLM-assisted."""
    fig, ax = plt.subplots(figsize=(4.8, 3.05))

    acts = ["sin", "tanh", "sigmoid", "silu", "relu"]
    labels = [r"$\sin$", r"$\tanh$", "Sigmoid", "SiLU", "ReLU"]
    means = np.array([data["activation_study"][a]["mse_mean"] for a in acts])
    stds = np.array([data["activation_study"][a]["mse_std"] for a in acts])
    bar_colors = ["#2A8C6E", "#2E6F9E", "#5E86A8", "#8A9EB3", COLORS["fail"]]

    x_pos = np.arange(len(acts))
    act_err = [np.minimum(stds, 0.72 * means), stds]
    ax.bar(x_pos, means, yerr=act_err, capsize=3.2, color=bar_colors, alpha=0.92, width=0.62)
    ax.set_yscale("log")
    ax.set_ylim(3e-9, 8e-2)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Wavefunction Test MSE ($n=0$)")
    ax.set_title("Activation Function Comparison ($2\\times 32$, Hard-BC)")
    ax.annotate(
        r"$\mathrm{ReLU}''(x)=0$ a.e.",
        xy=(3.62, means[4] * 0.55),
        xytext=(1.75, means[4] * 0.14),
        arrowprops=dict(arrowstyle="->", color=COLORS["fail"], lw=1.0),
        fontsize=7.8,
        color=COLORS["fail"],
        fontweight="bold",
    )

    fig.tight_layout()
    save_fig(fig, "fig8_activations")


def fig9_optimisers(data: dict) -> None:
    """LLM-assisted."""
    fig, ax = plt.subplots(figsize=(4.8, 3.1))

    opt_keys = ["adam_1e-3", "adam_5e-3", "adam_1e-2", "adam_3e-2", "adam_lbfgs"]
    o_means = np.array([data["optimizer_study"][k]["mse_mean"] for k in opt_keys])
    o_stds = np.array([data["optimizer_study"][k]["mse_std"] for k in opt_keys])
    o_times = [data["optimizer_study"][k]["elapsed_s_mean"] for k in opt_keys]

    opt_labels = [
        f"Adam\n$10^{{-3}}$\n({o_times[0]:.1f}s)",
        f"Adam\n$5\\cdot 10^{{-3}}$\n({o_times[1]:.1f}s)",
        f"Adam\n$10^{{-2}}$\n({o_times[2]:.1f}s)",
        f"Adam\n$3\\cdot 10^{{-2}}$\n({o_times[3]:.1f}s)",
        f"Adam +\nL-BFGS\n({o_times[4]:.1f}s)",
    ]
    # Sequential slate-blue gradient for Adam learning rates + emerald-teal for hybrid winner
    o_colors = ["#9BB1C7", "#7393B3", "#4A749E", "#2C557E", COLORS["soft"]]

    x_pos = np.arange(len(opt_keys))
    opt_err = [np.minimum(o_stds, 0.72 * o_means), o_stds]
    ax.bar(x_pos, o_means, yerr=opt_err, capsize=3.2, color=o_colors, alpha=0.94, width=0.62)
    ax.set_yscale("log")
    ax.set_ylim(3e-8, 1.2e-2)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(opt_labels, fontsize=7.6)
    ax.set_ylabel("Wavefunction Test MSE ($n=0$)")
    ax.set_title("Optimiser & Learning Rate Comparison ($n=0$)")
    ax.annotate(
        r"$\sim 100\times$ lower",
        xy=(4.0, o_means[4] + o_stds[4]),
        xytext=(3.95, 4.5e-6),
        arrowprops=dict(arrowstyle="->", color=COLORS["soft"], lw=0.95),
        fontsize=7.6,
        color=COLORS["soft"],
        ha="center",
    )

    fig.tight_layout()
    save_fig(fig, "fig9_optimisers")


def fig10_collocation(data: dict) -> None:
    """LLM-assisted."""
    fig, axes = plt.subplots(2, 1, figsize=(4.8, 4.45), sharex=True)

    ncs = np.array([32, 64, 128, 256, 512], dtype=float)
    placements = [
        ("uniform", "Uniform", COLORS["fd"], "o", -0.05, 1.25),
        ("chebyshev", "Chebyshev", COLORS["soft"], "^", -0.017, 1.25),
        ("gaussian", "Centre-dense (sinh)", COLORS["accent"], "D", 0.017, 1.25),
        ("random", "Random", COLORS["hard"], "s", 0.05, 1.85),
    ]

    ax = axes[0]
    for key, label, col, mk, offset, lw in placements:
        ms = np.array([data["collocation_study"][f"{key}_{int(nc)}"]["mse_mean"] for nc in ncs])
        ss = np.array([data["collocation_study"][f"{key}_{int(nc)}"]["mse_std"] for nc in ncs])
        x_pos = ncs * (2.0**offset)
        err_low = np.minimum(ss, 0.55 * ms)
        ax.errorbar(
            x_pos, ms, yerr=[err_low, ss],
            marker=mk, ms=4.2, lw=lw, capsize=2.4, elinewidth=0.95,
            alpha=0.95 if key == "random" else 0.78,
            color=col, label=label,
        )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlim(24, 680)
    ax.set_ylim(4.5e-8, 1.8e-5)
    ax.set_ylabel("Test MSE ($n=0$)")
    ax.set_title("(a) Wavefunction Test MSE vs. Collocation Count")
    ax.legend(frameon=True, framealpha=0.95, ncol=2, loc="upper right", fontsize=7.1)

    ax = axes[1]
    for key, label, col, mk, offset, lw in placements:
        ms = np.array([data["collocation_study"][f"{key}_{int(nc)}"]["E_rel_err_mean"] for nc in ncs])
        ss = np.array([data["collocation_study"][f"{key}_{int(nc)}"]["E_rel_err_std"] for nc in ncs])
        x_pos = ncs * (2.0**offset)
        err_low = np.minimum(ss, 0.55 * ms)
        ax.errorbar(
            x_pos, ms, yerr=[err_low, ss],
            marker=mk, ms=4.2, lw=lw, capsize=2.4, elinewidth=0.95,
            alpha=0.95 if key == "random" else 0.78,
            color=col, label=label,
        )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlim(24, 680)
    ax.set_xticks(ncs)
    ax.set_xticklabels([str(int(n)) for n in ncs])
    ax.set_ylim(8e-6, 4e-2)
    ax.set_xlabel("Number of collocation points $N_c$")
    ax.set_ylabel(r"Rel. energy error $|E_{\mathrm{pred}}-E_0|/E_0$")
    ax.set_title("(b) Eigenvalue Error vs. Collocation Count")

    fig.tight_layout(h_pad=0.75)
    save_fig(fig, "fig10_collocation")


def fig11_wbc_sensitivity(data: dict) -> None:
    """LLM-assisted."""
    fig, ax = plt.subplots(figsize=(4.8, 3.15))

    wbcs = np.array([0.01, 0.1, 1.0, 10.0, 100.0, 1000.0])
    mse_m = np.array([data["w_bc_study"][f"wbc_{w}"]["mse_mean"] for w in wbcs])
    mse_s = np.array([data["w_bc_study"][f"wbc_{w}"]["mse_std"] for w in wbcs])
    # Convert MSE to RMSE = sqrt(MSE) so both curves share amplitude units |psi|
    rmse_m = np.sqrt(mse_m)
    rmse_s = 0.5 * mse_s / np.maximum(rmse_m, 1e-15)
    bc_m = np.array([data["w_bc_study"][f"wbc_{w}"]["bc_max_abs_mean"] for w in wbcs])
    bc_s = np.array([data["w_bc_study"][f"wbc_{w}"]["bc_max_abs_std"] for w in wbcs])

    ax.axvspan(1.0, 100.0, color="#888888", alpha=0.09, zorder=0)
    ax.text(10.0, 5.5e-3, "Balanced regime", ha="center", va="top", fontsize=7.4, color="#444444")

    ax.errorbar(
        wbcs, bc_m, yerr=[np.minimum(bc_s, 0.55 * bc_m), bc_s],
        marker="s", ms=4.4, lw=1.55, ls="--", capsize=2.5, elinewidth=0.95,
        color=COLORS["hard"], label=r"Boundary error $\max|\psi(\pm L)|$",
    )
    ax.errorbar(
        wbcs, rmse_m, yerr=[np.minimum(rmse_s, 0.55 * rmse_m), rmse_s],
        marker="o", ms=4.4, lw=1.65, capsize=2.5, elinewidth=0.95,
        color=COLORS["soft"], label=r"Interior Test RMSE ($\sqrt{\mathrm{MSE}}$)",
    )
    ax.annotate(
        "Penalty dominates\nresidual",
        xy=(1000.0, rmse_m[-1] * 0.85),
        xytext=(240.0, 2.6e-4),
        arrowprops=dict(arrowstyle="->", color=COLORS["soft"], lw=0.95),
        fontsize=7.3,
        color=COLORS["soft"],
        ha="center",
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(3e-6, 9e-3)
    ax.set_xlabel(r"Boundary penalty weight $w_{\mathrm{BC}}$")
    ax.set_ylabel("Amplitude error (log)")
    ax.set_title(r"Soft-BC PINN Sensitivity to $w_{\mathrm{BC}}$ ($n=0$)")
    ax.legend(frameon=True, framealpha=0.95, loc="lower left", fontsize=7.3)

    fig.tight_layout()
    save_fig(fig, "fig11_wbc_sensitivity")


def fig12_runtime_accuracy(data: dict) -> None:
    """LLM-assisted."""
    fd_map = {row["N_interior"]: row for row in data["fd_convergence"]}
    hard_runs = [r for r in data["main_comparison"] if r["mode"] == "hard"]
    soft_runs = [r for r in data["main_comparison"] if r["mode"] == "soft"]
    arch_best = data["architecture_scan"]["L4_W32"]

    methods = [
        "FD ($N=2560$)",
        "FD ($N=320$)",
        "Hard-BC ($4\\times 32$)",
        "Hard-BC ($2\\times 48$)",
        "Soft-BC ($2\\times 48$)",
    ]
    times = [
        fd_map[2560]["elapsed_s_mean"],
        fd_map[320]["elapsed_s_mean"],
        arch_best["elapsed_s_mean"],
        float(np.mean([r["states"][0]["elapsed_s"] for r in hard_runs])),
        float(np.mean([r["states"][0]["elapsed_s"] for r in soft_runs])),
    ]
    mses = [
        fd_map[2560]["states"][0]["mse"],
        fd_map[320]["states"][0]["mse"],
        arch_best["mse_mean"],
        float(np.mean([r["states"][0]["mse"] for r in hard_runs])),
        float(np.mean([r["states"][0]["mse"] for r in soft_runs])),
    ]
    bar_colors = [
        COLORS["fd"],
        COLORS["fd_coarse"],
        COLORS["hard"],
        COLORS["hard_soft"],
        COLORS["soft"],
    ]

    y = np.arange(len(methods))
    fig, axes = plt.subplots(2, 1, figsize=(4.8, 4.35))

    # Top: Wall-clock runtime (log scale, shorter = faster)
    ax = axes[0]
    t_left = 1e-5
    ax.barh(y, [t - t_left for t in times], left=t_left, height=0.58, color=bar_colors, alpha=0.92)
    ax.set_xscale("log")
    ax.set_xlim(t_left, 3.5e2)
    ax.set_yticks(y)
    ax.set_yticklabels(methods, fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlabel("Wall-clock time (s, log scale)")
    ax.set_title("(a) Runtime Comparison (shorter is faster)")
    ax.grid(axis="y", visible=False)
    for yi, t in zip(y, times):
        lbl = f"{t * 1e3:.2f} ms" if t < 0.1 else f"{t:.1f} s"
        ax.text(t * 1.35, yi, lbl, va="center", ha="left", fontsize=7.6, color="#222222")

    # Bottom: Ground-state Test MSE (log scale, shorter = more accurate)
    ax = axes[1]
    m_left = 1e-15
    ax.barh(y, [m - m_left for m in mses], left=m_left, height=0.58, color=bar_colors, alpha=0.92)
    ax.set_xscale("log")
    ax.set_xlim(m_left, 2e-4)
    ax.set_yticks(y)
    ax.set_yticklabels(methods, fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlabel("Ground-state Test MSE (log scale)")
    ax.set_title("(b) Accuracy Comparison (shorter is more accurate)")
    ax.grid(axis="y", visible=False)
    for yi, m in zip(y, mses):
        ax.text(m * 1.45, yi, _fmt_sci(m), va="center", ha="left", fontsize=7.6, color="#222222")

    fig.tight_layout(h_pad=0.9)
    save_fig(fig, "fig12_runtime_accuracy")


def main() -> None:
    """LLM-assisted."""
    res_path = RESULTS_DIR / "experiment_results.json"
    with open(res_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print("Generating 12 single-column publication figures...")
    fig1_fd_convergence(data)
    fig2_eigenstates(data)
    fig3_pointwise_error(data)
    fig4_multistate_comparison(data)
    fig5_seed_variability(data)
    fig6_training_dynamics(data)
    fig7_architecture_heatmap(data)
    fig8_activations(data)
    fig9_optimisers(data)
    fig10_collocation(data)
    fig11_wbc_sensitivity(data)
    fig12_runtime_accuracy(data)
    print(f"All 12 figures saved to {FIG_DIR}")


if __name__ == "__main__":
    main()
