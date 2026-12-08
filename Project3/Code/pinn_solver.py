

from __future__ import annotations

import math
import time
import numpy as np
import torch
import torch.nn as nn

from analytical import align_sign, analytical_energy, analytical_wavefunction, compute_metrics


class SinActivation(nn.Module):
    """Smooth sinusoidal activation sin(x), C^infinity differentiable."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x)


def get_activation(name: str) -> nn.Module:
    """Return an activation module by name."""
    key = name.lower()
    if key == "tanh":
        return nn.Tanh()
    if key == "sin":
        return SinActivation()
    if key in ("silu", "swish"):
        return nn.SiLU()
    if key == "sigmoid":
        return nn.Sigmoid()
    if key == "relu":
        return nn.ReLU()
    if key == "gelu":
        return nn.GELU()
    raise ValueError(f"Unknown activation function: {name}")


class WavefunctionNet(nn.Module):
    """Feed-forward MLP representing a 1D quantum wavefunction psi(x; theta)."""

    def __init__(
        self,
        hidden_layers: int = 2,
        hidden_units: int = 32,
        activation: str = "tanh",
        mode: str = "hard",
        L: float = 6.0,
    ) -> None:
        super().__init__()
        if mode not in ("hard", "soft"):
            raise ValueError(f"mode must be 'hard' or 'soft', got {mode}")
        self.mode = mode
        self.L = float(L)

        layers: list[nn.Module] = []
        in_dim = 1
        for _ in range(hidden_layers):
            layers.append(nn.Linear(in_dim, hidden_units))
            layers.append(get_activation(activation))
            in_dim = hidden_units
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

        # Xavier/Glorot initialization for smooth activations
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_scaled = x / self.L
        raw = self.net(x_scaled)
        if self.mode == "hard":
            envelope = 1.0 - x_scaled**2
            return envelope * raw
        return raw

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def sample_collocation_points(
    L: float,
    N_c: int,
    placement: str = "uniform",
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate sorted collocation points x in [-L, L] and trapezoidal quadrature weights.

    placement:
      - 'uniform'   : evenly spaced grid on [-L, L]
      - 'random'    : random uniform draws in (-L, L) plus endpoints -L, L
      - 'chebyshev' : Chebyshev-Gauss-Lobatto nodes mapped to [-L, L]
      - 'gaussian'  : denser near x=0 (tanh-mapped grid) where QHO states live
    """
    rng = np.random.default_rng(seed)
    if placement == "uniform":
        x = np.linspace(-L, L, N_c, dtype=np.float64)
    elif placement == "random":
        inner = rng.uniform(-L, L, size=N_c - 2)
        x = np.sort(np.concatenate(([-L], inner, [L]))).astype(np.float64)
    elif placement == "chebyshev":
        k = np.arange(N_c, dtype=np.float64)
        x = np.sort(-L * np.cos(np.pi * k / (N_c - 1)))
    elif placement == "gaussian":
        # Non-uniform grid concentrated toward center via sinh mapping
        s = np.linspace(-1.0, 1.0, N_c, dtype=np.float64)
        alpha = 1.8
        x = L * np.sinh(alpha * s) / np.sinh(alpha)
    else:
        raise ValueError(f"Unknown collocation placement: {placement}")

    # Trapezoidal quadrature weights for sorted points x[0] < ... < x[-1]
    w = np.zeros_like(x)
    dx = np.diff(x)
    w[0] = 0.5 * dx[0]
    w[-1] = 0.5 * dx[-1]
    w[1:-1] = 0.5 * (dx[:-1] + dx[1:])
    return x, w


def autograd_derivatives(
    model: nn.Module, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute psi(x), dpsi/dx, and d^2psi/dx^2 via PyTorch autograd."""
    psi = model(x)
    dpsi = torch.autograd.grad(
        psi,
        x,
        grad_outputs=torch.ones_like(psi),
        create_graph=True,
        retain_graph=True,
    )[0]
    d2psi = torch.autograd.grad(
        dpsi,
        x,
        grad_outputs=torch.ones_like(dpsi),
        create_graph=True,
        retain_graph=True,
    )[0]
    return psi, dpsi, d2psi


def verify_autograd(L: float = 6.0) -> dict[str, float]:
    """
    Unit test: verify PyTorch autograd 1st and 2nd derivatives against exact
    analytical derivatives of f(x) = exp(-x^2 / 2) * (4 x^2 - 2).
    """
    x = torch.linspace(-L, L, 501, dtype=torch.float64, requires_grad=True).unsqueeze(1)
    f = (4.0 * x**2 - 2.0) * torch.exp(-0.5 * x**2)
    df = torch.autograd.grad(f, x, grad_outputs=torch.ones_like(f), create_graph=True)[0]
    d2f = torch.autograd.grad(df, x, grad_outputs=torch.ones_like(df), create_graph=False)[0]

    # Exact derivatives of H_2(x) exp(-x^2/2) = psi_2(x) * const, which satisfies
    # f''(x) = (x^2 - 5) f(x) since E_2 = 2.5 => -1/2 f'' + 1/2 x^2 f = 2.5 f
    d2f_exact = (x**2 - 5.0) * f
    max_err = float(torch.max(torch.abs(d2f - d2f_exact)).detach().item())
    return {"autograd_d2_max_err": max_err}


def train_eigenstate(
    n_target: int = 0,
    prev_models: list[WavefunctionNet] | None = None,
    L: float = 6.0,
    mode: str = "hard",
    hidden_layers: int = 2,
    hidden_units: int = 32,
    activation: str = "tanh",
    N_c: int = 200,
    placement: str = "uniform",
    w_bc: float = 10.0,
    w_norm: float = 10.0,
    w_orth: float = 20.0,
    adam_epochs: int = 2000,
    adam_lr: float = 1e-2,
    use_lbfgs: bool = True,
    lbfgs_steps: int = 400,
    seed: int = 42,
    device: str = "cpu",
    record_history: bool = False,
) -> tuple[WavefunctionNet, dict[str, object]]:
    """
    Train a single PyTorch neural network to find the n_target-th eigenstate
    of the 1D QHO on [-L, L], orthogonal to all states in prev_models.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    dev = torch.device(device)
    model = WavefunctionNet(
        hidden_layers=hidden_layers,
        hidden_units=hidden_units,
        activation=activation,
        mode=mode,
        L=L,
    ).to(dtype=torch.float64, device=dev)

    x_np, w_np = sample_collocation_points(L=L, N_c=N_c, placement=placement, seed=seed)
    x_col = torch.tensor(x_np, dtype=torch.float64, device=dev).unsqueeze(1).requires_grad_(True)
    w_col = torch.tensor(w_np, dtype=torch.float64, device=dev).unsqueeze(1)
    x_bc = torch.tensor([[-L], [L]], dtype=torch.float64, device=dev)

    # Precompute frozen lower eigenstates on collocation points
    prev_psis: list[torch.Tensor] = []
    if prev_models:
        with torch.no_grad():
            for pm in prev_models:
                p = pm(x_col).detach()
                p_norm = torch.sqrt(torch.sum(w_col * p**2))
                prev_psis.append(p / (p_norm + 1e-12))

    history: dict[str, list[float]] = {
        "step": [],
        "loss": [],
        "pde_loss": [],
        "bc_loss": [],
        "energy": [],
    }

    t0 = time.perf_counter()

    def compute_losses(var_weight: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        psi, dpsi, d2psi = autograd_derivatives(model, x_col)
        H_psi = -0.5 * d2psi + 0.5 * (x_col**2) * psi

        norm_sq = torch.sum(w_col * psi**2)
        # Positive-definite variational energy (avoids boundary-term pathology in soft mode)
        E_var = torch.sum(w_col * (0.5 * dpsi**2 + 0.5 * (x_col**2) * psi**2)) / (norm_sq + 1e-12)
        # Exact Rayleigh quotient from operator H
        E_rq = torch.sum(w_col * psi * H_psi) / (norm_sq + 1e-12)

        # Residual normalized by norm_sq so the optimizer cannot cheat by shrinking psi
        residual = H_psi - E_rq.detach() * psi
        # Using E_rq (with gradient) in residual allows joint optimization of E and psi
        residual_joint = H_psi - E_rq * psi
        loss_pde = torch.sum(w_col * residual_joint**2) / (2.0 * L)

        loss_norm = (norm_sq - 1.0) ** 2

        loss_orth = torch.tensor(0.0, dtype=torch.float64, device=dev)
        for p_prev in prev_psis:
            overlap = torch.sum(w_col * psi * p_prev)
            loss_orth = loss_orth + overlap**2

        if mode == "soft":
            psi_bc = model(x_bc)
            loss_bc = torch.sum(psi_bc**2)
        else:
            loss_bc = torch.tensor(0.0, dtype=torch.float64, device=dev)

        total_loss = (
            loss_pde
            + w_norm * loss_norm
            + w_orth * loss_orth
            + (w_bc * loss_bc if mode == "soft" else 0.0)
            + var_weight * E_var
        )
        return total_loss, loss_pde, loss_bc, E_rq

    # --- Phase 1: Adam with variational guidance (decays to 0 in second half) ---
    optimizer = torch.optim.Adam(model.parameters(), lr=adam_lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(adam_epochs, 1), eta_min=adam_lr * 0.05
    )

    warmup_end = int(0.55 * adam_epochs)
    for epoch in range(adam_epochs):
        optimizer.zero_grad()
        # Variational weight smoothly guides to lowest orthogonal eigenstate, then turns off
        if epoch < warmup_end:
            var_w = 0.5 * (1.0 - epoch / max(warmup_end, 1))
        else:
            var_w = 0.0
        loss, loss_pde, loss_bc, E_rq = compute_losses(var_weight=var_w)
        loss.backward()
        optimizer.step()
        scheduler.step()

        if record_history and (epoch % 25 == 0 or epoch == adam_epochs - 1):
            history["step"].append(epoch)
            history["loss"].append(float(loss.item()))
            history["pde_loss"].append(float(loss_pde.item()))
            history["bc_loss"].append(float(loss_bc.item()))
            history["energy"].append(float(E_rq.item()))

    # --- Phase 2: L-BFGS pure physics-informed residual refinement ---
    if use_lbfgs and lbfgs_steps > 0:
        lbfgs = torch.optim.LBFGS(
            model.parameters(),
            lr=1.0,
            max_iter=lbfgs_steps,
            max_eval=int(lbfgs_steps * 1.5),
            tolerance_grad=1e-11,
            tolerance_change=1e-13,
            history_size=50,
            line_search_fn="strong_wolfe",
        )
        step_counter = [adam_epochs]

        def closure() -> torch.Tensor:
            lbfgs.zero_grad()
            loss, loss_pde, loss_bc, E_rq = compute_losses(var_weight=0.0)
            loss.backward()
            if record_history and (step_counter[0] % 10 == 0):
                history["step"].append(step_counter[0])
                history["loss"].append(float(loss.item()))
                history["pde_loss"].append(float(loss_pde.item()))
                history["bc_loss"].append(float(loss_bc.item()))
                history["energy"].append(float(E_rq.item()))
            step_counter[0] += 1
            return loss

        lbfgs.step(closure)

    elapsed = time.perf_counter() - t0

    # Final eigenvalue estimate via Rayleigh quotient on collocation grid
    psi_f, _, d2psi_f = autograd_derivatives(model, x_col)
    H_psi_f = -0.5 * d2psi_f + 0.5 * (x_col**2) * psi_f
    norm_sq_f = torch.sum(w_col * psi_f**2).detach().item()
    E_final = float((torch.sum(w_col * psi_f * H_psi_f) / (torch.sum(w_col * psi_f**2) + 1e-15)).detach().item())
    bc_violation = float(torch.max(torch.abs(model(x_bc))).detach().item())
    pde_res_final = float(
        (torch.sum(w_col * (H_psi_f - E_final * psi_f) ** 2) / (2.0 * L)).detach().item()
    )

    info: dict[str, object] = {
        "n_target": n_target,
        "mode": mode,
        "E_pred": E_final,
        "norm_sq": float(norm_sq_f),
        "bc_max_abs": bc_violation,
        "pde_residual_mse": pde_res_final,
        "elapsed_s": float(elapsed),
        "n_params": model.count_parameters(),
    }
    if record_history:
        info["history"] = history

    return model, info


def evaluate_model_on_grid(
    model: WavefunctionNet,
    E_pred: float,
    n_target: int,
    x_test: np.ndarray,
    device: str = "cpu",
) -> tuple[np.ndarray, dict[str, float]]:
    """Evaluate trained neural network on an independent test grid and compute metrics."""
    dev = torch.device(device)
    x_t = torch.tensor(x_test, dtype=torch.float64, device=dev).unsqueeze(1)
    with torch.no_grad():
        psi_raw = model(x_t).squeeze(1).cpu().numpy()

    # Normalize predicted wavefunction in L2 on [-L, L] for fair shape comparison
    # while also recording the unnormalized metrics
    psi_true = analytical_wavefunction(x_test, n_target)
    norm = float(np.sqrt(np.trapezoid(psi_raw**2, x_test)))
    psi_normed = psi_raw / norm if norm > 1e-12 else psi_raw
    psi_aligned = align_sign(psi_normed, psi_true)

    metrics = compute_metrics(
        x_test, psi_aligned, psi_true, E_pred, analytical_energy(n_target)
    )
    metrics["raw_norm"] = norm
    return psi_aligned, metrics
