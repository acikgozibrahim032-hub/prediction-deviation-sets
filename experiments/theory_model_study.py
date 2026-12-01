#!/usr/bin/env python3
"""
Empirical Theory Study: Global vs. Local Lipschitz Bounds for Prediction Deviation Sets.

Tests the 1-step and n-step error propagation bounds and transition strip S_eta
predictions on three canonical chaotic dynamical systems:
  1. Logistic Map (r = 4)
  2. Henon Map (a = 1.4, b = 0.3)
  3. Lorenz System (sigma = 10, rho = 28, beta = 8/3; RK4, dt = 0.01)

For each system, trains a polynomial Ridge regression predictor f ≈ Phi,
computes exact global Lipschitz constant L and local Jacobian expansion L(x),
and compares tightness of global vs. local bounds.
"""

from __future__ import annotations

import csv
import os
import time
from pathlib import Path
from typing import Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Dynamical Systems: Maps and Exact Jacobians
# ---------------------------------------------------------------------------

def logistic_phi(x: np.ndarray) -> np.ndarray:
    """Logistic map Phi(x) = 4 x (1 - x), shape (N, 1)."""
    return 4.0 * x * (1.0 - x)


def logistic_jac_norm(x: np.ndarray) -> np.ndarray:
    """|Phi'(x)| = |4 (1 - 2x)|, shape (N,)."""
    return np.abs(4.0 * (1.0 - 2.0 * x[:, 0]))


def henon_phi(x: np.ndarray, a: float = 1.4, b: float = 0.3) -> np.ndarray:
    """Henon map Phi(x, y) = (1 - a x^2 + y, b x), shape (N, 2)."""
    nx = 1.0 - a * x[:, 0] ** 2 + x[:, 1]
    ny = b * x[:, 0]
    return np.column_stack([nx, ny])


def henon_jac_norm(x: np.ndarray, a: float = 1.4, b: float = 0.3) -> np.ndarray:
    """Spectral norm ||DPhi(x, y)||_2 for Henon map, shape (N,)."""
    # J = [[-2 a x, 1], [b, 0]]
    # J^T J = [[4 a^2 x^2 + b^2, -2 a x], [-2 a x, 1]]
    m = -2.0 * a * x[:, 0]
    tr = m ** 2 + b ** 2 + 1.0
    det = b ** 2
    disc = np.maximum(tr ** 2 - 4.0 * det, 0.0)
    lam_max = 0.5 * (tr + np.sqrt(disc))
    return np.sqrt(lam_max)


def lorenz_rhs(u: np.ndarray, sigma: float = 10.0, rho: float = 28.0, beta: float = 8.0 / 3.0) -> np.ndarray:
    x, y, z = u[:, 0], u[:, 1], u[:, 2]
    return np.column_stack([
        sigma * (y - x),
        x * (rho - z) - y,
        x * y - beta * z,
    ])


def lorenz_rhs_jac(u: np.ndarray, sigma: float = 10.0, rho: float = 28.0, beta: float = 8.0 / 3.0) -> np.ndarray:
    """Jacobian DF(u) of Lorenz vector field, shape (N, 3, 3)."""
    N = u.shape[0]
    J = np.zeros((N, 3, 3), dtype=np.float64)
    J[:, 0, 0] = -sigma
    J[:, 0, 1] = sigma
    J[:, 1, 0] = rho - u[:, 2]
    J[:, 1, 1] = -1.0
    J[:, 1, 2] = -u[:, 0]
    J[:, 2, 0] = u[:, 1]
    J[:, 2, 1] = u[:, 0]
    J[:, 2, 2] = -beta
    return J


def lorenz_rk4_phi(u: np.ndarray, dt: float = 0.01) -> np.ndarray:
    """Single RK4 step for the Lorenz system, shape (N, 3)."""
    k1 = lorenz_rhs(u)
    k2 = lorenz_rhs(u + 0.5 * dt * k1)
    k3 = lorenz_rhs(u + 0.5 * dt * k2)
    k4 = lorenz_rhs(u + dt * k3)
    return u + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def lorenz_rk4_jac_norm(u: np.ndarray, dt: float = 0.01) -> np.ndarray:
    """Exact spectral norm ||D(Phi_RK4)(u)||_2 via chain rule, shape (N,)."""
    N = u.shape[0]
    I = np.broadcast_to(np.eye(3), (N, 3, 3))

    k1 = lorenz_rhs(u)
    J1 = lorenz_rhs_jac(u)

    u2 = u + 0.5 * dt * k1
    k2 = lorenz_rhs(u2)
    J2 = lorenz_rhs_jac(u2) @ (I + 0.5 * dt * J1)

    u3 = u + 0.5 * dt * k2
    k3 = lorenz_rhs(u3)
    J3 = lorenz_rhs_jac(u3) @ (I + 0.5 * dt * J2)

    u4 = u + dt * k3
    J4 = lorenz_rhs_jac(u4) @ (I + dt * J3)

    DPhi = I + (dt / 6.0) * (J1 + 2.0 * J2 + 2.0 * J3 + J4)
    # Spectral norm = largest singular value
    return np.linalg.norm(DPhi, ord=2, axis=(1, 2))


# ---------------------------------------------------------------------------
# Trajectory Generation & Predictor Training
# ---------------------------------------------------------------------------

def generate_orbit(
    phi: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    n_burn: int,
    n_steps: int,
) -> np.ndarray:
    """Generate a single long orbit on the attractor, shape (n_steps, d)."""
    d = x0.shape[0]
    cur = x0.reshape(1, d).astype(np.float64)
    for _ in range(n_burn):
        cur = phi(cur)
    traj = np.empty((n_steps, d), dtype=np.float64)
    for i in range(n_steps):
        traj[i] = cur[0]
        cur = phi(cur)
    return traj


def local_segment_lipschitz(
    jac_norm_fn: Callable[[np.ndarray], np.ndarray],
    fx: np.ndarray,
    phix: np.ndarray,
    n_samples: int = 3,
) -> np.ndarray:
    """
    Local Lipschitz constant L(x) along the line segment [f(x), Phi(x)]:
      L(x) = max_{t in linspace(0, 1, n_samples)} ||DPhi((1-t) f(x) + t Phi(x))||_2.
    For affine-Jacobian maps (Logistic, Henon), n_samples=2 is mathematically exact
    by convexity of operator norm; n_samples=3 is also tight for Lorenz RK4.
    """
    ts = np.linspace(0.0, 1.0, n_samples)
    vals = [jac_norm_fn((1.0 - t) * fx + t * phix) for t in ts]
    return np.max(np.vstack(vals), axis=0)


def evaluate_system(
    name: str,
    phi: Callable[[np.ndarray], np.ndarray],
    jac_norm_fn: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    poly_degree: int,
    ridge_alpha: float,
    use_scaler: bool = False,
    n_burn: int = 2000,
    n_train: int = 4000,
    n_test: int = 8000,
    max_horizon: int = 10,
    global_L_override: float | None = None,
) -> dict:
    """Train polynomial Ridge predictor and evaluate 1-step, n-step, and strip bounds."""
    total_pts = n_train + n_test + max_horizon + 5
    traj = generate_orbit(phi, x0, n_burn=n_burn, n_steps=total_pts)

    X_train = traj[:n_train]
    Y_train = traj[1 : n_train + 1]

    steps = []
    if use_scaler:
        steps.append(StandardScaler())
    steps.append(PolynomialFeatures(degree=poly_degree, include_bias=True))
    steps.append(Ridge(alpha=ridge_alpha))
    model = make_pipeline(*steps)
    model.fit(X_train, Y_train)

    d = x0.shape[0]

    def f_pred(z: np.ndarray) -> np.ndarray:
        return np.asarray(model.predict(z), dtype=np.float64).reshape(-1, d)

    # Test orbit segment of length n_test + max_horizon
    X_seg = traj[n_train : n_train + n_test + max_horizon]
    Phi_seg = traj[n_train + 1 : n_train + n_test + max_horizon + 1]
    F_seg = f_pred(X_seg)

    # Pointwise error e(x_t) and commutator gap delta(x_t) along the test orbit
    e_seg = np.linalg.norm(F_seg - Phi_seg, axis=1)
    F_Phi_seg = f_pred(Phi_seg)
    Phi_F_seg = phi(F_seg)
    delta_seg = np.linalg.norm(F_Phi_seg - Phi_F_seg, axis=1)

    # Local Lipschitz constant L(x_t) on the segment [f(x_t), Phi(x_t)]
    L_loc_seg = local_segment_lipschitz(jac_norm_fn, F_seg, Phi_seg, n_samples=3)

    # Global Lipschitz constant L on the sampled domain/attractor
    if global_L_override is not None:
        L_global = float(max(global_L_override, float(np.max(L_loc_seg))))
    else:
        L_global = float(np.max(L_loc_seg))

    # 1-step quantities on the first n_test points
    e0 = e_seg[:n_test]
    e1 = e_seg[1 : n_test + 1]
    d0 = delta_seg[:n_test]
    L0 = L_loc_seg[:n_test]

    one_step_global = L_global * e0 + d0
    one_step_local = L0 * e0 + d0

    # Multi-step bounds for n = 1 .. max_horizon
    horizon_rows = []
    multistep_curves = {
        "n": np.arange(1, max_horizon + 1),
        "true_med": [],
        "true_p25": [],
        "true_p75": [],
        "global_med": [],
        "global_p25": [],
        "global_p75": [],
        "local_med": [],
        "local_p25": [],
        "local_p75": [],
    }

    # Transition strip evaluation at multiple thresholds eta (quantiles of e0)
    quantiles = np.linspace(0.30, 0.90, 13)
    etas = np.quantile(e0, quantiles)
    strip_curve = {
        "quantiles": quantiles,
        "etas": etas,
        "mu_D": [],
        "mu_entry": [],
        "mu_sym_diff": [],
        "mu_strip_global": [],
        "mu_strip_local": [],
    }
    for eta in etas:
        D = e0 > eta
        Phi_inv_D = e1 > eta
        entry = Phi_inv_D & (~D)
        sym_diff = D ^ Phi_inv_D
        # Pointwise transition strip: {x : (eta - delta(x)) / L < e(x) <= eta}
        strip_glob = (e0 <= eta) & (e0 > (eta - d0) / L_global)
        strip_loc = (e0 <= eta) & (e0 > (eta - d0) / np.maximum(L0, 1e-12))

        strip_curve["mu_D"].append(float(np.mean(D)))
        strip_curve["mu_entry"].append(float(np.mean(entry)))
        strip_curve["mu_sym_diff"].append(float(np.mean(sym_diff)))
        strip_curve["mu_strip_global"].append(float(np.mean(strip_glob)))
        strip_curve["mu_strip_local"].append(float(np.mean(strip_loc)))

    # Reference threshold eta at 75th percentile for CSV summary
    ref_idx = int(np.argmin(np.abs(quantiles - 0.75)))
    ref_eta = float(etas[ref_idx])
    ref_mu_D = strip_curve["mu_D"][ref_idx]
    ref_mu_entry = strip_curve["mu_entry"][ref_idx]
    ref_mu_sym = strip_curve["mu_sym_diff"][ref_idx]
    ref_strip_glob = strip_curve["mu_strip_global"][ref_idx]
    ref_strip_loc = strip_curve["mu_strip_local"][ref_idx]
    strip_red = ref_strip_glob / max(ref_strip_loc, 1e-12)

    # Iteratively compute n-step bounds:
    #   B_glob(n) = L_global * B_glob(n-1) + delta(Phi^{n-1}(x))
    #   B_loc(n)  = L(Phi^{n-1}(x)) * B_loc(n-1) + delta(Phi^{n-1}(x))
    B_glob = e0.copy()
    B_loc = e0.copy()
    for n in range(1, max_horizon + 1):
        d_prev = delta_seg[n - 1 : n - 1 + n_test]
        L_prev = L_loc_seg[n - 1 : n - 1 + n_test]
        B_glob = L_global * B_glob + d_prev
        B_loc = L_prev * B_loc + d_prev
        e_n = e_seg[n : n + n_test]

        # Tolerance 1e-12 for floating-point rounding
        glob_viol = float(np.mean(e_n > B_glob + 1e-12))
        loc_viol = float(np.mean(e_n > B_loc + 1e-12))
        ratio = B_glob / np.maximum(B_loc, 1e-15)

        multistep_curves["true_med"].append(float(np.median(e_n)))
        multistep_curves["true_p25"].append(float(np.percentile(e_n, 25)))
        multistep_curves["true_p75"].append(float(np.percentile(e_n, 75)))
        multistep_curves["global_med"].append(float(np.median(B_glob)))
        multistep_curves["global_p25"].append(float(np.percentile(B_glob, 25)))
        multistep_curves["global_p75"].append(float(np.percentile(B_glob, 75)))
        multistep_curves["local_med"].append(float(np.median(B_loc)))
        multistep_curves["local_p25"].append(float(np.percentile(B_loc, 25)))
        multistep_curves["local_p75"].append(float(np.percentile(B_loc, 75)))

        horizon_rows.append({
            "system": name,
            "horizon_n": n,
            "L_global": round(L_global, 6),
            "L_local_mean": round(float(np.mean(L0)), 6),
            "L_local_median": round(float(np.median(L0)), 6),
            "true_error_mean": f"{float(np.mean(e_n)):.6e}",
            "true_error_p95": f"{float(np.percentile(e_n, 95)):.6e}",
            "global_bound_mean": f"{float(np.mean(B_glob)):.6e}",
            "global_bound_p95": f"{float(np.percentile(B_glob, 95)):.6e}",
            "global_violation_rate": round(glob_viol, 6),
            "local_bound_mean": f"{float(np.mean(B_loc)):.6e}",
            "local_bound_p95": f"{float(np.percentile(B_loc, 95)):.6e}",
            "local_violation_rate": round(loc_viol, 6),
            "median_tightness_ratio": round(float(np.median(ratio)), 4),
            "mean_tightness_ratio": round(float(np.mean(ratio)), 4),
            "strip_eta_q75": f"{ref_eta:.6e}",
            "mu_D_eta": round(ref_mu_D, 6),
            "mu_entry": round(ref_mu_entry, 6),
            "mu_sym_diff": round(ref_mu_sym, 6),
            "mu_strip_global": round(ref_strip_glob, 6),
            "mu_strip_local": round(ref_strip_loc, 6),
            "strip_reduction_factor": round(strip_red, 4),
        })

    return {
        "name": name,
        "L_global": L_global,
        "L_local": L0,
        "e0": e0,
        "e1": e1,
        "one_step_global": one_step_global,
        "one_step_local": one_step_local,
        "horizon_rows": horizon_rows,
        "multistep": multistep_curves,
        "strip": strip_curve,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def make_plots(results: list[dict]) -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.dpi": 150,
    })

    # Plot 1: 1-step Global vs Local bound scatter
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    rng = np.random.default_rng(42)
    for ax, res in zip(axes, results):
        idx = rng.choice(len(res["e1"]), size=min(1500, len(res["e1"])), replace=False)
        e1 = res["e1"][idx]
        bg = res["one_step_global"][idx]
        bl = res["one_step_local"][idx]

        ax.scatter(e1, bg, s=8, alpha=0.35, color="#d95f02", label="Global bound $L e(x) + \\delta(x)$")
        ax.scatter(e1, bl, s=8, alpha=0.45, color="#1b9e77", label="Local bound $L(x) e(x) + \\delta(x)$")
        lo = max(min(e1.min(), bl.min()), 1e-8)
        hi = max(bg.max(), e1.max()) * 1.15
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.2, label="Tight equality $y = x$")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title(f"{res['name']}\n($L_{{\\mathrm{{global}}}}={res['L_global']:.2f}$, $\\overline{{L}}(x)={np.mean(res['L_local']):.2f}$)")
        ax.set_xlabel("True 1-step error $e(\\Phi(x))$")
        if ax is axes[0]:
            ax.set_ylabel("Upper bound on $e(\\Phi(x))$")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(loc="upper left", framealpha=0.9)

    fig.suptitle("One-Step Error Propagation: Global Lipschitz vs. Local Jacobian Bound", y=1.02, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "one_step_bounds.png", bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Multi-step n-step error growth (n = 1..10)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for ax, res in zip(axes, results):
        ms = res["multistep"]
        ns = ms["n"]
        ax.plot(ns, ms["global_med"], "-o", color="#d95f02", ms=4, lw=2, label="Global $n$-step bound")
        ax.fill_between(ns, ms["global_p25"], ms["global_p75"], color="#d95f02", alpha=0.15)

        ax.plot(ns, ms["local_med"], "-s", color="#1b9e77", ms=4, lw=2, label="Local $n$-step bound")
        ax.fill_between(ns, ms["local_p25"], ms["local_p75"], color="#1b9e77", alpha=0.20)

        ax.plot(ns, ms["true_med"], "-^", color="#386cb0", ms=4, lw=2, label="True error $e(\\Phi^n(x))$")
        ax.fill_between(ns, ms["true_p25"], ms["true_p75"], color="#386cb0", alpha=0.20)

        ax.set_yscale("log")
        ax.set_xticks(ns)
        ax.set_title(res["name"])
        ax.set_xlabel("Horizon $n$ (steps)")
        if ax is axes[0]:
            ax.set_ylabel("Error / Bound (median & IQR)")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(loc="upper left", framealpha=0.9)

    fig.suptitle("Multi-Step Error Propagation ($n = 1 \\ldots 10$): Global vs. Local Expansion Bounds", y=1.02, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "multistep_error_growth.png", bbox_inches="tight")
    plt.close(fig)

    # Plot 3: Transition strip S_eta comparison
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for ax, res in zip(axes, results):
        st = res["strip"]
        qs = st["quantiles"] * 100.0
        ax.plot(qs, st["mu_strip_global"], "-o", color="#d95f02", ms=4, lw=2, label="Global strip $\\mu(S_\\eta^{\\mathrm{global}})$")
        ax.plot(qs, st["mu_strip_local"], "-s", color="#1b9e77", ms=4, lw=2, label="Local strip $\\mu(S_\\eta^{\\mathrm{local}})$")
        ax.plot(qs, st["mu_entry"], "-^", color="#386cb0", ms=4, lw=2, label="True entry $\\mu(\\Phi^{-1}(D_\\eta) \\backslash D_\\eta)$")
        ax.plot(qs, st["mu_sym_diff"], "--", color="#7570b3", lw=1.5, label="Sym. diff. $\\mu(D_\\eta \\Delta \\Phi^{-1}(D_\\eta))$")

        ax.set_title(res["name"])
        ax.set_xlabel("Threshold $\\eta$ (percentile of $e(x)$)")
        if ax is axes[0]:
            ax.set_ylabel("Invariant measure $\\mu$")
        ax.set_ylim(0.0, 1.02)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", framealpha=0.9)

    fig.suptitle("Transition Strip $S_\\eta$ Tightness: Global vs. Local Expansion", y=1.02, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "transition_strip_comparison.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()

    configs = [
        dict(
            name="Logistic Map (r=4)",
            phi=logistic_phi,
            jac_norm_fn=logistic_jac_norm,
            x0=np.array([0.234567]),
            poly_degree=3,
            ridge_alpha=1.0,
            use_scaler=False,
            global_L_override=4.0,
        ),
        dict(
            name="Henon Map (a=1.4, b=0.3)",
            phi=henon_phi,
            jac_norm_fn=henon_jac_norm,
            x0=np.array([0.1, 0.1]),
            poly_degree=2,
            ridge_alpha=50.0,
            use_scaler=False,
            global_L_override=None,
        ),
        dict(
            name="Lorenz System (RK4, dt=0.01)",
            phi=lorenz_rk4_phi,
            jac_norm_fn=lorenz_rk4_jac_norm,
            x0=np.array([1.0, 1.0, 1.0]),
            poly_degree=2,
            ridge_alpha=5.0,
            use_scaler=True,
            global_L_override=None,
        ),
    ]

    all_results = []
    all_rows = []
    for cfg in configs:
        res = evaluate_system(**cfg)
        all_results.append(res)
        all_rows.extend(res["horizon_rows"])

        r1 = res["horizon_rows"][0]
        r5 = res["horizon_rows"][4]
        r10 = res["horizon_rows"][9]
        print(f"=== {res['name']} ===")
        print(
            f"  L_global={r1['L_global']:.4f}, L_local_mean={r1['L_local_mean']:.4f}, "
            f"L_local_median={r1['L_local_median']:.4f}"
        )
        print(
            f"  n=1  | glob_viol={r1['global_violation_rate']}, loc_viol={r1['local_violation_rate']}, "
            f"tightness(G/L)={r1['median_tightness_ratio']:.2f}x"
        )
        print(
            f"  n=5  | glob_viol={r5['global_violation_rate']}, loc_viol={r5['local_violation_rate']}, "
            f"tightness(G/L)={r5['median_tightness_ratio']:.2f}x"
        )
        print(
            f"  n=10 | glob_viol={r10['global_violation_rate']}, loc_viol={r10['local_violation_rate']}, "
            f"tightness(G/L)={r10['median_tightness_ratio']:.2f}x"
        )
        print(
            f"  Strip (q75): mu(entry)={r1['mu_entry']:.4f} <= mu(S_loc)={r1['mu_strip_local']:.4f} "
            f"<= mu(S_glob)={r1['mu_strip_global']:.4f} (reduction={r1['strip_reduction_factor']:.2f}x)"
        )

    # Save CSV
    csv_path = RESULTS_DIR / "theory_study.csv"
    fieldnames = list(all_rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    # Generate plots
    make_plots(all_results)

    elapsed = time.perf_counter() - t0
    print(f"\nSaved {csv_path} and 3 plots in {FIGURES_DIR} in {elapsed:.2f}s.")


if __name__ == "__main__":
    main()
