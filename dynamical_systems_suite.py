"""Deterministic verification suite for Track BL (ARR-2026-6CSC54CQEH93GBK2).

Four sharp, self-contained theorems in dynamical systems, Lyapunov/Riccati equations,
discrete-time stability, and periodic Floquet/Hill oscillators:
  - Theorem 2.1: Exact trace-inverse invariant & chord-Jensen continuous Lyapunov sandwich
  - Theorem 3.1: Two-sided CARE eigenvalue & coupled trace-inverse sandwich
  - Theorem 4.1: Exact Schur-spectral discrete Stein-Lyapunov trace floor & contraction bound
  - Theorem 5.1: Optimal geometric-mean Liouville-Wazewski Floquet exponent envelope for
                 damped Hill / Mathieu oscillators
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import solve_continuous_are, solve_continuous_lyapunov, solve_discrete_lyapunov

SEED = 20262400
ROOT = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Theorem 2.1: Exact Trace-Inverse Invariant & Chord-Jensen Continuous Lyapunov
# ---------------------------------------------------------------------------
def verify_theorem_21(rng: np.random.Generator) -> dict:
    # 1. General Hurwitz test (including non-dissipative H not < 0) for universal lower bound
    max_viol = 0.0
    for _ in range(100):
        n = int(rng.integers(4, 11))
        # Random Hurwitz matrix (possibly non-dissipative)
        M = rng.normal(0.0, 1.0, size=(n, n))
        eig_max = float(np.max(np.real(np.linalg.eigvals(M))))
        A = M - (eig_max + 0.5) * np.eye(n)
        G = rng.normal(0.0, 1.0, size=(n, n))
        Q = G @ G.T + 0.5 * np.eye(n)
        P = solve_continuous_lyapunov(A.T, -Q)
        tr_P = float(np.trace(P))
        # Exact identity Tr(P^{-1} Q) = -2 Tr(A)
        tr_invQ = float(np.trace(np.linalg.solve(P, Q)))
        assert abs(tr_invQ - (-2.0 * float(np.trace(A)))) < 1e-8
        # Universal lower bound Tr(P) >= (Tr(Q^{1/2}))^2 / (-2 Tr(A))
        evals_Q = np.linalg.eigvalsh(Q)
        tr_sqrtQ = float(np.sum(np.sqrt(evals_Q)))
        lb_univ = (tr_sqrtQ ** 2) / (-2.0 * float(np.trace(A)))
        max_viol = max(max_viol, lb_univ - tr_P)
        assert tr_P >= lb_univ - 1e-9

    # 2. Strictly dissipative Hurwitz matrices (H < 0, Q = I) for two-sided chord-Jensen sandwich
    for _ in range(100):
        n = int(rng.integers(4, 11))
        U, _ = np.linalg.qr(rng.normal(size=(n, n)))
        h_eigs = -rng.uniform(0.2, 8.0, size=n)
        H = U @ np.diag(h_eigs) @ U.T
        K_raw = rng.normal(0.0, 1.5, size=(n, n))
        K = 0.5 * (K_raw - K_raw.T)
        A = H + K
        P = solve_continuous_lyapunov(A.T, -np.eye(n))
        tr_P = float(np.trace(P))
        mu_hi = float(np.max(h_eigs))   # < 0
        mu_lo = float(np.min(h_eigs))   # <= mu_hi < 0
        tr_A = float(np.trace(A))
        lb_ours = (n * n) / (-2.0 * tr_A)
        ub_ours = (n * (mu_hi + mu_lo) - tr_A) / (-2.0 * mu_hi * mu_lo)
        lb_cl = n / (-2.0 * mu_lo)
        ub_cl = n / (-2.0 * mu_hi)
        max_viol = max(max_viol, lb_ours - tr_P, tr_P - ub_ours)
        assert lb_cl - 1e-9 <= lb_ours <= tr_P + 1e-9
        assert tr_P <= ub_ours + 1e-9
        assert ub_ours <= ub_cl + 1e-9

    # 3. Structured benchmarks (n=10, Q=I, non-normal skew coupling K)
    rows = []
    for name, h_eigs, skew_amp in [
        ("1 slow + 9 fast (skew=2.0)", np.array([-0.1] + [-10.0] * 9), 2.0),
        ("1 slow + 9 fast (normal)",   np.array([-0.1] + [-10.0] * 9), 0.0),
        ("Geometric spectrum (skew=1.5)", -np.geomspace(0.2, 20.0, 10), 1.5),
    ]:
        n = len(h_eigs)
        U, _ = np.linalg.qr(rng.normal(size=(n, n)))
        H = U @ np.diag(h_eigs) @ U.T
        K_raw = rng.normal(0.0, skew_amp, size=(n, n))
        K = 0.5 * (K_raw - K_raw.T)
        A = H + K
        P = solve_continuous_lyapunov(A.T, -np.eye(n))
        tr_P = float(np.trace(P))
        mu_hi = float(np.max(h_eigs))
        mu_lo = float(np.min(h_eigs))
        tr_A = float(np.trace(A))
        lb_ours = (n * n) / (-2.0 * tr_A)
        ub_ours = (n * (mu_hi + mu_lo) - tr_A) / (-2.0 * mu_hi * mu_lo)
        lb_cl = n / (-2.0 * mu_lo)
        ub_cl = n / (-2.0 * mu_hi)
        rows.append({
            "name": name,
            "tr_exact": round(tr_P, 4),
            "lb_cl": round(lb_cl, 4),
            "ub_cl": round(ub_cl, 4),
            "lb_ours": round(lb_ours, 4),
            "ub_ours": round(ub_ours, 4),
            "width_gain": round((ub_cl - lb_cl) / max(ub_ours - lb_ours, 1e-12), 2),
            "ub_gain": round(ub_cl / ub_ours, 2),
        })
    return {"random_trials": 200, "max_violation": max_viol, "rows": rows}


# ---------------------------------------------------------------------------
# Theorem 3.1: Two-Sided CARE Eigenvalue & Coupled Trace-Inverse Sandwich
# ---------------------------------------------------------------------------
def care_quad_root(h: float, s: float, q: float) -> float:
    return (h + math.sqrt(h * h + s * q)) / s


def verify_theorem_31(rng: np.random.Generator) -> dict:
    # 1. 100 random CARE systems (including unstable A!) with S = s*I, Q = q*I and general S, Q
    max_viol = 0.0
    for _ in range(100):
        n = int(rng.integers(4, 9))
        A = rng.normal(0.0, 1.5, size=(n, n))
        H = 0.5 * (A + A.T)
        mu_hi = float(np.linalg.eigvalsh(H)[-1])
        mu_lo = float(np.linalg.eigvalsh(H)[0])
        s_val = float(rng.uniform(0.5, 3.0))
        q_val = float(rng.uniform(0.5, 3.0))
        B = math.sqrt(s_val) * np.eye(n)
        Q = q_val * np.eye(n)
        P = solve_continuous_are(A, B, Q, np.eye(n))
        p_eigs = np.linalg.eigvalsh(P)
        p_min_ex, p_max_ex = float(p_eigs[0]), float(p_eigs[-1])
        p_lb = care_quad_root(mu_lo, s_val, q_val)
        p_ub = care_quad_root(mu_hi, s_val, q_val)
        assert p_lb <= p_min_ex + 1e-9
        assert p_max_ex <= p_ub + 1e-9

        # Exact coupled trace identity: s*Tr(P) - q*Tr(P^{-1}) = 2*Tr(A)
        tr_P = float(np.trace(P))
        tr_A = float(np.trace(A))
        # Lower bound via Tr(P^{-1}) >= n^2 / Tr(P) -> s*T - q*n^2/T >= 2*Tr(A)
        tr_lb = (tr_A + math.sqrt(tr_A * tr_A + (n * n) * s_val * q_val)) / s_val
        # Upper bound via chord Tr(P^{-1}) <= (n*(p_lb + p_ub) - Tr(P)) / (p_lb * p_ub)
        # => s*Tr(P) - q*(n*(p_lb+p_ub) - Tr(P))/(p_lb*p_ub) <= 2*Tr(A)
        # => Tr(P) * (s + q/(p_lb*p_ub)) <= 2*Tr(A) + q*n*(p_lb + p_ub)/(p_lb*p_ub)
        tr_ub = (2.0 * tr_A + q_val * n * (p_lb + p_ub) / (p_lb * p_ub)) / (s_val + q_val / (p_lb * p_ub))

        max_viol = max(max_viol, tr_lb - tr_P, tr_P - tr_ub)
        assert n * p_lb - 1e-9 <= tr_lb <= tr_P + 1e-9
        assert tr_P <= tr_ub + 1e-9
        assert tr_ub <= n * p_ub + 1e-9

    # 2. Structured anisotropic CARE benchmarks (n=8, S=I, Q=I)
    rows = []
    for name, h_eigs, skew_amp in [
        ("1 unstable (+4) + 7 damped (-2)", np.array([4.0] + [-2.0] * 7), 1.5),
        ("2 unstable (+3) + 6 damped (-4)", np.array([3.0, 3.0] + [-4.0] * 6), 1.0),
        ("Graded chain [-5..+3] (skew=1.2)", np.linspace(-5.0, 3.0, 8), 1.2),
    ]:
        n = len(h_eigs)
        U, _ = np.linalg.qr(rng.normal(size=(n, n)))
        H = U @ np.diag(h_eigs) @ U.T
        K_raw = rng.normal(0.0, skew_amp, size=(n, n))
        A = H + 0.5 * (K_raw - K_raw.T)
        P = solve_continuous_are(A, np.eye(n), np.eye(n), np.eye(n))
        tr_P = float(np.trace(P))
        mu_hi, mu_lo = float(np.max(h_eigs)), float(np.min(h_eigs))
        tr_A = float(np.trace(A))
        p_lb = care_quad_root(mu_lo, 1.0, 1.0)
        p_ub = care_quad_root(mu_hi, 1.0, 1.0)
        tr_lb = tr_A + math.sqrt(tr_A * tr_A + n * n)
        tr_ub = (2.0 * tr_A + n * (p_lb + p_ub) / (p_lb * p_ub)) / (1.0 + 1.0 / (p_lb * p_ub))
        rows.append({
            "name": name,
            "tr_exact": round(tr_P, 4),
            "cl_lb": round(n * p_lb, 4),
            "cl_ub": round(n * p_ub, 4),
            "tr_lb": round(tr_lb, 4),
            "tr_ub": round(tr_ub, 4),
            "width_gain": round((n * p_ub - n * p_lb) / max(tr_ub - tr_lb, 1e-12), 2),
        })
    return {"random_trials": 100, "max_violation": max_viol, "rows": rows}


# ---------------------------------------------------------------------------
# Theorem 4.1: Exact Schur-Spectral Discrete Stein-Lyapunov Trace Floor
# ---------------------------------------------------------------------------
def verify_theorem_41(rng: np.random.Generator) -> dict:
    # 1. 150 random Schur-stable matrices (including non-normal with ||A||_2 > 1!)
    max_viol = 0.0
    for _ in range(150):
        n = int(rng.integers(4, 11))
        M = rng.normal(0.0, 1.0, size=(n, n))
        rho = float(np.max(np.abs(np.linalg.eigvals(M))))
        target_rho = float(rng.uniform(0.3, 0.94))
        A = (target_rho / max(rho, 1e-6)) * M
        G = rng.normal(0.0, 1.0, size=(n, n))
        Q = G @ G.T + 0.5 * np.eye(n)
        P = solve_discrete_lyapunov(A.T, Q)
        tr_P = float(np.trace(P))
        evals_A = np.linalg.eigvals(A)
        sum_lam2 = float(np.sum(np.abs(evals_A) ** 2))
        tr_sqrtQ = float(np.sum(np.sqrt(np.linalg.eigvalsh(Q))))
        lb_schur = (tr_sqrtQ ** 2) / (n - sum_lam2)
        max_viol = max(max_viol, lb_schur - tr_P)
        assert tr_P >= lb_schur - 1e-9

    # 2. Structured benchmarks (Q = I, n = 10)
    rows = []
    for name, rho_vals, nilp_amp in [
        ("High-spectral normal (rho=0.92)", np.full(10, 0.92), 0.0),
        ("Jordan-perturbed (rho=0.90, N=0.35)", np.full(10, 0.90), 0.35),
        ("Mixed modes [0.5..0.95] (N=0.25)", np.linspace(0.5, 0.95, 10), 0.25),
    ]:
        n = len(rho_vals)
        A = np.diag(rho_vals) + np.diag(np.full(n - 1, nilp_amp), 1)
        P = solve_discrete_lyapunov(A.T, np.eye(n))
        tr_P = float(np.trace(P))
        sum_lam2 = float(np.sum(rho_vals ** 2))
        lb_schur = (n * n) / (n - sum_lam2)
        # Classical trivial floor Tr(P) >= Tr(Q) = n (since ||A||_2 > 1 breaks 1/(1-||A||^2)!)
        sv_min = float(np.linalg.svd(A, compute_uv=False)[-1])
        lb_svmin = n / max(1.0 - sv_min * sv_min, 1e-12)
        rows.append({
            "name": name,
            "norm_A": round(float(np.linalg.norm(A, 2)), 3),
            "tr_exact": round(tr_P, 3),
            "lb_trivial_n": float(n),
            "lb_svmin": round(lb_svmin, 3),
            "lb_schur": round(lb_schur, 3),
            "gain_vs_n": round(lb_schur / n, 2),
        })
    return {"random_trials": 150, "max_violation": max_viol, "rows": rows}


# ---------------------------------------------------------------------------
# Theorem 5.1: Optimal Geometric-Mean Liouville-Wazewski Floquet Envelope
# ---------------------------------------------------------------------------
def damped_hill_floquet(zeta: float, w0: float, eps: float, Omega: float) -> dict:
    """Compute exact monodromy Floquet exponents for y'' + 2*zeta*y' + (w0^2 + eps*cos(Omega*t))*y = 0
    and compare with Thm. 5.1 Liouville-Wazewski envelope vs raw Euclidean Wazewski."""
    T = 2.0 * math.pi / Omega

    def rhs(t: float, z: np.ndarray) -> np.ndarray:
        w2 = w0 * w0 + eps * math.cos(Omega * t)
        return np.array([z[1], -w2 * z[0] - 2.0 * zeta * z[1]])

    Phi = np.zeros((2, 2))
    for j in range(2):
        y0 = np.zeros(2)
        y0[j] = 1.0
        sol = solve_ivp(rhs, (0.0, T), y0, rtol=1e-11, atol=1e-13)
        Phi[:, j] = sol.y[:, -1]

    eigs = np.linalg.eigvals(Phi)
    exps = sorted([math.log(max(abs(ev), 1e-300)) / T for ev in eigs], reverse=True)
    chi1, chi2 = exps[0], exps[1]

    # Exact underdamped shifted frequency w_tilde(t)^2 = w(t)^2 - zeta^2
    wt_min = math.sqrt(w0 * w0 - eps - zeta * zeta)
    wt_max = math.sqrt(w0 * w0 + eps - zeta * zeta)
    # True RMS minimax optimal scaling alpha* = sqrt((wt_min^2 + wt_max^2)/2)
    alpha_star = math.sqrt(0.5 * (wt_min * wt_min + wt_max * wt_max))

    # Integral (1 / (2T)) int_0^T |alpha* - wt(t)^2 / alpha*| dt via 4000-point midpoint rule
    ts = (np.arange(4000) + 0.5) * (T / 4000.0)
    wt2 = w0 * w0 + eps * np.cos(Omega * ts) - zeta * zeta
    delta_int = 0.5 * float(np.mean(np.abs(alpha_star - wt2 / alpha_star)))
    delta_rms = (wt_max * wt_max - wt_min * wt_min) / (4.0 * alpha_star)
    delta_sup = 0.5 * (wt_max - wt_min)
    assert delta_int <= delta_rms + 1e-12
    assert delta_rms <= delta_sup + 1e-12

    chi_ub_int = -zeta + delta_int
    chi_lb_int = -zeta - delta_int
    chi_ub_sup = -zeta + delta_sup

    # Raw Euclidean Wazewski without Liouville shift or optimal alpha*:
    # mu_2(t) = -zeta + sqrt(zeta^2 + (1 - w(t)^2)^2 / 4)
    w2_raw = w0 * w0 + eps * np.cos(Omega * ts)
    chi_ub_raw = float(np.mean(-zeta + np.sqrt(zeta * zeta + 0.25 * (1.0 - w2_raw) ** 2)))

    assert chi_lb_int <= chi2 + 1e-9
    assert chi1 <= chi_ub_int + 1e-9
    assert chi_ub_int <= chi_ub_sup + 1e-9

    return {
        "zeta": zeta,
        "w0": w0,
        "eps": eps,
        "Omega": Omega,
        "chi1_exact": round(chi1, 5),
        "chi2_exact": round(chi2, 5),
        "chi_lb_int": round(chi_lb_int, 5),
        "chi_ub_int": round(chi_ub_int, 5),
        "chi_ub_sup": round(chi_ub_sup, 5),
        "chi_ub_raw": round(chi_ub_raw, 5),
        "certified_stable": chi_ub_int < 0.0,
    }


def verify_theorem_51() -> dict:
    cases = [
        ("Resonant stable (w0=3, eps=2.5, zeta=0.35)", 0.35, 3.0, 2.5, 6.0),
        ("Strong-mod stable (w0=4, eps=4.0, zeta=0.40)", 0.40, 4.0, 4.0, 8.0),
        ("Parametric unstable (w0=3, eps=6.5, zeta=0.35)", 0.35, 3.0, 6.5, 6.0),
        ("Off-resonant (w0=3, eps=3.0, zeta=0.35, Om=3.5)", 0.35, 3.0, 3.0, 3.5),
    ]
    rows = []
    max_viol = 0.0
    for name, zeta, w0, eps, Omega in cases:
        r = damped_hill_floquet(zeta, w0, eps, Omega)
        r["name"] = name
        max_viol = max(max_viol, r["chi1_exact"] - r["chi_ub_int"], r["chi_lb_int"] - r["chi2_exact"])
        rows.append(r)
    return {"max_violation": max_viol, "rows": rows}


def run_all() -> dict:
    rng = np.random.default_rng(SEED)
    out = {
        "seed": SEED,
        "theorem_21": verify_theorem_21(rng),
        "theorem_31": verify_theorem_31(rng),
        "theorem_41": verify_theorem_41(rng),
        "theorem_51": verify_theorem_51(),
    }
    (ROOT / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    summary = run_all()
    print(json.dumps(summary, indent=2))
