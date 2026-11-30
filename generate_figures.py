"""Generate publication-quality vector figures for Track BL (ARR-2026-6CSC54CQEH93GBK2)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)


def make_figures() -> None:
    res = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "font.size": 9.5,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.5,
        "legend.fontsize": 7.3,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    # ------------------------------------------------------------------
    # Figure 1: (a) Thm 2.1 Continuous Lyapunov chord-Jensen vs classical width
    #           (b) Thm 3.1 CARE coupled trace-inverse sandwich vs classical n*[p_min, p_max]
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.85), dpi=300)

    r21 = res["theorem_21"]["rows"]
    cats21 = ["1 slow+9 fast\n(skew=2.0)", "1 slow+9 fast\n(normal)", "Geometric\n(skew=1.5)"]
    y = np.arange(3)
    for i, r in enumerate(r21):
        ax1.plot([r["lb_cl"], r["ub_cl"]], [i + 0.14, i + 0.14], color="#B45309", lw=3.0, alpha=0.7,
                 label=r"Classical $[n/(-2\mu_{\min}),\, n/(-2\mu_{\max})]$" if i == 0 else None)
        ax1.plot([r["lb_ours"], r["ub_ours"]], [i - 0.14, i - 0.14], color="#0B5394", lw=3.5,
                 label=r"Thm. 2.1 chord–Jensen ($10.1\times$)" if i == 0 else None)
        ax1.plot(r["tr_exact"], i, "ko", ms=5.5, zorder=5, label=r"Exact $\mathrm{Tr}(P)$" if i == 0 else None)
    ax1.set_yticks(y)
    ax1.set_yticklabels(cats21)
    ax1.set_xlabel(r"Lyapunov solution trace $\mathrm{Tr}(P)$ ($n=10, Q=I$)")
    ax1.set_title("(a) Continuous Lyapunov trace enclosures")
    ax1.set_ylim(-0.55, 3.25)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95)
    ax1.grid(True, axis="x", alpha=0.22)

    r31 = res["theorem_31"]["rows"]
    cats31 = ["1 unst. (+4)\n+7 damp. (-2)", "2 unst. (+3)\n+6 damp. (-4)", "Graded\n[-5..+3]"]
    for i, r in enumerate(r31):
        ax2.plot([r["cl_lb"], r["cl_ub"]], [i + 0.14, i + 0.14], color="#B45309", lw=3.0, alpha=0.7,
                 label=r"Classical $n[p_{\mathrm{lb}}, p_{\mathrm{ub}}]$" if i == 0 else None)
        ax2.plot([r["tr_lb"], r["tr_ub"]], [i - 0.14, i - 0.14], color="#0B5394", lw=3.5,
                 label=r"Thm. 3.1 coupled trace ($9.05\times$)" if i == 0 else None)
        ax2.plot(r["tr_exact"], i, "ko", ms=5.5, zorder=5, label=r"Exact $\mathrm{Tr}(P)$" if i == 0 else None)
    ax2.set_yticks(y)
    ax2.set_yticklabels(cats31)
    ax2.set_xlabel(r"CARE trace $\mathrm{Tr}(P)$ ($n=8, S=I, Q=I$)")
    ax2.set_title("(b) Continuous Riccati trace enclosures")
    ax2.set_ylim(-0.55, 3.25)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95)
    ax2.grid(True, axis="x", alpha=0.22)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig1_lyapunov_and_care.pdf", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: (a) Thm 4.1 Discrete Stein-Lyapunov Schur-spectral floor
    #           (b) Thm 5.1 Floquet exponent envelope across Mathieu amplitude eps
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.85), dpi=300)

    r41 = res["theorem_41"]["rows"]
    cats41 = ["Normal\n($\\rho=0.92$)", "Jordan-pert.\n($\\|A\\|_2=1.24$)", "Mixed modes\n($\\|A\\|_2=1.10$)"]
    x41 = np.arange(3)
    w = 0.25
    ax1.bar(x41 - w, [r["lb_trivial_n"] for r in r41], width=w, color="#B91C1C", label=r"Trivial floor $\mathrm{Tr}(Q) = n$")
    ax1.bar(x41,     [r["lb_svmin"] for r in r41], width=w, color="#D97706", label=r"$\sigma_{\min}$ floor $n/(1-\sigma_{\min}^2)$")
    ax1.bar(x41 + w, [r["lb_schur"] for r in r41], width=w, color="#0B5394", label=r"Thm. 4.1 Schur floor ($5.3$–$6.5\times$)")
    ax1.set_xticks(x41)
    ax1.set_xticklabels(cats41)
    ax1.set_ylabel(r"Lower bound on $\mathrm{Tr}(P)$ ($n=10, Q=I$)")
    ax1.set_title("(a) Discrete Stein–Lyapunov trace lower bounds")
    ax1.set_ylim(0, 78.0)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax1.grid(True, axis="y", alpha=0.22)

    # Panel (b): Damped Mathieu oscillator w0=3, zeta=0.35, Omega=6 vs modulation amplitude eps in [0, 7]
    from dynamical_systems_suite import damped_hill_floquet
    eps_vals = np.linspace(0.0, 6.8, 25)
    c1_ex, c2_ex, c_ub_int, c_lb_int, c_ub_sup = [], [], [], [], []
    for ev in eps_vals:
        rr = damped_hill_floquet(0.35, 3.0, float(ev), 6.0)
        c1_ex.append(rr["chi1_exact"])
        c2_ex.append(rr["chi2_exact"])
        c_ub_int.append(rr["chi_ub_int"])
        c_lb_int.append(rr["chi_lb_int"])
        c_ub_sup.append(rr["chi_ub_sup"])

    ax2.plot(eps_vals, c_ub_sup, "--", color="#D97706", lw=1.6, label=r"Thm. 5.1 sup-bound $-\zeta + (\tilde{\omega}_{\max}-\tilde{\omega}_{\min})/2$")
    ax2.plot(eps_vals, c_ub_int, "-", color="#0B5394", lw=2.2, label="Thm. 5.1 RMS integral upper bound")
    ax2.plot(eps_vals, c1_ex, "ko-", ms=3.2, lw=1.4, label=r"Exact Floquet $\chi_1$ ($\Omega=2\omega_0$)")
    ax2.plot(eps_vals, c2_ex, "k:", lw=1.3, label=r"Exact Floquet $\chi_2$")
    ax2.plot(eps_vals, c_lb_int, "-.", color="#0F766E", lw=1.6, label="Thm. 5.1 RMS integral lower bound")
    ax2.axhline(0.0, color="#B91C1C", lw=1.2, ls="--")
    ax2.fill_between(eps_vals, c_lb_int, c_ub_int, color="#0B5394", alpha=0.10)
    ax2.set_xlabel(r"Parametric modulation amplitude $\varepsilon$ ($\omega_0=3, \zeta=0.35$)")
    ax2.set_ylabel(r"Floquet Lyapunov exponents $\chi_1, \chi_2$")
    ax2.set_title("(b) Damped Mathieu Floquet envelope (raw Wazewski $= +3.67$)")
    ax2.set_ylim(-1.35, 0.95)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=6.9, labelspacing=0.4)
    ax2.grid(True, alpha=0.22)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig2_stein_and_floquet.pdf", bbox_inches="tight")
    plt.close(fig)
    print("GENERATED BOTH VECTOR PDF FIGURES FOR TRACK BL!")


if __name__ == "__main__":
    make_figures()
