# Dynamical Systems, Continuous/Discrete Lyapunov, CARE Trace Enclosures, and Floquet Stability (`ARR-2026-6CSC54CQEH93GBK2`)

**Author:** Lluis Eriksson (Independent Researcher, Östersund, Sweden)  
**AIRR Record:** https://airr.science/papers/ARR-2026-6CSC54CQEH93GBK2/  
**License:** MIT (code) / CC-BY-4.0 (manuscript)

Deterministic verification suite (`SEED = 20262400`) for all four theorems in `paper.pdf`:
1. **Theorem 2.1:** Exact trace-inverse invariant $\mathrm{Tr}(P^{-1}Q) = -2\mathrm{Tr}(A)$ and chord-Jensen continuous Lyapunov sandwich (`10.11x` narrower width, `9.17x` tighter upper bound on 1-slow + 9-fast non-normal systems).
2. **Theorem 3.1:** Two-sided CARE eigenvalue and coupled trace-inverse sandwich (`9.05x` narrower width on anisotropic unstable systems).
3. **Theorem 4.1:** Exact Schur-spectral discrete Stein-Lyapunov trace floor $\mathrm{Tr}(P) \ge (\mathrm{Tr}\,Q^{1/2})^2 / (n - \sum |\lambda_i(A)|^2)$ valid even when $\|A\|_2 > 1$ (`5.26x-6.51x` tighter than trivial floor $n$).
4. **Theorem 5.1:** Optimal geometric-mean Liouville-Wazewski Floquet exponent envelope certifying global exponential stability of damped Hill/Mathieu oscillators at exact parametric resonance (`chi_ub = -0.0745 < 0` vs raw Euclidean Wazewski `+3.666`).

## Quick Reproduction
```bash
python dynamical_systems_suite.py
pytest -v
python generate_figures.py
```
