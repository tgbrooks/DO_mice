"""
The distribution of a slope (buffering lambda, paralog kappa) across genes, from each
gene's profile likelihood of the slope.

Each gene's slope is estimated with error, often large, so the spread of the point
estimates (or the fraction of per-gene intervals above a value) overstates how much
the true slopes vary. Instead, the distribution g of the true slope is estimated by
nonparametric maximum likelihood (NPMLE, Kiefer-Wolfowitz) on a grid of the angle phi,
lambda = tan(phi):

    L_ig = exp(-Q_i(phi_g) / 2)        gene i's profile likelihood at grid point g
    max over w:  sum_i log sum_g L_ig w_g,   w >= 0, sum w = 1

(EM). Q_i is `profile_Q` of ase_buffering/covariance_deming_regression.py, on its
common grid PHI_GRID. The angle covers every slope, -infinity to infinity, so g needs
no range cut-off; the grid point phi = -90 stands for lambda = +-infinity and is counted
as lambda = +infinity below.

Summaries: the mass of g in a range of slopes (e.g. the fraction of genes with
lambda > 0.9), with bootstrap intervals over genes; and, per gene, the posterior
probability that its slope is in a range (e.g. a local false discovery rate for
"buffered").

Notes:
  * Use the genes the statement is about: e.g. genes with clear ASE. Genes with no
    ASE have flat likelihoods (their slope is undefined); they do not bias g much but
    the population then includes them.
  * Treats exp(-Q/2), the profile likelihood with each gene's effects profiled out, as
    the gene's likelihood of the slope. Check it on simulated data
    (scripts/summarize_buffering_sim.py) before trusting a headline number.
  * The NPMLE is spiky (it puts mass on a few grid points); summaries of mass over
    ranges are stable, the shape of g on a fine scale is not.
"""

import numpy as np

from ase_buffering.covariance_deming_regression import PHI_GRID


def grid_slopes(phi_grid=PHI_GRID) -> np.ndarray:
    """lambda = tan(phi) at each grid point; phi = -90 counted as +infinity."""
    slopes = np.tan(np.deg2rad(phi_grid))
    slopes[np.isclose(phi_grid, -90.0)] = np.inf
    return slopes


def likelihoods(profile_Q) -> np.ndarray:
    """genes x grid profile likelihoods, each gene scaled to max 1."""
    Q = np.asarray(profile_Q, float)
    return np.exp(-(Q - Q.min(axis=1, keepdims=True)) / 2)


def npmle(L: np.ndarray, w0=None, max_iter: int = 20000, tol: float = 1e-8):
    """Weights on the grid maximizing sum_i log(L_i . w), by EM, until the
    log-likelihood gains less than tol per gene per iteration. EM converges slowly near
    the optimum, but the mass over ranges of slopes settles long before the weights of
    single grid points do. Returns (w, loglik)."""
    n, G = L.shape
    w = np.full(G, 1 / G) if w0 is None else np.asarray(w0, float).copy()
    ll_old = -np.inf
    for _ in range(max_iter):
        f = L @ w
        ll = float(np.sum(np.log(f)))
        if ll - ll_old < tol * n:
            break
        ll_old = ll
        w = w * (L.T @ (1 / f)) / n
    return w / w.sum(), ll


def slope_mask(lo=-np.inf, hi=np.inf, phi_grid=PHI_GRID) -> np.ndarray:
    """Grid points with lo < slope <= hi."""
    s = grid_slopes(phi_grid)
    return (s > lo) & (s <= hi)


def mass(w, lo=-np.inf, hi=np.inf, phi_grid=PHI_GRID) -> float:
    """Fraction of genes with lo < slope <= hi under g."""
    return float(np.sum(np.asarray(w)[slope_mask(lo, hi, phi_grid)]))


def posterior(L: np.ndarray, w) -> np.ndarray:
    """genes x grid posterior of each gene's slope, given g."""
    p = L * np.asarray(w)[None, :]
    return p / p.sum(axis=1, keepdims=True)


def posterior_prob(L, w, lo=-np.inf, hi=np.inf, phi_grid=PHI_GRID) -> np.ndarray:
    """Per gene, the posterior probability that lo < slope <= hi."""
    return posterior(L, w)[:, slope_mask(lo, hi, phi_grid)].sum(axis=1)


def fit(
    profile_Q,
    ranges: dict[str, tuple[float, float]],
    n_boot: int = 200,
    seed: int = 0,
    phi_grid=PHI_GRID,
    boot_tol: float = 1e-7,
) -> dict:
    """
    NPMLE of g, and the mass of g in each named slope range (lo, hi], with bootstrap
    over genes. Returns
        w                       weights on phi_grid
        loglik
        summary                 {name: dict(estimate, ci_lo, ci_hi, upper_95)}:
                                estimate and 95% percentile interval, and the
                                one-sided 95% upper bound
        boot                    n_boot x grid bootstrap weights
    """
    L = likelihoods(profile_Q)
    w, ll = npmle(L)
    rng = np.random.default_rng(seed)
    boot = np.empty((n_boot, L.shape[1]))
    for b in range(n_boot):
        idx = rng.integers(0, L.shape[0], L.shape[0])
        boot[b] = npmle(L[idx], w0=w, tol=boot_tol)[0]
    summary = {}
    for name, (lo, hi) in ranges.items():
        m = slope_mask(lo, hi, phi_grid)
        bm = boot[:, m].sum(axis=1)
        summary[name] = dict(
            estimate=float(w[m].sum()),
            ci_lo=float(np.quantile(bm, 0.025)),
            ci_hi=float(np.quantile(bm, 0.975)),
            upper_95=float(np.quantile(bm, 0.95)),
        )
    return dict(w=w, loglik=ll, summary=summary, boot=boot)
