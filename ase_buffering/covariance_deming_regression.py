"""
Deming-type regression of one vector of effects on another, both measured with error
of known covariance:

    x = theta + e_x,           e_x ~ N(0, V_x)
    y = lambda * theta + e_y,  e_y ~ N(0, V_y)       (e_x, e_y independent)

theta (the true effects) is profiled out. For buffering, x = beta_ASE and
y = beta_total (lambda = 1: unbuffered, 0: fully buffered); for paralog compensation,
x = beta_A and y = theta (kappa = 0: no effect of A's locus on B).

The slope is parameterized by the angle phi of the line y = lambda x, lambda = tan(phi),
phi in [-90, 90) degrees: the set of all lines through the origin, including vertical
ones (phi = -90: lambda = +-infinity, y varies with no x). The profile deviance is

    Q(phi) = d' S^+ d,   d = cos(phi) y - sin(phi) x,   S = cos^2(phi) V_y + sin^2(phi) V_x

(equal to the deviance in lambda, with d = y - lambda x and S = V_y + lambda^2 V_x, for
every finite lambda: both d and S are scaled by cos(phi)). exp(-Q / 2) is the profile
likelihood of phi (no log-determinant term: lambda enters the mean only), which is
also what ase_buffering/deconvolution.py uses, from Q on the common grid PHI_GRID.

Tests of a null slope lambda0 (1 for buffering, 0 for paralogs):
    chi2, chi2_p    Q(lambda0) on rank(V) df: y = lambda0 x in full (the slope and
                    proportionality together)
    lr, lr_p        Q(lambda0) - min Q on 1 df: likelihood-ratio test of the slope
                    alone (anticonservative when theta is weak)
    z, z_p          score statistic, exactly N(0, 1) under lambda = lambda0 for Gaussian
                    errors with the given covariances, whatever theta: with d0 = y -
                    lambda0 x and theta_hat the GLS estimate of theta under the null,
                    d0 and theta_hat are independent, and
                        z = theta_hat' W d0 / sqrt(theta_hat' W theta_hat),
                        W = (V_y + lambda0^2 V_x)^+
                    z < 0 when lambda < lambda0 (buffering, or compensation). Effects in
                    y that are not proportional to x move z in either direction alike,
                    so the z distribution of the genes with z > 0 can serve as an
                    empirical null for those with z < 0.
    p_gof, df_gof   min Q on rank(V) - 1 df: does one slope fit?
"""

import numpy as np
import scipy.optimize
import scipy.stats

# Common grid of phi (degrees) on which the profile deviance is stored, for pooling
# genes (deconvolution); integer degrees, so it holds 0 (lambda = 0) and 45 (lambda = 1)
PHI_GRID = np.arange(-90.0, 90.0, 1.0)
# Finer grid for the fit and the interval
_FINE = np.arange(-90.0, 90.0, 0.1)
_CHI2_1_95 = scipy.stats.chi2.ppf(0.95, df=1)


def _eig_pinv(S):
    """Pseudo-inverse of a symmetric PSD matrix (directions with tiny eigenvalues are
    dropped, e.g. the sum-to-zero direction of haplotype effects)."""
    w, U = np.linalg.eigh(S)
    k = w > w.max() * 1e-8
    return (U[:, k] / w[k]) @ U[:, k].T


def profile_deviance(x, y, V_x, V_y, phi_deg):
    """Q(phi) for an array of angles (degrees)."""
    ph = np.deg2rad(np.atleast_1d(np.asarray(phi_deg, float)))
    c, s = np.cos(ph)[:, None], np.sin(ph)[:, None]
    d = c * y[None, :] - s * x[None, :]  # angles x k
    S = c[:, :, None] ** 2 * V_y[None] + s[:, :, None] ** 2 * V_x[None]  # angles x k x k
    w, U = np.linalg.eigh(S)
    keep = w > w.max(axis=1, keepdims=True) * 1e-8
    z = np.einsum("aki,ak->ai", U, d)
    return np.sum(np.where(keep, z**2 / np.where(keep, w, 1.0), 0.0), axis=1)


def effects_test(b, V) -> dict:
    """chi2 test of b = 0: b' V^+ b on rank(V) df (sum-to-zero effects: rank n - 1)."""
    b, V = np.asarray(b, float), np.asarray(V, float)
    w, U = np.linalg.eigh(V)
    k = w > w.max() * 1e-8
    stat = float(np.sum((U[:, k].T @ b) ** 2 / w[k]))
    df = int(k.sum())
    return dict(chi2=stat, df=df, p=float(scipy.stats.chi2.sf(stat, df)))


def _wrap(phi):
    """To [-90, 90)."""
    return (phi + 90.0) % 180.0 - 90.0


def score_test(x, y, V_x, V_y, slope0):
    """z (and theta_hat) of the score test of lambda = slope0; see the module doc."""
    P_x, P_y = _eig_pinv(V_x), _eig_pinv(V_y)
    # GLS estimate of theta under the null (x = theta + e_x, y = slope0 * theta + e_y)
    theta_hat = _eig_pinv(P_x + slope0**2 * P_y) @ (P_x @ x + slope0 * P_y @ y)
    W = _eig_pinv(V_y + slope0**2 * V_x)
    d0 = y - slope0 * x
    denom = float(theta_hat @ W @ theta_hat)
    if denom <= 0:
        return np.nan, theta_hat
    return float(theta_hat @ W @ d0) / np.sqrt(denom), theta_hat


def covariance_deming_regression(b1, b2, V1, V2, null_slope=1.0):
    """
    Fit b2 = lambda * b1 (b1 = x, b2 = y in the module doc) and test lambda = null_slope.

    Returns a dict:
        lambda, phi             estimate (phi in degrees, lambda = tan(phi))
        lo, hi                  95% profile interval of lambda. When `bounded`, the
                                interval is [lo, hi]; when the interval in phi passes
                                through vertical (lambda = +-infinity), lo > hi and the
                                interval is (-inf, hi] U [lo, inf); when `ci_whole`, it
                                is every slope (lo = -inf, hi = inf)
        phi_lo, phi_hi          the interval in phi: the arc from phi_lo to phi_hi,
                                counterclockwise (phi_hi < phi_lo when it wraps)
        bounded, ci_whole       see lo, hi
        ci_disjoint             other slopes, apart from that interval, also have Q
                                below the cutoff
        Q, df_gof, p_gof        min Q and the goodness of fit of one slope
        chi2, chi2_p            joint test of b2 = null_slope * b1
        lr, lr_p                likelihood-ratio test of lambda = null_slope (1 df)
        z, z_p                  score test of lambda = null_slope (two-sided p)
        null_slope
        profile_Q               Q on PHI_GRID (for deconvolution)
    """
    x, y = np.asarray(b1, float), np.asarray(b2, float)
    V_x, V_y = np.asarray(V1, float), np.asarray(V2, float)
    assert x.shape == y.shape

    # Fit: fine grid, then a bounded search around the best point
    q = profile_deviance(x, y, V_x, V_y, _FINE)
    i = int(np.argmin(q))
    step = _FINE[1] - _FINE[0]
    opt = scipy.optimize.minimize_scalar(
        lambda ph: profile_deviance(x, y, V_x, V_y, [_wrap(ph)])[0],
        bounds=(_FINE[i] - step, _FINE[i] + step),
        method="bounded",
    )
    if float(opt.fun) <= float(q[i]):
        phi_hat, q_min = _wrap(float(opt.x)), float(opt.fun)
    else:
        phi_hat, q_min = float(_FINE[i]), float(q[i])

    # 95% profile interval: the arc of the circle of slopes around phi_hat with
    # Q <= q_min + chi2_1(0.95)
    cutoff = q_min + _CHI2_1_95
    keep = q <= cutoff
    n = len(_FINE)
    if keep.all():
        ci_whole, ci_disjoint = True, False
        phi_lo, phi_hi = -90.0, 90.0
    else:
        ci_whole = False
        left = i
        while keep[(left - 1) % n]:
            left -= 1
        right = i
        while keep[(right + 1) % n]:
            right += 1
        arc = np.zeros(n, bool)
        arc[np.arange(left, right + 1) % n] = True
        ci_disjoint = bool((keep & ~arc).any())

        def edge(inside, outside):
            """Where Q crosses the cutoff between two neighbouring grid points."""
            a, b = _FINE[inside % n], _FINE[inside % n] + step * np.sign(outside - inside)
            f = lambda ph: profile_deviance(x, y, V_x, V_y, [_wrap(ph)])[0] - cutoff  # noqa: E731
            try:
                return _wrap(scipy.optimize.brentq(f, min(a, b), max(a, b)))
            except ValueError:
                return _wrap(a)

        phi_lo, phi_hi = edge(left, left - 1), edge(right, right + 1)
    # The interval contains vertical (lambda = +-infinity) if the arc wraps past +-90,
    # or starts right at -90
    wraps = (not ci_whole) and (phi_hi < phi_lo or phi_lo <= -90.0 + 1e-6)
    bounded = not ci_whole and not wraps
    if ci_whole:
        lo, hi = -np.inf, np.inf
    else:
        lo, hi = float(np.tan(np.deg2rad(phi_lo))), float(np.tan(np.deg2rad(phi_hi)))

    # Tests of the null slope
    r = int(np.linalg.matrix_rank(V_x + V_y))
    phi0 = float(np.rad2deg(np.arctan(null_slope)))
    q0 = float(profile_deviance(x, y, V_x, V_y, [phi0])[0])
    lr = max(q0 - q_min, 0.0)
    z, _ = score_test(x, y, V_x, V_y, null_slope)
    return {
        "lambda": float(np.tan(np.deg2rad(phi_hat))),
        "phi": phi_hat,
        "lo": lo,
        "hi": hi,
        "phi_lo": float(phi_lo),
        "phi_hi": float(phi_hi),
        "bounded": bool(bounded),
        "ci_whole": bool(ci_whole),
        "ci_disjoint": bool(ci_disjoint),
        "Q": q_min,
        "df_gof": r - 1,
        "p_gof": float(scipy.stats.chi2.sf(q_min, df=r - 1)),
        "chi2": q0,
        "chi2_p": float(scipy.stats.chi2.sf(q0, df=r)),
        "lr": lr,
        "lr_p": float(scipy.stats.chi2.sf(lr, df=1)),
        "z": z,
        "z_p": float(2 * scipy.stats.norm.sf(abs(z))) if np.isfinite(z) else np.nan,
        "null_slope": float(null_slope),
        "profile_Q": profile_deviance(x, y, V_x, V_y, PHI_GRID).tolist(),
    }
