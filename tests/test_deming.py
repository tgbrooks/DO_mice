"""Tests of ase_buffering/covariance_deming_regression.py."""

import numpy as np
import scipy.stats

from ase_buffering.covariance_deming_regression import (
    PHI_GRID,
    covariance_deming_regression,
    profile_deviance,
    score_test,
)


def zero_sum_cov(rng, scale):
    """A random rank-7 covariance on sum-to-zero 8-vectors, like haplotype effects."""
    A = rng.normal(size=(8, 8)) * scale
    C = np.eye(8) - 1 / 8
    return C @ (A @ A.T + np.eye(8) * scale**2) @ C


def draw(rng, theta, lam, V_x, V_y):
    x = theta + rng.multivariate_normal(np.zeros(8), V_x)
    y = lam * theta + rng.multivariate_normal(np.zeros(8), V_y)
    return x, y


def test_angle_deviance_equals_slope_deviance():
    rng = np.random.default_rng(0)
    V_x, V_y = zero_sum_cov(rng, 0.1), zero_sum_cov(rng, 0.3)
    x, y = draw(rng, rng.normal(size=8) - 0, 0.6, V_x, V_y)
    for lam in [-2.0, 0.0, 0.3, 1.0, 5.0]:
        d = y - lam * x
        S = V_y + lam**2 * V_x
        expected = float(d @ np.linalg.pinv(S, rcond=1e-8, hermitian=True) @ d)
        got = profile_deviance(x, y, V_x, V_y, [np.rad2deg(np.arctan(lam))])[0]
        assert np.isclose(got, expected, rtol=1e-6)


def test_recovers_slope_and_interval():
    rng = np.random.default_rng(1)
    V_x, V_y = zero_sum_cov(rng, 0.02), zero_sum_cov(rng, 0.03)
    theta = rng.normal(size=8)
    theta -= theta.mean()
    x, y = draw(rng, theta, 0.4, V_x, V_y)
    r = covariance_deming_regression(x, y, V_x, V_y, null_slope=1.0)
    assert abs(r["lambda"] - 0.4) < 0.1
    assert r["bounded"] and r["lo"] < r["lambda"] < r["hi"]
    assert np.isclose(np.tan(np.deg2rad(r["phi"])), r["lambda"])
    assert r["lr_p"] < 1e-6 and r["z"] < -5  # lambda < 1: negative z
    assert len(r["profile_Q"]) == len(PHI_GRID)
    assert np.isclose(min(r["profile_Q"]), r["Q"], atol=1.0)


def test_no_signal_in_x_gives_unbounded_interval():
    """theta = 0: no information on the slope; y with signal: near-vertical line."""
    rng = np.random.default_rng(2)
    V_x, V_y = zero_sum_cov(rng, 0.1), zero_sum_cov(rng, 0.01)
    x = rng.multivariate_normal(np.zeros(8), V_x)
    y = rng.normal(size=8)
    y -= y.mean()
    r = covariance_deming_regression(x, y, V_x, V_y)
    assert not r["bounded"]
    # all zero: every slope fits equally
    r0 = covariance_deming_regression(np.zeros(8), np.zeros(8), V_x, V_y)
    assert r0["ci_whole"] and not r0["bounded"]


def test_score_z_is_standard_normal_under_null():
    """Exactly N(0, 1) under lambda = null slope, also for weak theta and unequal V."""
    rng = np.random.default_rng(3)
    V_x, V_y = zero_sum_cov(rng, 0.15), zero_sum_cov(rng, 0.4)
    for slope0 in [1.0, 0.0]:
        zs = []
        for _ in range(3000):
            theta = rng.normal(size=8) * 0.1  # weak: comparable to the noise
            theta -= theta.mean()
            x, y = draw(rng, theta, slope0, V_x, V_y)
            zs.append(score_test(x, y, V_x, V_y, slope0)[0])
        zs = np.array(zs)
        assert scipy.stats.kstest(zs, "norm").pvalue > 1e-3
        # symmetric tails
        assert abs((zs < -1.96).mean() - (zs > 1.96).mean()) < 0.015
