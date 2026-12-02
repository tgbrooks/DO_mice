"""Tests of ase_buffering/deconvolution.py: recovery of a known slope distribution."""

import numpy as np

from ase_buffering.covariance_deming_regression import covariance_deming_regression
from ase_buffering import deconvolution as dc

C = np.eye(8) - 1 / 8


def test_grid_slopes():
    s = dc.grid_slopes()
    assert np.isinf(s[0]) and np.isclose(s[list(dc.PHI_GRID).index(45.0)], 1.0)
    assert dc.slope_mask(0.9, np.inf)[0]  # vertical counts as +infinity


def test_npmle_recovers_mixture():
    """70% of genes unbuffered (lambda = 1), 30% buffered (lambda ~ U(0, 0.5)), with
    gene-to-gene differences in how well lambda is measured."""
    rng = np.random.default_rng(0)
    Q, true = [], []
    for i in range(400):
        lam = 1.0 if i < 280 else rng.uniform(0, 0.5)
        A = rng.normal(size=(8, 8)) * 0.1
        V_x = C @ (A @ A.T + 0.01 * np.eye(8)) @ C
        V_y = 2 * V_x
        theta = C @ rng.normal(size=8) * rng.uniform(0.2, 1.0)
        x = theta + rng.multivariate_normal(np.zeros(8), V_x)
        y = lam * theta + rng.multivariate_normal(np.zeros(8), V_y)
        Q.append(covariance_deming_regression(x, y, V_x, V_y)["profile_Q"])
        true.append(lam)
    true = np.array(true)
    res = dc.fit(Q, {"buffered": (-np.inf, 0.9), "near_1": (0.9, 1.1)}, n_boot=30)
    assert abs(res["summary"]["buffered"]["estimate"] - np.mean(true < 0.9)) < 0.07
    assert abs(res["summary"]["near_1"]["estimate"] - np.mean(np.abs(true - 1) < 0.1)) < 0.1
    s = res["summary"]["buffered"]
    assert s["ci_lo"] <= s["estimate"] <= s["ci_hi"]
    # posterior probabilities separate the two groups
    pp = dc.posterior_prob(dc.likelihoods(Q), res["w"], -np.inf, 0.9)
    assert pp[true < 0.9].mean() > 0.6 and pp[true == 1].mean() < 0.2
