"""Tests of ase_buffering/paralog_model.py: the additive projection of the own-locus term."""

import numpy as np

from ase_buffering.paralog_model import additive_projection


def setup(seed=0, n=300):
    rng = np.random.default_rng(seed)
    own, other = rng.integers(0, 8, (n, 2)), rng.integers(0, 8, (n, 2))
    male, wave = rng.integers(0, 2, n), rng.integers(0, 3, n)
    M = additive_projection(own[:, 0], own[:, 1], other[:, 0], other[:, 1], male, wave, 8, 3)
    return rng, own, other, male, wave, M


def test_recovers_additive_effects():
    """An additive own-locus term plus covariates projects to its own (centred) effects."""
    rng, own, other, male, wave, M = setup()
    z, t = rng.normal(size=8), rng.normal(size=8)
    x = (
        1.3
        + (z[own[:, 0]] + z[own[:, 1]]) / 2
        + (t[other[:, 0]] + t[other[:, 1]]) / 2
        + 0.4 * male
        + np.array([0.0, 0.2, -0.1])[wave]
    )
    np.testing.assert_allclose(M @ x, z - z.mean(), atol=1e-10)
    np.testing.assert_allclose(M.sum(axis=0), 0, atol=1e-10)


def test_homozygotes_and_linearity():
    """For the allelic term log(e^b1 + e^b2) with small b, z ~ b; the map is linear,
    so scaling the term scales z (what makes theta = kappa * z exact)."""
    rng, own, *_, M = setup(1)
    b = rng.normal(0, 0.05, 8)
    x = np.logaddexp(b[own[:, 0]], b[own[:, 1]])
    np.testing.assert_allclose(M @ x, b - b.mean(), atol=2e-3)
    np.testing.assert_allclose(M @ (-0.5 * x), -0.5 * (M @ x))
