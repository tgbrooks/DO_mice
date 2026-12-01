"""
Paralog compensation model: does gene A's locus genotype affect its paralog B's
expression, in the opposite direction to its effect on A?

For a gene pair on different chromosomes, the unique read counts (reads compatible with
no other gene) of one gene of the pair (the response gene) are modelled by negative
binomial regression on its own locus and on the other gene's locus:

    y_j ~ NB(mu_j, dispersion)
    log mu_j = intercept + log(size factor_j) + sex + DO wave
               + log(exp(b_{h1}) + exp(b_{h2}))      own locus (h1, h2 = own diplotype)
               + (theta_{a1} + theta_{a2}) / 2       other gene's locus (a1, a2)

The own locus is allelic: the two alleles' transcripts add up. The other locus is a free
additive term on the log scale, so that it can show any shape of effect.

Each pair is fitted twice, once with each gene as the response, on the same mice. For
A -> B, theta of B's fit is the effect of A's locus on B. A's own effect comes from A's
fit: both from unique reads only, since with all reads, A's counts would include reads
shared with B, which would make A's own effect mirror its effect on B by construction.

Comparing like with like: if B responds to A's expression with elasticity kappa, the
term for A's locus in log B is kappa * log(exp(b_{a1}) + exp(b_{a2})) (b of A's fit),
which is not of theta's additive form. theta then estimates kappa times the additive
projection of A's own term, not kappa * b. So A's fit also reports z_cis: the additive
projection (least squares over the fit's mice, adjusting for the other covariates) of
its own term onto (z_{a1} + z_{a2}) / 2, which is on theta's scale. Projection is
linear, so under this hypothesis theta = kappa * z_A exactly, whatever the shape of A's
own effects (z ~ b for small effects; they differ when an allele's effect is large).
Then theta = kappa * z_A: kappa is the elasticity of B with respect to A (kappa < 0:
compensation), and the residual of that fit tests whether a single kappa explains theta.
"""

import numpy as np
import pymc as pm
import arviz as az
import pytensor.tensor as pt

DEFAULTS = dict(
    sigma_beta=2.0,  # own-locus (cis) haplotype effects
    sigma_theta=1.0,  # other-locus effects
    sigma_male=1.0,
    sigma_wave=0.5,
    target_accept=0.9,
)


def additive_projection(
    hap_own1: np.ndarray,
    hap_own2: np.ndarray,
    hap_other1: np.ndarray,
    hap_other2: np.ndarray,
    male: np.ndarray,
    wave: np.ndarray,
    n_haplotypes: int,
    n_waves: int,
) -> np.ndarray:
    """
    Matrix M (n_haplotypes x n_mice): M @ x is the own-locus additive effect z (sums to
    zero) in the least-squares fit of x ~ intercept + (z_{h1} + z_{h2}) / 2 + the other
    locus' additive effect + sex + wave over the mice, i.e. the model's design with theta.
    """
    n = len(hap_own1)
    rows = np.arange(n)

    def dosage(h1, h2):
        X = np.zeros((n, n_haplotypes))
        np.add.at(X, (rows, h1), 0.5)
        np.add.at(X, (rows, h2), 0.5)
        return X

    X = np.column_stack([
        np.ones(n),
        dosage(hap_own1, hap_own2),
        dosage(hap_other1, hap_other2),
        male,
        np.eye(n_waves)[wave],
    ])
    # Minimum-norm least squares; the own-locus coefficients are determined up to a
    # common shift (aliased with the intercept), removed by centring.
    M = np.linalg.pinv(X)[1 : 1 + n_haplotypes]
    return M - M.mean(axis=0, keepdims=True)


def make_paralog_model(
    y: np.ndarray,
    hap_own1: np.ndarray,
    hap_own2: np.ndarray,
    hap_other1: np.ndarray,
    hap_other2: np.ndarray,
    male: np.ndarray,
    wave: np.ndarray,
    size_factor: np.ndarray,
    haplotypes: list[str],
    waves: list[str],
    mouse_ids: list[str],
    config: dict | None = None,
) -> pm.Model:
    """
    y: the response gene's unique read counts per mouse. hap_own*, hap_other*: haplotype
    indices (into haplotypes) of the diplotypes at the response gene's own locus and at
    the other gene's locus. male: 0/1. wave: index into waves. size_factor: library size.
    """
    config = {**DEFAULTS, **(config or {})}
    coords = {"haplotypes": haplotypes, "waves": waves, "mice": mouse_ids}
    mean_expr = max(np.mean(y / size_factor), 1e-3) / 2
    with pm.Model(coords=coords) as model:
        intercept = pm.Normal("intercept", mu=np.log(mean_expr), sigma=2)
        beta_cis = pm.ZeroSumNormal("beta_cis", sigma=config["sigma_beta"], dims="haplotypes")
        theta = pm.ZeroSumNormal("theta", sigma=config["sigma_theta"], dims="haplotypes")
        beta_male = pm.Normal("beta_male", sigma=config["sigma_male"])
        beta_wave = pm.ZeroSumNormal("beta_wave", sigma=config["sigma_wave"], dims="waves")
        log_disp = pm.Normal("log_disp", mu=np.log(0.05), sigma=2)
        own_term = pt.logaddexp(beta_cis[hap_own1], beta_cis[hap_own2])
        # own effect on theta's (additive) scale; see the module docstring
        M = additive_projection(
            hap_own1, hap_own2, hap_other1, hap_other2, male, wave, len(haplotypes), len(waves)
        )
        pm.Deterministic("z_cis", pt.dot(M, own_term), dims="haplotypes")
        log_mu = (
            intercept
            + np.log(size_factor)
            + own_term
            + (theta[hap_other1] + theta[hap_other2]) / 2
            + beta_male * male
            + beta_wave[wave]
        )
        pm.NegativeBinomial(
            "y", mu=pt.exp(log_mu), alpha=pt.exp(-log_disp), observed=y, dims="mice"
        )
    return model


def _convergence(post, var):
    sub = post[[var]]  # arviz 1.3 fails to find scalar variables by var_names
    rhat = np.atleast_1d(az.rhat(sub)[var].values)
    ess_bulk = np.atleast_1d(az.ess(sub, method="bulk")[var].values)
    ess_tail = np.atleast_1d(az.ess(sub, method="tail")[var].values)
    return dict(
        max_rhat=float(rhat.max()),
        min_ess_bulk=float(ess_bulk.min()),
        min_ess_tail=float(ess_tail.min()),
    )


def summarize_paralog_model(idata) -> dict:
    """theta (other locus), beta_cis (own locus, allelic) and z_cis (own locus,
    additive projection) with their posterior covariances, the covariate terms, and QC."""
    post = idata.posterior
    post = post.to_dataset() if hasattr(post, "to_dataset") else post
    stats = idata.sample_stats
    stats = stats.to_dataset() if hasattr(stats, "to_dataset") else stats
    obs = idata.observed_data
    obs = obs.to_dataset() if hasattr(obs, "to_dataset") else obs

    def draws(var):
        return post[var].stack(s=("chain", "draw")).transpose(..., "s").values

    theta = draws("theta")
    beta_cis = draws("beta_cis")
    z_cis = draws("z_cis")
    return dict(
        theta=theta.mean(axis=1).tolist(),
        cov_theta=np.cov(theta).tolist(),
        beta_cis=beta_cis.mean(axis=1).tolist(),
        cov_beta_cis=np.cov(beta_cis).tolist(),
        z_cis=z_cis.mean(axis=1).tolist(),
        cov_z_cis=np.cov(z_cis).tolist(),
        intercept=float(post["intercept"].mean()),
        beta_male=float(post["beta_male"].mean()),
        beta_wave=post["beta_wave"].mean(("chain", "draw")).values.tolist(),
        waves=[str(w) for w in post["beta_wave"]["waves"].values],
        log_disp=float(post["log_disp"].mean()),
        diagnostics=dict(
            n_mice=int(obs["y"].size),
            n_chains=int(post.sizes["chain"]),
            n_draws=int(post.sizes["draw"]),
            n_divergences=int(stats["diverging"].sum()),
            theta=_convergence(post, "theta"),
            beta_cis=_convergence(post, "beta_cis"),
            z_cis=_convergence(post, "z_cis"),
            log_disp=_convergence(post, "log_disp"),
        ),
    )
