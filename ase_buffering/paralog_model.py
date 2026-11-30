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

Each pair is fitted twice, once with each gene as the response. For A -> B:
    theta of B's fit    effect of A's locus on B
    b of A's fit        beta_A, A's locus' effect on A itself (cis)
Both come from unique reads only: with all reads, A's counts would include reads shared
with B, so any effect of A's locus on B would also show in A's own effect, correlating
theta and beta_A by construction. b also absorbs differences between haplotypes in
how many unique reads they produce, which act like noise in beta_A.

For a homozygous mouse, log B changes by theta_h and log A by about b_h (of A's fit), so
theta = kappa * beta_A makes kappa the elasticity of B with respect to A (kappa < 0:
compensation).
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
        log_mu = (
            intercept
            + np.log(size_factor)
            + pt.logaddexp(beta_cis[hap_own1], beta_cis[hap_own2])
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
    """theta (other locus) and beta_cis (own locus) with their posterior covariances,
    the covariate terms, and QC."""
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
    return dict(
        theta=theta.mean(axis=1).tolist(),
        cov_theta=np.cov(theta).tolist(),
        beta_cis=beta_cis.mean(axis=1).tolist(),
        cov_beta_cis=np.cov(beta_cis).tolist(),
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
            log_disp=_convergence(post, "log_disp"),
        ),
    )
