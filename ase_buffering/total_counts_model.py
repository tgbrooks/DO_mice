import polars as pl
import numpy as np
import pymc as pm
import arviz as az
import scipy.linalg


from util.compat_classes import CompatClassesDf, get_gene_totals

SEX_TO_NUM = {"F": 0, "M": 1}

DEFAULTS = dict(
    sigma_intercept=2.0,  # prior sd of the intercept, around log(mean expression / 2)
    sigma_beta=2.0,  # haplotype effects
    sigma_male=2.0,
    sigma_wave=0.5,  # DO-wave effects
    sigma_nu=0.1,  # non-additive diplotype effects (fixed scale: expected small)
    disp_prior_median=0.01,  # NB dispersion: log_disp ~ N(log(this), sigma_log_disp)
    sigma_log_disp=2.0,
)


def make_total_model(
    gene_id: str,
    gene_class_counts: CompatClassesDf,
    diplotypes: pl.DataFrame,
    sample_info: pl.DataFrame,
    gene_effective_lengths: pl.DataFrame,
    min_genotype_confidence: float,
    config: dict | None = None,
) -> pm.Model:
    """Create a model of the total counts

    diplotypes should have columns mouse_id and diplotype (eg: "AB" or "EE")
    sample_info should have columns mouse_id (str), sex (M/F), DO_wave (1,2,...),
        and size_factor (float, tximport+DESeq2-style library size factors).
    gene_effective_lengths should have mouse_id and effective_length (Salmon-style)
        and haplotype columns. Only haplotypes in each mouse's diplotype are needed.
    min_genotype_confidence: mice whose call for this gene has genotype_confidence at
        or below this are dropped (if the column is present). Keep this the same as
        prepare_gene_data's threshold so both models use the same genotypes.
    config: overrides of DEFAULTS (the priors)
    """
    config = {**DEFAULTS, **(config or {})}

    diplotypes = diplotypes.filter(gene_id=gene_id)
    if "genotype_confidence" in diplotypes.columns:
        diplotypes = diplotypes.filter(
            pl.col("genotype_confidence") > min_genotype_confidence
        )
    genotyped = set(diplotypes["mouse_id"])
    gene_class_counts = gene_class_counts.subset_samples(
        [m for m in gene_class_counts.ids if m in genotyped]
    )

    gene_totals = get_gene_totals(gene_id, gene_class_counts, diplotypes)

    sample_info = (
        sample_info.join(
            diplotypes.filter(gene_id=gene_id),
            "mouse_id",
        )
        .with_columns(
            hap1=pl.col("diplotype").str.slice(0, 1),
            hap2=pl.col("diplotype").str.slice(1, 1),
        )
        .join(
            gene_effective_lengths.select(
                "mouse_id", "haplotype", eff_len1="effective_length"
            ),
            left_on=["mouse_id", "hap1"],
            right_on=["mouse_id", "haplotype"],
        )
        .join(
            gene_effective_lengths.select(
                "mouse_id", "haplotype", eff_len2="effective_length"
            ),
            left_on=["mouse_id", "hap2"],
            right_on=["mouse_id", "haplotype"],
        )
        .join(
            gene_totals.select("mouse_id"),
            "mouse_id",
            maintain_order="right",
        )
    )
    HAP_TO_HAPNUM = {hap: i for i, hap in enumerate(gene_class_counts.haplotypes)}

    total_model = pm.Model(
        coords={
            "haplotypes": gene_class_counts.haplotypes,
            "samples": gene_totals["mouse_id"].to_list(),
            "DO_waves": sorted(sample_info["DOwave"].unique()),
        }
    )
    # Codings
    hap1 = gene_totals.select(
        pl.col("diplotype").str.slice(0, 1).replace_strict(HAP_TO_HAPNUM)
    )["diplotype"].to_numpy()
    hap2 = gene_totals.select(
        pl.col("diplotype").str.slice(1, 1).replace_strict(HAP_TO_HAPNUM)
    )["diplotype"].to_numpy()
    my_sample_info = gene_totals.select("mouse_id").join(
        sample_info, "mouse_id", how="left", maintain_order="left"
    )
    sex = my_sample_info["sex"].replace_strict(SEX_TO_NUM).to_numpy()
    DO_wave = my_sample_info["DOwave"].cast(str).cast(int).to_numpy() - 1
    sf = my_sample_info["size_factor"].to_numpy()
    # haplotype-specific effective lengths
    eff_len1 = my_sample_info["eff_len1"].to_numpy()
    eff_len2 = my_sample_info["eff_len2"].to_numpy()
    mean_expr = (
        gene_totals["total_reads"] / my_sample_info["size_factor"]
    ).to_numpy().mean() / 2

    n_h = len(gene_class_counts.haplotypes)
    dip_pairs = [
        (a, b) for a in range(n_h) for b in range(a, n_h)
    ]  # 36 incl. homozygotes
    dip_index = {pr: k for k, pr in enumerate(dip_pairs)}
    # Additive matrix of beta effects:
    A = np.zeros((len(dip_pairs), n_h))
    for k, (a, b) in enumerate(dip_pairs):
        A[k, a] += 1
        A[k, b] += 1
    # 36 x 28; orthogonal to additive effects and intercept:
    Ng = scipy.linalg.null_space(A.T)
    dip_idx = np.array([dip_index[(min(a, b), max(a, b))] for a, b in zip(hap1, hap2)])

    with total_model:
        _hap1 = pm.Data("hap1", hap1, dims="samples")
        _hap2 = pm.Data("hap2", hap2, dims="samples")
        _sf = pm.Data("size_factor", sf, dims="samples")
        _eff_len1 = pm.Data("eff_len1", eff_len1)
        _eff_len2 = pm.Data("eff_len2", eff_len2)
        _totals = pm.Data(
            "totals", gene_totals["total_reads"].to_numpy(), dims="samples"
        )
        _mean_expr = pm.Data("mean_expr", mean_expr)

        intercept = pm.Normal(
            "intercept", mu=np.log(_mean_expr), sigma=config["sigma_intercept"]
        )
        beta = pm.ZeroSumNormal("beta", sigma=config["sigma_beta"], dims="haplotypes")
        beta_male = pm.Normal("beta_male", sigma=config["sigma_male"])
        beta_DO_wave = pm.ZeroSumNormal(
            "beta_DO_wave", sigma=config["sigma_wave"], dims="DO_waves"
        )

        # per-diplotype (non-additive) effects:
        nu_raw = pm.Normal("nu_raw", 0.0, 1.0, shape=Ng.shape[1])
        nu = pm.Deterministic("nu", config["sigma_nu"] * (Ng @ nu_raw))

        log_disp = pm.Normal(
            "log_disp",
            mu=np.log(config["disp_prior_median"]),
            sigma=config["sigma_log_disp"],
        )
        mu = pm.Deterministic(
            "mu",
            (
                pm.math.exp(beta[_hap1] + pm.math.log(_eff_len1))
                + pm.math.exp(beta[_hap2] + pm.math.log(_eff_len2))
            )
            * pm.math.exp(
                intercept
                + sex * beta_male
                + beta_DO_wave[DO_wave]
                + pm.math.log(_sf)
                + nu[dip_idx]
            ),
            dims="samples",
        )
        pm.NegativeBinomial(
            "total_reads",
            mu=mu,
            alpha=1 / np.exp(log_disp),
            observed=_totals,
            dims="samples",
        )
    return total_model


def _summary(idata, **kwargs):
    return pl.DataFrame(az.summary(idata, **kwargs).reset_index(names="variable"))


def summarize_total_model(idata):
    """Summarizes the posterior distribution from data sampled from an ASE model"""

    # Prioritize beta values since they're the values we actually care about
    beta_summary = _summary(idata, var_names=["beta"])
    # The rest are less important
    core_summary = _summary(
        idata, var_names=["intercept", "log_disp", "beta_DO_wave", "beta_male"]
    )
    nu = idata.posterior["nu"].mean(axis=(0, 1)).data
    # Sample-specific effects, less important
    rest_summary = _summary(idata, var_names=["mu"])
    beta_draws = az.extract(idata, "posterior")["beta"].to_numpy()
    beta_cov = np.cov(beta_draws)

    return {
        "beta": beta_summary.rows_by_key("variable", unique=True, named=True),
        "core": core_summary.rows_by_key("variable", unique=True, named=True),
        "beta_cov": beta_cov.tolist(),
        "nu": nu.tolist(),
        "diagnostic": {
            "max_rhat_beta": beta_summary["r_hat"].max(),
            "max_rhat_core": core_summary["r_hat"].max(),
            "max_rhat_rest": rest_summary["r_hat"].max(),
            "min_ess_bulk_beta": beta_summary["ess_bulk"].min(),
            "min_ess_bulk_core": core_summary["ess_bulk"].min(),
            "min_ess_bulk_rest": rest_summary["ess_bulk"].min(),
            "min_ess_tail_beta": beta_summary["ess_tail"].min(),
            "min_ess_tail_core": core_summary["ess_tail"].min(),
            "min_ess_tail_rest": rest_summary["ess_tail"].min(),
        },
        "info": {
            "n_samples": idata["constant_data"]["totals"].shape[0],
            "n_diverging": int(idata["sample_stats"]["diverging"].sum()),
            "mean_tree_depth": float(idata["sample_stats"]["depth"].mean()),
            "maxdepth_reached_fraction": float(
                idata["sample_stats"]["maxdepth_reached"].mean()
            ),
            "sampling_time": idata["posterior"].attrs["sampling_time"],
        },
    }
