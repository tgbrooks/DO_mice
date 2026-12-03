"""
Flat per-gene / per-direction tables of the buffering and paralog results, and the
selection of the genes / directions that enter the summaries, with the thresholds of
config.yaml (analysis). Shared by the notebooks' summaries and the manuscript
(paper/scripts/), so both use the same genes.
"""

import polars as pl


def _field(path: str) -> pl.Expr:
    first, *rest = path.split(".")
    e = pl.col(first)
    for r in rest:
        e = e.struct.field(r)
    return e


def buffering_table(results: pl.DataFrame, params: dict) -> pl.DataFrame:
    """
    One row per successfully fitted gene of results/{tissue}/buffering_full_results.parquet:
    the buffering fit (lambda, its angle and interval, tests of lambda = 1, goodness of
    fit, profile deviance), the strength of the ASE effects, and whether each model
    converged (ase_success, total_success; thresholds: config analysis.buffering).
    """
    return (
        results.filter(pl.col("error") == "none")
        .select(
            "gene_id",
            **{
                name: _field(f"buffering.{f}")
                for name, f in [
                    ("lambda", "lambda"), ("phi", "phi"), ("lambda_lo", "lo"), ("lambda_hi", "hi"),
                    ("lambda_bounded", "bounded"), ("z", "z"), ("z_p", "z_p"), ("lr_p", "lr_p"),
                    ("chi2_p", "chi2_p"), ("gof_p", "p_gof"), ("profile_Q", "profile_Q"),
                ]
            },
            ase_test_p=_field("ase_test.p"),
            sigma_u=_field("ase_model.sigma_u"),
            sigma_gamma=_field("ase_model.sigma_gamma"),
            ase_n_divergences=_field("ase_model.diagnostics.n_divergences"),
            ase_max_rhat_beta=_field("ase_model.diagnostics.beta.max_rhat"),
            ase_min_ess_bulk_beta=_field("ase_model.diagnostics.beta.min_ess_bulk"),
            ase_min_ess_tail_beta=_field("ase_model.diagnostics.beta.min_ess_tail"),
            total_n_diverging=_field("total_model.info.n_diverging"),
            total_max_rhat_beta=_field("total_model.diagnostic.max_rhat_beta"),
            total_max_rhat_core=_field("total_model.diagnostic.max_rhat_core"),
            total_min_ess_bulk_beta=_field("total_model.diagnostic.min_ess_bulk_beta"),
            total_min_ess_tail_beta=_field("total_model.diagnostic.min_ess_tail_beta"),
        )
        .with_columns(
            ase_success=(pl.col("ase_n_divergences") <= params["max_ase_divergences"])
            & (pl.col("ase_max_rhat_beta") < params["max_rhat"])
            & (pl.col("ase_min_ess_bulk_beta") > params["min_ess"])
            & (pl.col("ase_min_ess_tail_beta") > params["min_ess"]),
            total_success=(pl.col("total_n_diverging") == 0)
            & (pl.col("total_max_rhat_beta") < params["max_rhat"])
            & (pl.col("total_max_rhat_core") < params["total_max_rhat_core"])
            & (pl.col("total_min_ess_bulk_beta") > params["min_ess"])
            & (pl.col("total_min_ess_tail_beta") > params["min_ess"]),
        )
    )


def buffering_genes(table: pl.DataFrame, gene_qc: pl.DataFrame, params: dict) -> pl.DataFrame:
    """Genes for the buffering summaries: pass the gene QC (util/gene_qc.py), both models
    converged, clear ASE, and one buffering factor fits."""
    good = gene_qc.filter("passes")["gene_id"].implode()
    return table.filter(
        pl.col("gene_id").is_in(good),
        "ase_success",
        "total_success",
        pl.col("ase_test_p") < params["max_ase_test_p"],
        pl.col("gof_p") > params["min_gof_p"],
    )


def paralog_table(results: pl.DataFrame, params: dict) -> pl.DataFrame:
    """
    One row per successfully fitted direction (A -> B) of
    results/{tissue}/paralog_results.parquet, with `converged` and `informative`
    (thresholds: config analysis.paralogs).
    """
    fb = "fit_b.diagnostics"
    fa = "fit_a.diagnostics"
    return (
        results.filter(pl.col("error") == "none")
        .select(
            "pair_id", "fit_id", "pair_type", "gene_a", "gene_b",
            **{
                name: _field(f"compensation.{f}")
                for name, f in [
                    ("kappa", "kappa"), ("kappa_lo", "kappa_lo"), ("kappa_hi", "kappa_hi"),
                    ("kappa_bounded", "kappa_bounded"), ("phi", "phi"), ("z", "kappa0_z"),
                    ("z_p", "kappa0_z_p"), ("lr_p", "kappa0_p"), ("gof_p", "p_gof"),
                    ("profile_Q", "profile_Q"),
                ]
            },
            theta_p=_field("theta_test.p"),
            beta_a_p=_field("beta_a_test.p"),
            n_divergences_b=_field(f"{fb}.n_divergences"),
            max_rhat_theta=_field(f"{fb}.theta.max_rhat"),
            n_divergences_a=_field(f"{fa}.n_divergences"),
            max_rhat_beta_a=_field(f"{fa}.z_cis.max_rhat"),
        )
        .with_columns(
            converged=(pl.col("n_divergences_b") <= params["max_divergences"])
            & (pl.col("max_rhat_theta") < params["max_rhat"])
            & (pl.col("n_divergences_a") <= params["max_divergences"])
            & (pl.col("max_rhat_beta_a") < params["max_rhat"]),
            informative=pl.col("beta_a_p") < params["max_beta_a_p"],
        )
    )


def paralog_directions(table: pl.DataFrame) -> pl.DataFrame:
    """Directions for the compensation summaries: converged and informative."""
    return table.filter("converged", "informative")
