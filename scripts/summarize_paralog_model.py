"""
Summarize the paralog compensation fits of one chunk into a JSON list, two entries per
pair, one per direction (A = locus gene, B = response gene):
    theta, cov_theta       effect of A's locus on B (B's fit)
    beta_a, cov_beta_a     A's locus' effect on A itself, on theta's (additive) scale: the
                           additive projection z_cis of the own-locus term of A's fit,
                           from A's unique reads (like theta, so reads A shares with B
                           cannot couple the two). See ase_buffering/paralog_model.py
    beta_a_allelic         the allelic own-locus effects b of A's fit (log of each
                           allele's expression), from which beta_a is projected
    beta_b, beta_b_allelic the same for B's own locus (B's fit; nuisance)
    compensation           theta = kappa * beta_a by Deming-type regression
                           (ase_buffering/covariance_deming_regression.py): kappa (the
                           elasticity of B w.r.t. A; < 0 = compensation) and its angle
                           phi with profile intervals; tests of kappa = 0: score z
                           (kappa0_z, exactly N(0, 1) under kappa = 0; < 0 = compensation)
                           and likelihood ratio (kappa0_lr, kappa0_p: anticonservative
                           when beta_a is weak); goodness of fit of a single kappa; the
                           profile deviance on the common angle grid (profile_Q, for
                           ase_buffering/deconvolution.py)
    theta_test             chi2 test of theta = 0 (any effect of A's locus on B)
    beta_a_test            chi2 test of beta_a = 0 (strength of A's own genetic effects)
    beta_a_total           A's allelic effects from the total-counts model (all of A's
                           reads), for comparison with beta_a_allelic only (null if A
                           has no total-model fit)
"""

import argparse
import json

import numpy as np
import polars as pl
import yaml

from util.netcdf import load_result
from ase_buffering.paralog_model import summarize_paralog_model
from ase_buffering.covariance_deming_regression import (
    covariance_deming_regression,
    effects_test,
)

parser = argparse.ArgumentParser()
parser.add_argument("--samples", help=".nc file from run_paralog_model.py")
parser.add_argument("--chunk", help="chunk TSV: fit_id, pair_type, gene_1, gene_2")
parser.add_argument("--buffering", help="results/{tissue}/buffering_full_results.parquet")
parser.add_argument("--outfile")
args = parser.parse_args()

HAPLOTYPES = yaml.safe_load(open("config.yaml"))["haplotypes"].split(",")


chunk = pl.read_csv(args.chunk, separator="\t")
genes = list(set(chunk["gene_1"]) | set(chunk["gene_2"]))
total_beta = {}
for row in (
    pl.scan_parquet(args.buffering)
    .filter(pl.col("gene_id").is_in(genes), pl.col("error") == "none")
    .select("gene_id", "total_model")
    .collect()
    .to_dicts()
):
    tm = row["total_model"]
    total_beta[row["gene_id"]] = (
        [tm["beta"][f"beta[{h}]"]["mean"] for h in HAPLOTYPES],
        tm["beta_cov"],
    )


def load_fit(fit_id, gene):
    """(summary, None) or (None, error message) for the fit with `gene` as the response."""
    idata, err = load_result(args.samples, f"{fit_id}__{gene}")
    if err is not None:
        return None, f"{err['error_type']}: {err['error']}"
    try:
        return dict(**summarize_paralog_model(idata), runtime=float(idata.posterior.attrs["runtime_s"])), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


results = []
for pair in chunk.to_dicts():
    fit_id = pair["fit_id"]
    fits = {g: load_fit(fit_id, g) for g in (pair["gene_1"], pair["gene_2"])}
    for gene_a, gene_b in [(pair["gene_1"], pair["gene_2"]), (pair["gene_2"], pair["gene_1"])]:
        out = dict(
            pair_id=f"{pair['pair_type']}__{gene_a}__{gene_b}",
            fit_id=fit_id,
            pair_type=pair["pair_type"],
            gene_a=gene_a,
            gene_b=gene_b,
        )
        (fit_a, err_a), (fit_b, err_b) = fits[gene_a], fits[gene_b]
        if err_a or err_b:
            out["error"] = "; ".join(
                f"fit of {g}: {e}" for g, e in [(gene_a, err_a), (gene_b, err_b)] if e
            )
            results.append(out)
            continue
        theta, V_theta = np.array(fit_b["theta"]), np.array(fit_b["cov_theta"])
        beta_a, V_a = np.array(fit_a["z_cis"]), np.array(fit_a["cov_z_cis"])
        # theta = kappa * beta_a; tests of kappa = 0
        dem = covariance_deming_regression(beta_a, theta, V_a, V_theta, null_slope=0.0)
        total = total_beta.get(gene_a)
        out.update(
            error="none",
            theta=fit_b["theta"],
            cov_theta=fit_b["cov_theta"],
            beta_a=fit_a["z_cis"],
            cov_beta_a=fit_a["cov_z_cis"],
            beta_a_allelic=fit_a["beta_cis"],
            cov_beta_a_allelic=fit_a["cov_beta_cis"],
            beta_b=fit_b["z_cis"],
            cov_beta_b=fit_b["cov_z_cis"],
            beta_b_allelic=fit_b["beta_cis"],
            cov_beta_b_allelic=fit_b["cov_beta_cis"],
            theta_test=effects_test(theta, V_theta),
            beta_a_test=effects_test(beta_a, V_a),
            compensation=dict(
                kappa=dem["lambda"],
                kappa_lo=dem["lo"],
                kappa_hi=dem["hi"],
                kappa_bounded=dem["bounded"],
                phi=dem["phi"],
                phi_lo=dem["phi_lo"],
                phi_hi=dem["phi_hi"],
                ci_whole=dem["ci_whole"],
                ci_disjoint=dem["ci_disjoint"],
                kappa0_z=dem["z"],
                kappa0_z_p=dem["z_p"],
                kappa0_lr=dem["lr"],
                kappa0_p=dem["lr_p"],
                Q=dem["Q"],
                df_gof=dem["df_gof"],
                p_gof=dem["p_gof"],
                profile_Q=dem["profile_Q"],
            ),
            beta_a_total=total[0] if total else None,
            cov_beta_a_total=total[1] if total else None,
            # B's fit (theta) and A's fit (beta_a): covariates, dispersion, QC
            fit_b={k: fit_b[k] for k in ("intercept", "beta_male", "beta_wave", "waves", "log_disp", "diagnostics", "runtime")},
            fit_a={k: fit_a[k] for k in ("intercept", "beta_male", "beta_wave", "waves", "log_disp", "diagnostics", "runtime")},
        )
        results.append(out)

with open(args.outfile, "wt") as f:
    json.dump(results, f)
