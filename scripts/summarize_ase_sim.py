"""
Summarize the ASE model (ase_buffering/ase_model_joint.py) on the class-level
simulation, against the truth. Over genes, reports:
  * beta calibration: Q = (beta_hat - beta)' V^+ (beta_hat - beta) with V = cov_beta.
    Calibrated: Q ~ chi2_7, so mean/7 = 1, median/6.35 = 1, 5% above 14.07.
    Also over the converged genes only.
  * convergence: R-hat, ESS, divergences, separation of chain means
  * recovery of sigma_u / sigma_gamma (Spearman correlation with the truth)
  * runtime

Writes the table to --outfile and per-gene values to <outfile>.genes.parquet.
"""

import argparse
import json
import pathlib

import numpy as np
import polars as pl

parser = argparse.ArgumentParser()
parser.add_argument("files", nargs="+", help="per-chunk ASE summary JSONs")
parser.add_argument("--truths", default="processed/simulated_classes/gene_truths.parquet")
parser.add_argument("--outfile", required=True)
args = parser.parse_args()

CHI2_7_MEDIAN = 6.346
CHI2_7_Q95 = 14.067

truths = pl.read_parquet(args.truths)
true_beta = {g: np.asarray(b) for g, b in zip(truths["gene_id"], truths["beta"].to_list())}


def mahalanobis(d, V):
    w, U = np.linalg.eigh(np.asarray(V))
    k = w > w.max() * 1e-8
    z = U[:, k].T @ d
    return float(np.sum(z**2 / w[k]))


rows = []
for path in args.files:
    for s in json.load(open(path)):
        g = s["gene_id"]
        if s.get("error") != "none":
            rows.append(dict(gene_id=g, ok=False, error=s["error"]))
            continue
        V = np.asarray(s["cov_beta"])
        dg = s["diagnostics"]
        sd = np.sqrt(np.clip(np.diag(V), 1e-12, None))
        chain_means = np.asarray(s["beta_chain_means"])  # chains x haplotypes
        rows.append(
            dict(
                gene_id=g,
                ok=True,
                error="none",
                Q=mahalanobis(np.asarray(s["beta"]) - true_beta[g], V),
                sigma_u=s["sigma_u"],
                sigma_gamma=s["sigma_gamma"],
                max_rhat_beta=dg["beta"]["max_rhat"],
                min_ess_bulk_beta=dg["beta"]["min_ess_bulk"],
                max_rhat_sigma_gamma=dg["sigma_gamma"]["max_rhat"],
                min_ess_bulk_sigma_gamma=dg["sigma_gamma"]["min_ess_bulk"],
                max_rhat_q=dg["q"]["max_rhat"],
                n_divergences=dg["n_divergences"],
                # largest spread of chain means, in posterior sds
                chain_spread=float(((chain_means.max(0) - chain_means.min(0)) / sd).max()),
                runtime=s.get("runtime"),
            )
        )

genes = pl.DataFrame(rows, infer_schema_length=None).join(
    truths.select("gene_id", true_sigma_u="sigma_u", true_sigma_gamma="sigma_gamma"),
    "gene_id",
    how="left",
)
ok = genes.filter("ok")
converged = (
    (pl.col("max_rhat_beta") < 1.01)
    & (pl.col("n_divergences") == 0)
    & (pl.col("chain_spread") < 1)
)
summary = ok.select(
    n_genes_ok=pl.len(),
    n_errors=pl.lit(genes.height - ok.height),
    Q_mean_ratio=pl.col("Q").mean() / 7,
    Q_median_ratio=pl.col("Q").median() / CHI2_7_MEDIAN,
    frac_Q_gt_q95=(pl.col("Q") > CHI2_7_Q95).mean(),
    frac_converged=converged.mean(),
    Q_mean_ratio_converged=pl.col("Q").filter(converged).mean() / 7,
    Q_median_ratio_converged=pl.col("Q").filter(converged).median() / CHI2_7_MEDIAN,
    frac_rhat_beta_gt_1_01=(pl.col("max_rhat_beta") > 1.01).mean(),
    frac_rhat_beta_gt_1_05=(pl.col("max_rhat_beta") > 1.05).mean(),
    frac_any_divergence=(pl.col("n_divergences") > 0).mean(),
    frac_chain_spread_gt_1sd=(pl.col("chain_spread") > 1).mean(),
    median_min_ess_bulk_beta=pl.col("min_ess_bulk_beta").median(),
    median_min_ess_bulk_sigma_gamma=pl.col("min_ess_bulk_sigma_gamma").median(),
    frac_rhat_sigma_gamma_gt_1_01=(pl.col("max_rhat_sigma_gamma") > 1.01).mean(),
    frac_rhat_q_gt_1_01=(pl.col("max_rhat_q") > 1.01).mean(),
    corr_sigma_u_truth=pl.corr("sigma_u", "true_sigma_u", method="spearman"),
    corr_sigma_gamma_truth=pl.corr("sigma_gamma", "true_sigma_gamma", method="spearman"),
    median_runtime_s=pl.col("runtime").median(),
)

out = pathlib.Path(args.outfile)
genes.write_parquet(out.with_suffix(".genes.parquet"))
with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=250, float_precision=3):
    text = (
        "ASE model on simulated data\n"
        "(calibrated: Q ratios 1, frac_Q_gt_q95 0.05)\n\n"
        f"{summary.transpose(include_header=True, column_names=['value'])}\n"
    )
print(text)
out.write_text(text)
