"""
Figure and numbers for buffering (results/{tissue}/buffering_full_results.parquet and
results/{tissue}/gene_qc.parquet, for every tissue in config.yaml `run`).

Genes: util/selection.py (buffering_genes). Distribution of lambda across genes:
ase_buffering/deconvolution.py. Buffered genes: flipped-null FDR of the score z of
lambda = 1 (paper/scripts/_common.py, flipped_fdr).

Usage (from the repository root): python paper/scripts/buffering.py --outdir paper
"""

import argparse

import lets_plot as lp
import numpy as np
import polars as pl

from ase_buffering import deconvolution
from util.selection import buffering_genes, buffering_table
from _common import (
    CONFIG, TISSUES, binned_weights, flipped_fdr, fmt_int, fmt_pct, fmt_pct_range, log_histogram,
    save_figure, write_numbers, write_table,
)

parser = argparse.ArgumentParser()
parser.add_argument("--outdir", default="paper")
parser.add_argument("--n_boot", type=int, default=200)
args = parser.parse_args()

PARAMS = CONFIG["analysis"]["buffering"]
RANGES = {
    "buffered": (-np.inf, 0.9),  # buffered by more than 10%
    "near_unbuffered": (0.9, 1.1),
    "amplified": (1.1, np.inf),
}

numbers, summary_rows, weights, z_rows = {}, [], [], []
for tissue in TISSUES:
    table = buffering_table(pl.read_parquet(f"results/{tissue}/buffering_full_results.parquet"), PARAMS)
    genes = buffering_genes(table, pl.read_parquet(f"results/{tissue}/gene_qc.parquet"), PARAMS)
    fit = deconvolution.fit(np.array(genes["profile_Q"].to_list()), RANGES, n_boot=args.n_boot)
    s = fit["summary"]
    _, n_fdr10, t_fdr10 = flipped_fdr(genes["z"].to_numpy())
    numbers[tissue] = dict(
        n_genes_fitted=fmt_int(table.height),
        n_genes=fmt_int(genes.height),
        frac_buffered=fmt_pct(s["buffered"]["estimate"]),
        frac_buffered_ci=fmt_pct_range(s["buffered"]["ci_lo"], s["buffered"]["ci_hi"]),
        frac_buffered_upper=fmt_pct(s["buffered"]["upper_95"]),
        frac_not_buffered=fmt_pct(1 - s["buffered"]["estimate"]),
        frac_near_unbuffered=fmt_pct(s["near_unbuffered"]["estimate"]),
        frac_near_unbuffered_ci=fmt_pct_range(s["near_unbuffered"]["ci_lo"], s["near_unbuffered"]["ci_hi"]),
        frac_amplified=fmt_pct(s["amplified"]["estimate"]),
        n_buffered_fdr10=fmt_int(n_fdr10),
    )
    summary_rows.append(dict(
        Tissue=tissue,
        Genes=fmt_int(genes.height),
        **{"λ ≤ 0.9 (95% CI)": f"{fmt_pct(s['buffered']['estimate'])} ({fmt_pct_range(s['buffered']['ci_lo'], s['buffered']['ci_hi'])})"},
        **{"0.9 < λ ≤ 1.1 (95% CI)": f"{fmt_pct(s['near_unbuffered']['estimate'])} ({fmt_pct_range(s['near_unbuffered']['ci_lo'], s['near_unbuffered']['ci_hi'])})"},
        **{"Buffered at FDR 10%": fmt_int(n_fdr10)},
    ))
    weights.append(binned_weights(deconvolution.PHI_GRID, fit["w"]).with_columns(tissue=pl.lit(tissue)))
    z = genes["z"].drop_nulls().drop_nans().to_numpy()
    z_rows.append(
        log_histogram({"observed (z < 0)": z[z < 0], "flipped (−z, z > 0)": -z[z > 0]})
        .with_columns(tissue=pl.lit(tissue))
    )

write_numbers(args.outdir, "buffering", numbers)
write_table(args.outdir, "buffering", pl.DataFrame(summary_rows))

# Figure: (a) distribution of lambda across genes; (b) score z against the flipped null
a = (
    lp.ggplot(pl.concat(weights))
    + lp.geom_rect(lp.aes(xmin="xmin", xmax="xmax", ymin="ymin", ymax="weight"), fill="grey30")
    + lp.geom_vline(xintercept=45, linetype="dashed")
    + lp.geom_vline(xintercept=0, linetype="dotted")
    + lp.facet_grid(y="tissue")
    + lp.scale_x_continuous(breaks=[-90, -45, 0, 45, 90])
    + lp.labs(x="φ = atan(λ), degrees", y="fraction of genes", title="a")
    + lp.theme_classic()
)
b = (
    lp.ggplot(pl.concat(z_rows))
    + lp.geom_rect(lp.aes(xmin="xmin", xmax="xmax", ymin="ymin", ymax="count", fill="group"), alpha=0.5)
    + lp.facet_grid(y="tissue")
    + lp.scale_y_log10(limits=(0.5, None))
    + lp.labs(x="score z of λ = 1 (buffered side)", y="genes", fill="", title="b")
    + lp.theme_classic()
    + lp.theme(legend_position="bottom")
)
save_figure(lp.gggrid([a, b], ncol=2), args.outdir, "buffering", width=7, height=1.6 + 1.6 * len(TISSUES))
