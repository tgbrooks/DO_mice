"""
Figure and numbers for paralog compensation (results/{tissue}/paralog_results.parquet,
every tissue in config.yaml `run`).

Directions: util/selection.py (paralog_directions: converged, informative).
Distribution of kappa across directions, paralog and null pairs separately:
ase_buffering/deconvolution.py. Compensated directions: flipped-null FDR of the score z
of kappa = 0 (paper/scripts/_common.py, flipped_fdr), and how many null-pair directions
pass the same threshold.

Usage (from the repository root): python paper/scripts/paralogs.py --outdir paper
"""

import argparse

import lets_plot as lp
import numpy as np
import polars as pl

from ase_buffering import deconvolution
from util.selection import paralog_directions, paralog_table
from _common import (
    CONFIG, TISSUES, binned_weights, flipped_fdr, fmt_int, fmt_pct, fmt_pct_range, save_figure,
    write_numbers, write_table,
)

parser = argparse.ArgumentParser()
parser.add_argument("--outdir", default="paper")
parser.add_argument("--n_boot", type=int, default=200)
args = parser.parse_args()

PARAMS = CONFIG["analysis"]["paralogs"]
RANGES = {
    "compensated": (-np.inf, -0.1),  # compensation of more than 10%
    "near_zero": (-0.1, 0.1),
    "coregulated": (0.1, np.inf),
}

numbers, summary_rows, weights = {}, [], []
for tissue in TISSUES:
    dirs = paralog_directions(paralog_table(pl.read_parquet(f"results/{tissue}/paralog_results.parquet"), PARAMS))
    numbers[tissue] = {}
    for pair_type in ["paralog", "null"]:
        d = dirs.filter(pair_type=pair_type)
        if d.height == 0:
            continue
        fit = deconvolution.fit(np.array(d["profile_Q"].to_list()), RANGES, n_boot=args.n_boot)
        s = fit["summary"]
        rows, n_fdr10, t_fdr10 = flipped_fdr(d["z"].to_numpy())
        numbers[tissue][pair_type] = dict(
            n_directions=fmt_int(d.height),
            frac_compensated=fmt_pct(s["compensated"]["estimate"]),
            frac_compensated_ci=fmt_pct_range(s["compensated"]["ci_lo"], s["compensated"]["ci_hi"]),
            frac_compensated_upper=fmt_pct(s["compensated"]["upper_95"]),
            frac_near_zero=fmt_pct(s["near_zero"]["estimate"]),
            n_compensated_fdr10=fmt_int(n_fdr10),
        )
        summary_rows.append(dict(
            Tissue=tissue,
            Pairs=pair_type,
            Directions=fmt_int(d.height),
            **{"κ ≤ −0.1 (95% CI)": f"{fmt_pct(s['compensated']['estimate'])} ({fmt_pct_range(s['compensated']['ci_lo'], s['compensated']['ci_hi'])})"},
            **{"−0.1 < κ ≤ 0.1": fmt_pct(s["near_zero"]["estimate"])},
            **{"Compensated at FDR 10%": fmt_int(n_fdr10)},
        ))
        weights.append(
            binned_weights(deconvolution.PHI_GRID, fit["w"]).with_columns(tissue=pl.lit(tissue), pairs=pl.lit(pair_type))
        )

write_numbers(args.outdir, "paralogs", numbers)
write_table(args.outdir, "paralogs", pl.DataFrame(summary_rows))

plot = (
    lp.ggplot(pl.concat(weights))
    + lp.geom_rect(lp.aes(xmin="xmin", xmax="xmax", ymin="ymin", ymax="weight", fill="pairs"), alpha=0.5)
    + lp.geom_vline(xintercept=0, linetype="dotted")
    + lp.geom_vline(xintercept=-45, linetype="dashed")
    + lp.facet_grid(y="tissue")
    + lp.scale_x_continuous(breaks=[-90, -45, 0, 45, 90])
    + lp.labs(x="φ = atan(κ), degrees", y="fraction of directions", fill="")
    + lp.theme_classic()
    + lp.theme(legend_position="bottom")
)
save_figure(plot, args.outdir, "paralogs", width=5, height=1.2 + 1.6 * len(TISSUES))
