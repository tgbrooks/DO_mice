"""
Buffering of each gene: the ASE model's haplotype effects (summarize_ase_model_joint.py)
against the total-counts model's (run_total_model.py), by Deming-type regression
(beta_total = lambda * beta_ASE; ase_buffering/covariance_deming_regression.py): lambda
with its profile interval, the tests of lambda = 1 (score z, likelihood ratio, joint
chi2), the goodness of fit of one lambda, and the profile deviance on the common angle
grid (for ase_buffering/deconvolution.py). Also chi2 tests of the ASE and total effects
(ase_test, total_test), and the plug-in quantities of the ASE model's gene data (alpha,
info, q_hat) for checks on simulated data.
"""

import argparse
import json
import time

import arviz as az
import numpy as np
import polars as pl
import yaml

from util.compat_classes import class_counts_mouse_ids, load_class_counts
from util.netcdf import load_result
from ase_buffering.total_counts_model import summarize_total_model
from ase_buffering.covariance_deming_regression import (
    covariance_deming_regression,
    effects_test,
)
from ase_buffering.gene_data import prepare_gene_data


parser = argparse.ArgumentParser("Buffering from the ASE and total-counts models")
parser.add_argument("--tissue", help="which tissue to use")
parser.add_argument("--class_counts", help="processed/{tissue}/class_counts.parquet")
parser.add_argument(
    "--ase", help="ASE model summary JSON (scripts/summarize_ase_model_joint.py)"
)
parser.add_argument("--total", help=".nc file of the total model (run_total_model.py)")
parser.add_argument("--outfile", help="parquet output file")
parser.add_argument("--gene_ids_file", help="file with one gene id per line")
args = parser.parse_args()

TISSUE = args.tissue
OUTFILE = args.outfile
ASE_FILE = args.ase
TOTAL_FILE = args.total

gene_ids = [x.strip() for x in open(args.gene_ids_file).read().splitlines()]
print(f"Running on {len(gene_ids)} genes (gene_ids={gene_ids[:5]}...")

config = yaml.load(open("config.yaml"), Loader=yaml.Loader)
HAPLOTYPES = config["haplotypes"].split(",")
MODELS = config["models"]

effective_lengths = pl.read_parquet(
    f"processed/{TISSUE}/effective_lengths.by_gene.parquet"
)
genotypes = pl.read_parquet("processed/genotypes.parquet").select(
    "gene_id",
    "mouse_id",
    "genotype_confidence",
    diplotype="genotype",
)

# The tissue's mice (outliers already excluded) and their reads' classes
mouse_ids = class_counts_mouse_ids(args.class_counts)
class_counts = load_class_counts(args.class_counts, gene_ids, HAPLOTYPES)

with open(ASE_FILE) as f:
    ase_results = {g["gene_id"]: g for g in json.load(f)}

quiet = len(gene_ids) > 1
results = []
for gene_id in gene_ids:
    try:
        _gene_start = time.time()
        print(f"Modelling {gene_id}", flush=True)
        if gene_id not in class_counts:
            print(f"Skipping {gene_id} - no reads")
            continue
        gene_class_counts = class_counts[gene_id]
        gene_effective_lengths = effective_lengths.filter(gene_id=gene_id).select(
            "mouse_id", "haplotype", "effective_length"
        )
        median_expr = np.median(gene_class_counts.counts.sum(axis=1))
        if median_expr < MODELS["min_median_reads"]:
            print(f"Skipping {gene_id} - median expression too low")
            continue

        ###### GENE DATA
        gene_data = prepare_gene_data(
            gene_id,
            gene_class_counts,
            genotypes,
            gene_effective_lengths,
            config=dict(
                min_genotype_confidence=MODELS["min_genotype_confidence"],
            ),
        )

        ##### BUFFERING MODEL
        ase = ase_results.get(gene_id)
        if ase is None or ase["error"] != "none":
            err = "missing from ASE results" if ase is None else ase["error"]
            print(f"Skipping {gene_id} due to ASE model: {err}")
            results.append({"gene_id": gene_id, "error": f"ASE model: {err}"})
            continue
        beta_ase = np.asarray(ase["beta"])
        cov_ase = np.asarray(ase["cov_beta"])

        idata_total, err_total = load_result(TOTAL_FILE, gene_id)
        if err_total is not None:
            print(f"Skipping {gene_id} due to error in total model: {err_total}")
            results.append(
                {"gene_id": gene_id, "error": f"Total model: {err_total['error']}"}
            )
            continue

        beta_total_draws = az.extract(idata_total, "posterior")["beta"].to_numpy()
        cov_total = np.cov(beta_total_draws)
        beta_total = np.mean(beta_total_draws, axis=1)
        # beta_total = lambda * beta_ASE; tests of lambda = 1 (unbuffered)
        buffering_res = covariance_deming_regression(
            beta_ase, beta_total, cov_ase, cov_total, null_slope=1.0
        )

        # Report results
        ase_summary = {k: v for k, v in ase.items() if k not in ("gene_id", "error")}
        total_summary = summarize_total_model(idata_total)

        results.append(
            {
                "gene_id": gene_id,
                "ase_model": ase_summary,
                "total_model": total_summary,
                "mouse_ids_used": gene_data.ids,  # same order as alpha.shape[0] and info; only hets get a u in ase_model
                "gene_data": {
                    "alpha": gene_data.alpha,
                    "info": gene_data.info,
                    "q_hat": gene_data.q_hat,
                },
                "buffering": buffering_res,
                # strength of the genetic effects (e.g. "genes with ASE": ase_test p)
                "ase_test": effects_test(beta_ase, cov_ase),
                "total_test": effects_test(beta_total, cov_total),
                "runtime": time.time() - _gene_start,
                "error": "none",
            }
        )
    except Exception as e:
        print(f"Encountered an error in {gene_id}:\n{e}")
        results.append({"gene_id": gene_id, "error": f"Exception: {e}"})

out = pl.DataFrame(results, infer_schema_length=None)
if "mouse_ids_used" in out.columns:
    out = out.with_columns(pl.col("mouse_ids_used").cast(pl.List(pl.Enum(mouse_ids))))
out.write_parquet(OUTFILE)
