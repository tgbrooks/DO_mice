"""
Fit the joint ASE model (ase_buffering/ase_model_joint.py) to each gene and save the
posterior samples of all genes to one .nc file (util/netcdf.py), one group per gene.
Genes that fail or are skipped get an error group instead; skipped genes' messages
start with SKIPPED_PREFIX. The config, draws and runtime are stored in each gene's
posterior attrs. scripts/summarize_ase_model_joint.py turns the file into JSON.
"""

import argparse
import json
import time

import numpy as np
import polars as pl
import pymc as pm
import yaml

from util.compat_classes import load_class_counts
from util.netcdf import GeneError, save_results
from ase_buffering.gene_data import prepare_gene_data
from ase_buffering.ase_model_joint import DEFAULTS, make_joint_model

parser = argparse.ArgumentParser("Fit the joint ASE model to the given genes")
parser.add_argument("--tissue", help="which tissue to use")
parser.add_argument("--class_counts", help="processed/{tissue}/class_counts.parquet")
parser.add_argument("--outfile", help=".nc output file")
parser.add_argument("--gene_ids_file", help="file with one gene id per line")
parser.add_argument("--cores", type=int, default=4)
parser.add_argument("--config", default=None, help="JSON dict overriding DEFAULTS")
args = parser.parse_args()

TISSUE = args.tissue
CONFIG = {**DEFAULTS, **(json.loads(args.config) if args.config else {})}

gene_ids = [x.strip() for x in open(args.gene_ids_file).read().splitlines()]
print(f"Running on {len(gene_ids)} genes (gene_ids={gene_ids[:5]}...")

config = yaml.load(open("config.yaml"), Loader=yaml.Loader)
HAPLOTYPES = config["haplotypes"].split(",")
MODELS = config["models"]
SAMPLING = MODELS["sampling"]["ase"]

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
class_counts = load_class_counts(args.class_counts, gene_ids, HAPLOTYPES)

SKIPPED_PREFIX = "SKIPPED: "


class SkippedGene(Exception):
    pass


quiet = len(gene_ids) > 1
results = {}
for gene_id in gene_ids:
    try:
        start = time.time()
        print(f"Modelling {gene_id}", flush=True)
        if gene_id not in class_counts:
            raise SkippedGene(f"{SKIPPED_PREFIX}no reads")
        gene_class_counts = class_counts[gene_id]
        median_expr = np.median(gene_class_counts.counts.sum(axis=1))
        if median_expr < MODELS["min_median_reads"]:
            raise SkippedGene(
                f"{SKIPPED_PREFIX}median expression {median_expr} < {MODELS['min_median_reads']}"
            )
        gene_data = prepare_gene_data(
            gene_id,
            gene_class_counts,
            genotypes,
            effective_lengths.filter(gene_id=gene_id).select(
                "mouse_id", "haplotype", "effective_length"
            ),
            config=dict(min_genotype_confidence=MODELS["min_genotype_confidence"]),
        )
        n_het = int((gene_data.sign != 0).sum())
        if n_het < MODELS["min_n_het"]:
            raise ValueError(f"Only {n_het} heterozygous mice")
        with make_joint_model(gene_data, CONFIG):
            idata = pm.sample(
                SAMPLING["draws"],
                cores=args.cores,
                chains=SAMPLING["chains"],
                random_seed=SAMPLING["seed"],
                nuts_sampler="nutpie",
                quiet=quiet,
                target_accept=SAMPLING["target_accept"],
            )
        idata.posterior.attrs["joint_config"] = json.dumps(CONFIG)
        idata.posterior.attrs["sampling"] = json.dumps(SAMPLING)
        idata.posterior.attrs["draws"] = SAMPLING["draws"]
        idata.posterior.attrs["runtime_s"] = time.time() - start
        results[gene_id] = idata
    except Exception as e:
        print(f"{gene_id}: {e}")
        results[gene_id] = GeneError(e)

save_results(results, args.outfile)
