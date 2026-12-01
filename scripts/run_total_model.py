"""
Fit the total-counts model (ase_buffering/total_counts_model.py) to each gene and save
the posterior samples of all genes to one .nc file (util/netcdf.py), one group per
gene; genes that fail get an error group instead.
"""

import argparse

import numpy as np
import polars as pl
import pymc as pm
import yaml

from util.compat_classes import load_class_counts
from util.netcdf import GeneError, save_results
from ase_buffering.total_counts_model import make_total_model

parser = argparse.ArgumentParser("Fit the total-counts model to the given genes")
parser.add_argument("--tissue", help="which tissue to use")
parser.add_argument("--class_counts", help="processed/{tissue}/class_counts.parquet")
parser.add_argument("--outfile", help=".nc output file")
parser.add_argument("--gene_ids_file", help="file with one gene id per line")
parser.add_argument("--cores", type=int, help="how many cores to use", default=4)
parser.add_argument("--chains", type=int, help="how many chains to make", default=4)
args = parser.parse_args()

TISSUE = args.tissue

gene_ids = [x.strip() for x in open(args.gene_ids_file).read().splitlines()]
print(f"Running on {len(gene_ids)} genes (gene_ids={gene_ids[:5]}...")

config = yaml.load(open("config.yaml"), Loader=yaml.Loader)
HAPLOTYPES = config["haplotypes"].split(",")

size_factors = pl.read_csv(f"processed/{TISSUE}/size_factors.txt", separator="\t")
effective_lengths = pl.read_parquet(
    f"processed/{TISSUE}/effective_lengths.by_gene.parquet"
)
genotypes = pl.read_parquet("processed/genotypes.parquet").select(
    "gene_id",
    "mouse_id",
    "genotype_confidence",
    diplotype="genotype",
)
sample_info = (
    pl.read_csv("phenotypes.csv.gz")
    .rename({"mouse.id": "mouse_id"})
    .with_columns(
        pl.col("DOwave").cast(str).cast(pl.Enum([str(x) for x in range(1, 6)]))
    )
    .join(size_factors, "mouse_id")
)

# The tissue's mice (outliers already excluded) and their reads' classes
class_counts = load_class_counts(args.class_counts, gene_ids, HAPLOTYPES)

quiet = len(gene_ids) > 1
results = {}
for gene_id in gene_ids:
    try:
        print(f"Modelling {gene_id}", flush=True)
        if gene_id not in class_counts:
            print(f"Skipping {gene_id} - no reads")
            continue
        gene_class_counts = class_counts[gene_id]
        median_expr = np.median(gene_class_counts.counts.sum(axis=1))
        if median_expr < 50:
            print(f"Skipping {gene_id} - median expression too low")
            continue

        total_model = make_total_model(
            gene_id,
            gene_class_counts,
            genotypes,
            sample_info,
            effective_lengths.filter(gene_id=gene_id).select(
                "mouse_id", "haplotype", "effective_length"
            ),
            # Same genotype filter as the ASE model (prepare_gene_data)
            min_genotype_confidence=0.9,
        )
        with total_model:
            idata_total = pm.sample(
                500,
                cores=args.cores,
                chains=args.chains,
                random_seed=101,
                nuts_sampler="nutpie",
                quiet=quiet,
            )
        results[gene_id] = idata_total

    except Exception as e:
        print(f"Encountered an error in {gene_id}:\n{e}")
        results[gene_id] = GeneError(e)

save_results(results, args.outfile)
