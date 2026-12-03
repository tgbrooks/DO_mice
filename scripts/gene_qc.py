"""Gene QC for the buffering analysis (util/gene_qc.py) for one tissue."""

import argparse

import polars as pl
import yaml

from util.gene_qc import gene_qc

parser = argparse.ArgumentParser()
parser.add_argument("--tissue")
parser.add_argument("--sim_reads", help="processed/simulated_reads/allele_unique_reads.parquet")
parser.add_argument("--sim_source_counts", help="processed/simulated_reads/source_counts_by_gene.txt")
parser.add_argument("--allele_unique", help="processed/{tissue}/allele_unique_reads.parquet")
parser.add_argument("--outfile")
args = parser.parse_args()

config = yaml.safe_load(open("config.yaml"))
qc = gene_qc(
    pl.read_parquet(args.sim_reads),
    pl.read_csv(args.sim_source_counts, separator="\t"),
    pl.read_parquet(args.allele_unique),
    config["outlier_ids"].get(args.tissue, []),
    config["gene_qc"],
)
qc.write_parquet(args.outfile)
print(qc.select(pl.col(c).sum() for c in qc.columns if c.startswith("passes")))
