"""
Fit the paralog compensation model (ase_buffering/paralog_model.py) to each pair of a
chunk, once with each gene as the response (its unique reads ~ own locus + the other
gene's locus), on the same mice. Saves the posterior samples to one .nc file
(util/netcdf.py) with one group per fit, named {fit_id}__{response gene}; fits that
fail get an error group instead.
"""

import argparse
import json
import time

import numpy as np
import polars as pl
import pymc as pm
import yaml

from util.netcdf import GeneError, save_results
from ase_buffering.paralog_model import DEFAULTS, make_paralog_model

parser = argparse.ArgumentParser("Fit the paralog compensation model to a chunk of pairs")
parser.add_argument("--tissue")
parser.add_argument("--chunk", help="chunk TSV: fit_id, pair_type, gene_1, gene_2")
parser.add_argument("--class_counts", help="processed/{tissue}/class_counts.parquet")
parser.add_argument("--outfile", help=".nc output file")
parser.add_argument("--cores", type=int, default=4)
parser.add_argument("--config", default=None, help="JSON dict overriding DEFAULTS")
args = parser.parse_args()

CONFIG = {**DEFAULTS, **(json.loads(args.config) if args.config else {})}
config = yaml.safe_load(open("config.yaml"))
MIN_GENOTYPE_CONFIDENCE = config["models"]["min_genotype_confidence"]
MIN_MICE = config["paralogs"]["min_mice"]
SAMPLING = config["models"]["sampling"]["paralog"]
HAPLOTYPES = config["haplotypes"].split(",")
HAP_TO_NUM = {h: i for i, h in enumerate(HAPLOTYPES)}

chunk = pl.read_csv(args.chunk, separator="\t")
genes = set(chunk["gene_1"]) | set(chunk["gene_2"])

# Response: per mouse, the reads unique to a gene (compatible with no other gene)
class_counts = (
    pl.scan_parquet(args.class_counts)
    .filter(pl.col("gene_id").is_in(list(genes)))
    .select("gene_id", "mouse_ids", "unique_count")
    .collect()
)
unique_reads = {
    row["gene_id"]: pl.DataFrame(
        {
            "mouse_id": [str(m) for m in row["mouse_ids"]],
            "y": np.sum(np.asarray(row["unique_count"], dtype=np.int64), axis=0),
        }
    )
    for row in class_counts.to_dicts()
}

genotypes = (
    pl.read_parquet("processed/genotypes.parquet")
    .filter(
        pl.col("gene_id").is_in(list(genes)),
        pl.col("genotype_confidence") > MIN_GENOTYPE_CONFIDENCE,
    )
    .select("gene_id", "mouse_id", "genotype")
)
sample_info = (
    pl.read_csv("phenotypes.csv.gz")
    .select(mouse_id="mouse.id", sex="sex", wave=pl.col("DOwave").cast(str))
    .join(
        pl.read_csv(f"processed/{args.tissue}/size_factors.txt", separator="\t"),
        "mouse_id",
    )
)


def pair_data(gene_1: str, gene_2: str) -> pl.DataFrame:
    """Mice with both genes' unique reads, confident genotypes at both loci, covariates."""
    for gene in (gene_1, gene_2):
        if gene not in unique_reads:
            raise ValueError(f"No class counts for {gene}")

    def geno(gene, name):
        return genotypes.filter(gene_id=gene).select("mouse_id", pl.col("genotype").alias(name))

    df = (
        unique_reads[gene_1].rename({"y": "y_1"})
        .join(unique_reads[gene_2].rename({"y": "y_2"}), "mouse_id")
        .join(geno(gene_1, "diplotype_1"), "mouse_id")
        .join(geno(gene_2, "diplotype_2"), "mouse_id")
        .join(sample_info, "mouse_id")
        .sort("mouse_id")
    )
    if df.height < MIN_MICE:
        raise ValueError(f"Only {df.height} mice with data for {gene_1}, {gene_2}")
    return df


def fit(df: pl.DataFrame, own: str, other: str):
    """Response = gene `own` (suffix 1 or 2), predictors its locus and `other`'s."""

    def haps(k):
        return np.array([HAP_TO_NUM[d[k]] for d in df[f"diplotype_{own}"]]), np.array(
            [HAP_TO_NUM[d[k]] for d in df[f"diplotype_{other}"]]
        )

    (own1, other1), (own2, other2) = haps(0), haps(1)
    waves = sorted(df["wave"].unique())
    with make_paralog_model(
        y=df[f"y_{own}"].to_numpy(),
        hap_own1=own1,
        hap_own2=own2,
        hap_other1=other1,
        hap_other2=other2,
        male=(df["sex"] == "M").cast(int).to_numpy(),
        wave=np.array([waves.index(w) for w in df["wave"]]),
        size_factor=df["size_factor"].to_numpy(),
        haplotypes=HAPLOTYPES,
        waves=waves,
        mouse_ids=df["mouse_id"].to_list(),
        config=CONFIG,
    ):
        return pm.sample(
            SAMPLING["draws"],
            cores=args.cores,
            chains=SAMPLING["chains"],
            random_seed=SAMPLING["seed"],
            nuts_sampler="nutpie",
            quiet=True,
            target_accept=SAMPLING["target_accept"],
        )


results = {}
for pair in chunk.to_dicts():
    fit_id = pair["fit_id"]
    genes_of = {"1": pair["gene_1"], "2": pair["gene_2"]}
    try:
        df = pair_data(pair["gene_1"], pair["gene_2"])
    except Exception as e:
        print(f"{fit_id}: {e}")
        for gene in genes_of.values():
            results[f"{fit_id}__{gene}"] = GeneError(e)
        continue
    for own, other in [("2", "1"), ("1", "2")]:
        key = f"{fit_id}__{genes_of[own]}"
        try:
            start = time.time()
            print(f"Modelling {genes_of[own]} ~ own locus + {genes_of[other]} locus ({fit_id})", flush=True)
            idata = fit(df, own, other)
            idata.posterior.attrs.update(
                fit_id=fit_id,
                pair_type=pair["pair_type"],
                response_gene=genes_of[own],
                other_gene=genes_of[other],
                config=json.dumps(CONFIG),
                sampling=json.dumps(SAMPLING),
                runtime_s=time.time() - start,
            )
            results[key] = idata
        except Exception as e:
            print(f"{key}: {e}")
            results[key] = GeneError(e)

save_results(results, args.outfile)
