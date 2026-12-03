"""Allele-specific expression and buffering in Diversity Outbred (DO) mice.

Downloads RNA-seq from the SRA (one GEO series per tissue, all from the same DO
cohort) and founder haplotype probabilities from Dryad, aligns each mouse's reads to
the 8 founders' transcriptomes (bowtie + EMASE/GBRS read classes), and models
allele-specific expression, total expression, buffering and paralog compensation.

Run it from this directory:

    uv run snakemake --profile <profile> -j 20

See README.md for setup (containers, sample tables, reference files).
"""

configfile: "config.yaml"

# Sample tables, sample selection, and shared helpers:
include: "steps/common.smk"
# Raw data: SRA FASTQs, Ensembl genomes and annotation, the GBRS genome grid:
include: "steps/download.smk"
# Genotypes: genoprobs .RData -> per-gene diplotype calls:
include: "steps/genotypes.smk"
# Alignment and read classes (bowtie, EMASE/GBRS), read-class counts:
include: "steps/gbrs.smk"
# Our actual analysis and models
include: "steps/analyze.smk"
# Class-level simulations to test our models
include: "steps/simulate_classes.smk"
# Read-level simulations to test our pipeline
include: "steps/simulate_reads.smk"
# Transcriptomes from liftoff and latest Ensembl (v116) strain-specific releases
include: "steps/prepare_reference.smk"
# Paralog compensation analysis
include: "steps/paralogs.smk"
# The manuscript (snakemake paper)
include: "steps/paper.smk"

# These are quick bookkeeping steps, not worth submitting as cluster jobs:
localrules: genotyped_mice


def default_targets() -> list[str]:
    """Files built by `rule all`, for every tissue in the config `run` list."""
    targets = []
    for tissue in TISSUES:
        if not MICE[tissue]:
            continue
        targets += [
            f"results/{tissue}/buffering_full_results.parquet",
            f"results/{tissue}/paralog_results.parquet",
            f"processed/{tissue}/class_counts.parquet",
        ]
        targets += [f"processed/{tissue}/gbrs/{mouse}.compressed.h5" for mouse in MICE[tissue]]
    targets += [
        "processed/genotypes.parquet",
        "geno/kinship/1.txt",
        "processed/simulated_classes/gene_truths.parquet",
        "processed/simulated_classes/class_counts.parquet",
        "processed/simulated_classes/buffering_tests.txt",
        "processed/simulated_reads/source_counts_by_gene.txt",
        "processed/simulated_reads/allele_unique_reads.parquet",
        *[f"gbrs_ref/v116/{haplotype}.gff3.gz" for haplotype in HAP_LIST],
    ]
    targets += [
        f"processed/simulated_reads/gbrs/{haplotype}.compressed.h5"
        for haplotype in HAP_LIST
    ]
    return targets


rule all:
    """Default targets: buffering and paralog results for the selected mice."""
    input:
        default_targets(),
