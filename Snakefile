"""GBRS pipeline for Diversity Outbred (DO) mouse RNA-seq.

Downloads RNA-seq from the SRA (one GEO series per tissue, all from the same DO
cohort) and founder haplotype probabilities from Dryad, then runs GBRS
(Churchill lab) to quantify allele-specific expression against each mouse's own
diploid genome.

Run it from this directory:

    uv run snakemake --profile <profile> -j 20

See README.md for setup (containers, sample tables, GBRS reference files).
"""

configfile: "config.yaml"

# Sample tables, sample selection, and shared helpers:
include: "steps/common.smk"
# Raw data: SRA FASTQs and the GBRS reference bundle:
include: "steps/download.smk"
# Genotypes: genoprobs .RData -> per-gene diplotype calls:
include: "steps/genotypes.smk"
# GBRS: alignment, EMASE, quantification, (optional) genome reconstruction:
include: "steps/gbrs.smk"
# Our actual analysis and models
include: "steps/analyze.smk"
# Simulations to test our models
include: "steps/simulations.smk"
include: "steps/simulate_classes.smk"
# Read-level simulations to test our pipeline
include: "steps/simulate_reads.smk"
# Transcriptomes from liftoff and latest Ensembl (v116) strain-specific releases
include: "steps/prepare_reference.smk"
# Paralog compensation analysis
include: "steps/paralogs.smk"

# These are quick bookkeeping steps, not worth submitting as cluster jobs:
localrules: genotyped_mice, combine_tpm


def default_targets() -> list[str]:
    """Files built by `rule all`, for every tissue in the config `run` list."""
    targets = []
    for tissue in TISSUES:
        mice = MICE[tissue]
        if not mice:
            continue
        # Allele-specific expression against each mouse's own genome:
        #targets += expand(
        #    "processed/{tissue}/gbrs/{mouse}.diploid.genes.tpm", tissue=tissue, mouse=mice
        #)
        targets += [
            #f"results/{tissue}/buffering.txt",
            f"results/{tissue}/buffering_full_results.parquet",
            f"results/{tissue}/paralog_results.parquet",
            f"processed/{tissue}/class_counts.parquet",
            #f"processed/{tissue}/frag_dist.txt",
        ]
        targets += [f"processed/{tissue}/gbrs/{mouse}.compressed.h5" for mouse in mice]
        #targets += [f"processed/{tissue}/gbrs/{mouse}.bootstrap_quants.parquet" for mouse in mice]
        if GBRS["run_reconstruct"]:
            # GBRS's own genome reconstruction, to compare against the array
            # genotypes:
            targets += expand(
                "processed/{tissue}/gbrs/{mouse}.genome.pdf", tissue=tissue, mouse=mice
            )
            targets += expand(
                "processed/{tissue}/gbrs/{mouse}.interpolated.genoprobs.tsv",
                tissue=tissue,
                mouse=mice,
            )
    targets += [
            "processed/genotypes.parquet",
            "geno/kinship/1.txt",
            "processed/simulated_classes/gene_truths.parquet",
            "processed/simulated_classes/class_counts.parquet",
            "processed/simulated_classes/buffering_tests.txt",
            "processed/simulated_counts/report.txt",
            "processed/simulated_reads/source_counts_by_gene.txt",
            "processed/simulated_reads/allele_unique_reads.parquet",
            *[f"gbrs_ref/v116/{haplotype}.gff3.gz" for haplotype in HAP_LIST],
    ]
    targets += [f"processed/simulated_reads/gbrs/{haplotype}.compressed.h5"
                    for haplotype in HAP_LIST]
    return targets


rule all:
    """Default targets: allele-specific expression for the selected mice."""
    input:
        default_targets(),
