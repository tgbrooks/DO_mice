"""
Gene QC for the buffering analysis: genes whose allele-specific reads can be trusted.
The same filters as the gene QC sections of notebooks/buffering.py (good_genes ...
good_genes5), with the thresholds in config.yaml (gene_qc).

From the read-level simulation (processed/simulated_reads/: perfect reads from each
founder haplotype's transcripts, aligned and counted as if from each diplotype that
contains the haplotype; homozygous diplotypes are left out):
  1. no_leaks         reads of one haplotype are never counted as unique to the other,
                      nor as incompatible with the diplotype (gene-level multimapping)
  2. totals_agree     total reads of the gene differ between diplotypes by at most
                      max_total_read_discrepancy
  3. unique_balanced  the unique-read yield of haplotype A in AB and of B in BA differ
                      by a ratio of at most max_unique_reads_ratio (all pairs)
  4. no_overmapping   reads assigned to the gene over reads simulated from it: the
                      smallest over the haplotypes is below max_overmapping_ratio
From the tissue's real data (processed/{tissue}/allele_unique_reads.parquet):
  5. few_incompatible at most max_incompatible_mice mice (outliers excluded) have more
                      than incompatible_read_frac of their reads of the gene
                      incompatible with their diplotype

Each filter is applied to the genes passing the previous ones (`passes_k` columns);
`passes` = all five.
"""

import polars as pl


def simulation_qc(sim_reads: pl.DataFrame, sim_source_counts: pl.DataFrame, params: dict) -> pl.DataFrame:
    """
    sim_reads: processed/simulated_reads/allele_unique_reads.parquet
    sim_source_counts: processed/simulated_reads/source_counts_by_gene.txt (gene_id,
        haplotype, num_reads)
    Returns gene_id, passes_1 .. passes_4 for every gene of sim_reads.
    """
    # homozygous diplotypes carry no allelic information
    sim = sim_reads.filter(pl.col("source_haplotype") != pl.col("other_haplotype"))
    genes = sim.select("gene_id").unique()
    expressed = sim.filter(pl.col("total_reads") > 0)

    # 1. leaks
    leaks = expressed.group_by("gene_id").agg(
        any_problems=(pl.col("haplotype_2_unique") > 0).any()
        | (pl.col("diplotype_incompat_reads") > 0).any()
    )
    good1 = leaks.filter(~pl.col("any_problems")).select("gene_id")

    # 2. totals agree across diplotypes
    totals = (
        expressed.join(good1, "gene_id")
        .group_by("gene_id")
        .agg(spread=pl.col("total_reads").max() - pl.col("total_reads").min())
    )
    good2 = totals.filter(pl.col("spread") <= params["max_total_read_discrepancy"]).select("gene_id")

    # 3. unique-read yields balanced: A in AB vs B in BA, worst over pairs
    s2 = sim.join(good2, "gene_id")
    ab = s2.select(
        "gene_id",
        h1="source_haplotype",
        h2="other_haplotype",
        unique_1="haplotype_1_unique",
        unique_2="haplotype_2_unique",
    ).filter(pl.col("h1") < pl.col("h2"))
    ba = s2.select(
        "gene_id",
        h1="other_haplotype",
        h2="source_haplotype",
        unique_other="haplotype_1_unique",
    )
    ratios = (
        ab.join(ba, ["gene_id", "h1", "h2"])
        .with_columns(
            au_ratio=pl.when((pl.col("unique_1") == 0) & (pl.col("unique_2") == 0))
            .then(pl.lit(1.0))
            .otherwise(pl.col("unique_1") / pl.col("unique_other"))
        )
        .group_by("gene_id")
        .agg(au_ratio=pl.col("au_ratio").log().abs().max().exp())
    )
    good3 = ratios.filter(pl.col("au_ratio") < params["max_unique_reads_ratio"]).select("gene_id")

    # 4. over-mapping from other genes
    over = (
        sim.join(good3, "gene_id")
        .join(
            sim_source_counts.select("gene_id", source_haplotype="haplotype", expected_reads="num_reads"),
            ["gene_id", "source_haplotype"],
        )
        .group_by("gene_id")
        .agg(ratio=(pl.col("total_reads") / pl.col("expected_reads")).min())
    )
    good4 = over.filter(pl.col("ratio") < params["max_overmapping_ratio"]).select("gene_id")

    return genes.with_columns(
        passes_1=pl.col("gene_id").is_in(good1["gene_id"].implode()),
        passes_2=pl.col("gene_id").is_in(good2["gene_id"].implode()),
        passes_3=pl.col("gene_id").is_in(good3["gene_id"].implode()),
        passes_4=pl.col("gene_id").is_in(good4["gene_id"].implode()),
    )


def incompatibility_qc(allele_unique: pl.DataFrame, outlier_ids: list[str], params: dict) -> pl.DataFrame:
    """gene_id, num_incompat (mice with too many incompatible reads), ok_incompat."""
    return (
        allele_unique.filter(~pl.col("mouse_id").is_in(outlier_ids))
        .group_by("gene_id")
        .agg(
            num_incompat=(
                (pl.col("diplotype_incompat_reads") / pl.col("total_reads")).fill_nan(0)
                > params["incompatible_read_frac"]
            ).sum()
        )
        .with_columns(ok_incompat=pl.col("num_incompat") <= params["max_incompatible_mice"])
    )


def gene_qc(sim_reads, sim_source_counts, allele_unique, outlier_ids, params) -> pl.DataFrame:
    """gene_id, passes_1 .. passes_5, num_incompat, passes (all five)."""
    out = simulation_qc(sim_reads, sim_source_counts, params).join(
        incompatibility_qc(allele_unique, outlier_ids, params), "gene_id", how="left"
    )
    return out.with_columns(
        passes_5=pl.col("passes_4") & pl.col("ok_incompat").fill_null(False),
    ).with_columns(passes=pl.col("passes_5")).drop("ok_incompat")
