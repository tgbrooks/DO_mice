SIM_REF_TISSUE = config["simulated_classes"]["reference_tissue"]
SIM_MOUSE_IDS = [mouse for mouse in MICE[SIM_REF_TISSUE] if mouse not in config['outlier_ids'][SIM_REF_TISSUE]]
MICE['simulated_classes'] = SIM_MOUSE_IDS
rule simulate_classes:
    """ Create compressed.h5 class-level read counts for samples """
    input:
        gene_ids = "resources/simulated_gene_ids.txt",
        sf = f"processed/{SIM_REF_TISSUE}/size_factors.txt",
        eff_len = f"processed/{SIM_REF_TISSUE}/effective_lengths.by_gene.parquet",
        class_counts = f"processed/{SIM_REF_TISSUE}/class_counts.parquet",
        genotypes = "processed/genotypes.parquet",
        pheontypes = "phenotypes.csv.gz",
        buffering_results = f"results/{SIM_REF_TISSUE}/buffering_full_results.parquet",
    output:
        "processed/simulated_classes/gene_truths.parquet",
        "processed/simulated_classes/sample_truths.parquet",
        expand("processed/simulated_classes/gbrs/{mouse_id}.compressed.h5", mouse_id = SIM_MOUSE_IDS),
    params:
        outdir ="processed/simulated_classes/",
    resources:
            mem_mb = 24_000,
    shell:
        f"python scripts/simulate_classes.py --tissue {SIM_REF_TISSUE} --gene_id_file {{input.gene_ids}} --outdir {{params.outdir}}"

rule combine_allele_unique_reads_simulated_classes:
    input:
        allele_unique = lambda w: expand("processed/simulated_classes/gbrs_allele_unique_reads/{mouse_id}.allele_unique_reads.parquet",
            mouse_id = SIM_MOUSE_IDS,
        ),
    output:
        allele_unique = "processed/simulated_classes/allele_unique_reads.parquet"
    script:
        "../scripts/combine_allele_unique_reads.py"

rule copy_from_ref:
    """ Make duplicates of some files from the reference tissue """
    input:
        f"processed/{SIM_REF_TISSUE}/size_factors.txt",
        f"processed/{SIM_REF_TISSUE}/effective_lengths.by_gene.parquet",
    output:
        "processed/simulated_classes/size_factors.txt",
        "processed/simulated_classes/effective_lengths.by_gene.parquet",
    run:
        import pathlib
        for (infile, outfile) in zip(input, output):
            data = pathlib.Path(infile).read_bytes()
            pathlib.Path(outfile).write_bytes(data)

n_chunks = config['simulated_classes']['n_chunks']
rule chunk_simulated_classes:
    input: gene_ids="resources/simulated_gene_ids.txt"
    output: chunk="processed/simulated_classes/chromosome_chunks/1.{i}.genes.txt"
    run:
        ids = [x.strip() for x in open(input.gene_ids).read().strip().splitlines()]
        i = int(wildcards.i)
        out_ids = ids[i - 1::n_chunks]  # chunks are numbered 1..n_chunks
        import polars as pl
        pl.DataFrame({"gene_id": out_ids}).write_csv(output.chunk)

# ------------------------------------------------------------------------------
# ASE model on the simulated data (the pipeline's own run, steps/analyze.smk): beta
# calibration against the truth, convergence and recovery of sigma_u / sigma_gamma.
# Run with:  snakemake ase_sim_tests
# ------------------------------------------------------------------------------
rule ase_sim_tests:
    input:
        ase = expand(
            "processed/simulated_classes/buffering/1.{chunk_num}.ase_model_joint.json",
            chunk_num = range(1, n_chunks + 1),
        ),
        gene_truths = "processed/simulated_classes/gene_truths.parquet",
    output:
        "processed/simulated_classes/ase_tests.txt"
    shell:
        "python scripts/summarize_ase_sim.py --truths {input.gene_truths} --outfile {output} {input.ase}"

# ------------------------------------------------------------------------------
# End-to-end check of the buffering pipeline (joint ASE model + total model +
# Deming regression) on the simulated data: lambda estimates and tests vs the truth.
# Run with:  snakemake sim_buffering_tests
# ------------------------------------------------------------------------------
rule sim_buffering_tests:
    input:
        results = "results/simulated_classes/buffering_full_results.parquet",
        truths = "processed/simulated_classes/gene_truths.parquet",
    output:
        "processed/simulated_classes/buffering_tests.txt"
    shell:
        "python scripts/summarize_buffering_sim.py --results {input.results}"
        " --truths {input.truths} --outfile {output}"
