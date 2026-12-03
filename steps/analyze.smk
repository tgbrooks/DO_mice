"""
Rules relating to our analyses and models
"""
import pathlib

rule gene_annot:
    """ Simplified gene annotation for easy consumption """
    input:
        gtf = "gbrs_ref/v116/reference.gtf.gz",
    output:
        annot = 'processed/gene_annot.txt'
    resources:
        mem_mb = 6_000,
    run:
        import polars as pl
        import polars_bio as pb

        annot = pb.scan_gtf(input.gtf, attr_fields=["gene_id", "gene_name"]) \
            .filter(pl.col("type") == "gene") \
            .collect() \
            .select("gene_id", "gene_name", "chrom", 'start', 'end', 'strand') \
            .write_csv(output.annot, separator="\t")

rule compute_size_factors:
    """ Compute DESeq2 size factors for each library """
    input:
        counts = "processed/{tissue}/allele_unique_reads.parquet",
        effective_lengths = "processed/{tissue}/effective_lengths.by_gene.parquet",
    output:
        outfile = "processed/{tissue}/size_factors.txt",
        out_normfile = "processed/{tissue}/normalization_factors.txt",
    resources:
        mem_mb = 24_000
    container:
        "images/rgeneral.sif"
    shell:
        "Rscript scripts/compute_size_factors.R {input.counts} {input.effective_lengths} {output.outfile} {output.out_normfile}"

checkpoint chunk_chromosomes:
    """ Break each chromosome into chunks of genes (config: models: genes_per_chunk) """
    input:
        annot = "gbrs_ref/v116/reference.gtf.gz",
    output:
        outdir = directory('processed/{tissue_real}/chromosome_chunks')
    params:
        chromosomes = config['chromosomes'],
        genes_per_chunk = config['models']['genes_per_chunk'],
    run:
        import pathlib
        import polars as pl
        import polars_bio as pb
        outdir = pathlib.Path(output.outdir)
        outdir.mkdir(exist_ok=True)
        annot = pb.scan_gtf(input.annot, attr_fields=["gene_id"]).filter(pl.col('type') == 'gene').collect()
        for ((chrom,), chrom_data) in annot.group_by("chrom"):
            if chrom not in params.chromosomes:
                continue
            for i,chunk in enumerate(chrom_data.iter_slices(n_rows=params.genes_per_chunk)):
                chunk.select('gene_id').write_csv(outdir / f"{chrom}.{i}.genes.txt")

def get_all_model_chunk_results(dir):
    def inner(wildcards):
        tissue = wildcards.tissue
        if tissue == "simulated_classes":
            n_chunks = config['simulated_classes']['n_chunks']
            return [f"processed/{tissue}/{dir}/{chrom}.{chunk_num}.results.parquet"
                        for chrom in [1]
                        for chunk_num in range(1,n_chunks+1)
            ]

        chunkdir = pathlib.Path(checkpoints.chunk_chromosomes.get(tissue_real=wildcards.tissue).output.outdir)
        temp = []
        for file in chunkdir.glob("*.genes.txt"):
            chromosome, chunk_num, *_ = file.name.split(".")
            if chromosome == "X":
                continue
            temp.append(f"processed/{wildcards.tissue}/{dir}/{chromosome}.{chunk_num}.results.parquet")
        return temp
    return inner

def get_chunk_file(wildcards):
    if wildcards.tissue == "simulated_classes":
        return f"processed/{wildcards.tissue}/chromosome_chunks/{wildcards.chromosome}.{wildcards.chunk_num}.genes.txt"
    chunkdir = pathlib.Path(checkpoints.chunk_chromosomes.get(tissue_real=wildcards.tissue).output.outdir)
    return chunkdir / f"{wildcards.chromosome}.{wildcards.chunk_num}.genes.txt"

rule run_ase_model:
    """ Fit the ASE model (ase_buffering/ase_model.py); saves the samples """
    input:
        class_counts = "processed/{tissue}/class_counts.parquet",
        effective_lengths = "processed/{tissue}/effective_lengths.by_gene.parquet",
        genotypes = "processed/genotypes.parquet",
        gene_list = get_chunk_file
    output:
        "processed/{tissue}/buffering/{chromosome}.{chunk_num}.ase_model.nc"
    threads: 4
    resources:
        mem_mb=18_000
    shell:
        "python scripts/run_ase_model.py --tissue {wildcards.tissue} --class_counts {input.class_counts} --outfile {output} --gene_ids_file {input.gene_list}"

rule summarize_ase_model:
    """ Per-gene beta, cov_beta, QC values and convergence from the ASE samples """
    input:
        samples = "processed/{tissue}/buffering/{chromosome}.{chunk_num}.ase_model.nc",
        gene_list = get_chunk_file
    output:
        "processed/{tissue}/buffering/{chromosome}.{chunk_num}.ase_model.json"
    resources:
        mem_mb=16_000
    shell:
        "python scripts/summarize_ase_model.py --samples {input.samples} --gene_ids_file {input.gene_list} --outfile {output}"

rule run_total_model:
    """ Compute model of total counts """
    input:
        class_counts = "processed/{tissue}/class_counts.parquet",
        size_factors = "processed/{tissue}/size_factors.txt",
        phenotypes = "phenotypes.csv.gz",
        effective_lengths = "processed/{tissue}/effective_lengths.by_gene.parquet",
        gene_list = get_chunk_file,
    output:
        "processed/{tissue}/buffering/{chromosome}.{chunk_num}.total_model.nc",
    threads: 4
    resources:
        mem_mb=18_000
    shell:
        "python scripts/run_total_model.py --tissue {wildcards.tissue} --class_counts {input.class_counts} --outfile {output} --gene_ids_file {input.gene_list}"


rule run_buffering_model:
    """ Combine ASE and total models to model buffering"""
    input:
        class_counts = "processed/{tissue}/class_counts.parquet",
        effective_lengths = "processed/{tissue}/effective_lengths.by_gene.parquet",
        ase = "processed/{tissue}/buffering/{chromosome}.{chunk_num}.ase_model.json",
        total = "processed/{tissue}/buffering/{chromosome}.{chunk_num}.total_model.nc",
        gene_list = get_chunk_file,
    output:
        outfile = "processed/{tissue}/buffering/{chromosome}.{chunk_num}.results.parquet"
    resources:
        mem_mb = 18_000,
    shell:
        "python scripts/run_buffering_model.py --tissue {wildcards.tissue} --class_counts {input.class_counts} --outfile {output} --gene_ids_file {input.gene_list} --ase {input.ase} --total {input.total}"

rule collect_buffering_results:
    input:
        results = get_all_model_chunk_results("buffering"),
    output:
        results = "results/{tissue}/buffering_full_results.parquet"
    resources:
        mem_mb = 18_000
    run:
        import polars as pl
        data = pl.DataFrame([x for infile in input.results for x in pl.read_parquet(infile).to_dicts()])
        data.write_parquet(output.results)


rule gene_qc:
    """ Genes whose allele-specific reads can be trusted (util/gene_qc.py) """
    input:
        sim_reads = "processed/simulated_reads/allele_unique_reads.parquet",
        sim_source_counts = "processed/simulated_reads/source_counts_by_gene.txt",
        allele_unique = "processed/{tissue_real}/allele_unique_reads.parquet",
    output:
        "results/{tissue_real}/gene_qc.parquet"
    resources:
        mem_mb = 16_000,
    shell:
        "python scripts/gene_qc.py --tissue {wildcards.tissue_real} --sim_reads {input.sim_reads}"
        " --sim_source_counts {input.sim_source_counts} --allele_unique {input.allele_unique}"
        " --outfile {output}"


rule compute_coverage:
    input:
        R1 = "processed/{tissue}/gbrs/{sample_id}.R1.bam",
        R2 = "processed/{tissue}/gbrs/{sample_id}.R2.bam",
        emase = "processed/{tissue}/gbrs/{sample_id}.compressed.h5",
    output:
        out = "processed/{tissue}/cov/{sample_id}.cov.parquet",
    threads: 8
    resources:
        mem_mb = 48_000,
    shell:
        "python scripts/compute_coverage.py --R1 {input.R1} --R2 {input.R2} --emase {input.emase} --out {output}"

rule salmon:
    """ Run salmon on the 8x founders transcriptome reference - to get effective lengths of transcripts """
    input:
        R1 = "processed/{tissue}/fastq/{mouse}_R1.fastq.gz",
        R2 = "processed/{tissue}/fastq/{mouse}_R2.fastq.gz",
        index = "gbrs_ref/v116/salmon_all_haps/",
    output:
        outdir = directory("processed/{tissue}/salmon/{mouse}"),
    threads: 6
    resources:
        mem_mb = 6000,
        runtime = '3h',
    container:
        "docker://combinelab/salmon:2.8.0"
    shell:
        """ salmon quant --index {input.index} -1 {input.R1} -2 {input.R2} --output {output.outdir} -p {threads} --seqBias --gcBias --posBias """

rule gather_effective_lengths:
    input:
        data_dirs = lambda w: expand("processed/{{tissue_real}}/salmon/{mouse}", mouse=MICE[w.tissue_real]),
        index = "gbrs_ref/v116/salmon_all_haps/",
        geno = "processed/genotypes.parquet",
        gtf = "gbrs_ref/v116/reference.gtf.gz",
    output:
        "processed/{tissue_real}/effective_lengths.parquet",
        "processed/{tissue_real}/effective_lengths.by_gene.parquet",
    resources:
        mem_mb=24_000
    script:
        "../scripts/gather_effective_lengths.py"
