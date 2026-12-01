"""Downloading raw data: RNA-seq FASTQs from the SRA and the reference files (Ensembl genomes and annotation, the GBRS genome grid).

Prefetching is kept separate from `fasterq-dump` on purpose: the download is
rate-limited by the custom `sra_downloads` resource (a small pool, set in the
Snakemake profile), while the much slower extraction step is not limited and can
run on as many cores as the scheduler gives it. The prefetched `.sra` data is
`temp()`, so it is deleted as soon as its FASTQs exist.
"""


rule sra_prefetch:
    """Download one SRA run. Consumes a slot of the `sra_downloads` pool."""
    output:
        temp(directory("sra/{run}")),
    resources:
        mem_mb = 4000,
        runtime = '8h',
        # Custom resource limiting concurrent SRA downloads. Set the pool size
        # in the Snakemake profile (`resources: sra_downloads: 3`) or with
        # `--resources sra_downloads=N`.
        sra_downloads = 1,
    container:
        "images/sratools.sif"
    shell:
        """
        rm -rf {output}
        mkdir -p {output}
        prefetch {wildcards.run} --output-directory {output} --max-size u
        """


rule fasterq_dump_paired:
    """Extract a prefetched paired-end run into gzipped R1/R2 FASTQs."""
    input:
        sra = "sra/{run}",
    output:
        r1 = "fastq/{run}_1.fastq.gz",
        r2 = "fastq/{run}_2.fastq.gz",
    threads: 6
    resources:
        mem_mb = 8000,
        runtime = '8h',
    container:
        "images/sratools.sif"
    shell:
        """
        fasterq-dump {input.sra}/{wildcards.run} \
            --split-3 \
            --threads {threads} \
            --outdir {input.sra}
        gzip -c {input.sra}/{wildcards.run}_1.fastq > {output.r1}
        gzip -c {input.sra}/{wildcards.run}_2.fastq > {output.r2}
        """


rule fasterq_dump_single:
    """Extract a prefetched single-end run into one gzipped FASTQ."""
    input:
        sra = "sra/{run}",
    output:
        "fastq/{run}.fastq.gz",
    threads: 6
    resources:
        mem_mb = 8000,
        runtime = '8h',
    container:
        "images/sratools.sif"
    shell:
        """
        fasterq-dump {input.sra}/{wildcards.run} \
            --split-3 \
            --threads {threads} \
            --outdir {input.sra}
        gzip -c {input.sra}/{wildcards.run}.fastq > {output}
        """


def mouse_run_fastqs(wildcards, end: str) -> list[str]:
    """Per-run FASTQ files that make up one mouse's reads for a given end."""
    runs = MOUSE_RUNS[(wildcards.tissue_real, wildcards.mouse)]
    suffix = {"R1": "_1", "R2": "_2", "SE": ""}[end]
    return [f"fastq/{run}{suffix}.fastq.gz" for run in runs]


rule merge_fastq_paired:
    """Concatenate all of a mouse's paired-end runs into one R1/R2 pair.

    A mouse can have more than one sequencing run; the runs are pooled here and
    aligned as one sample.
    """
    input:
        r1 = lambda w: mouse_run_fastqs(w, "R1"),
        r2 = lambda w: mouse_run_fastqs(w, "R2"),
    output:
        r1 = temp("processed/{tissue_real}/fastq/{mouse}_R1.fastq.gz"),
        r2 = temp("processed/{tissue_real}/fastq/{mouse}_R2.fastq.gz"),
    resources:
        runtime = '4h',
    shell:
        """
        cat {input.r1} > {output.r1}
        cat {input.r2} > {output.r2}
        """


rule merge_fastq_single:
    """Concatenate all of a mouse's single-end runs into one FASTQ."""
    input:
        lambda w: mouse_run_fastqs(w, "SE"),
    output:
        temp("processed/{tissue_real}/fastq/{mouse}_SE.fastq.gz"),
    resources:
        runtime = '4h',
    shell:
        "cat {input} > {output}"


rule download_gbrs_genome_grid:
    """The genome grid of the GBRS supporting-files bundle (Zenodo 10.5281/zenodo.8289936),
    for marker positions in scripts/genoprobs_to_gbrs.py. If the file is already on
    disk, point `gbrs: data_dir:` at it and this rule never runs."""
    output:
        gbrs_file("genome_grid"),
    params:
        url = GBRS["url"],
        name = GBRS["genome_grid"],
    resources:
        runtime = '1h',
    shell:
        """
        curl -L --fail --retry 3 -o {output} "{params.url}/files/{params.name}"
        """

def ensembl_genome_url(wildcards):
    ensembl = config['ensembl_haplotypes'][wildcards.haplotype]
    ensembl_full = config['ensembl_haplotypes_full'][wildcards.haplotype]
    if wildcards.haplotype == "B":
        filetype = "dna.primary_assembly.fa.gz"
    else:
        filetype = "dna.toplevel.fa.gz"
    return f"https://ftp.ensembl.org/pub/release-116/fasta/{ensembl}/dna/{ensembl_full}.{filetype}"

rule download_genome:
    output:
        "gbrs_ref/v116/{haplotype}.dna.fa.gz"
    params:
        fasta_file = lambda w: ensembl_genome_url(w)
    shell:
        "wget -O {output} {params.fasta_file}"

rule download_reference_gff3:
    output:
        "gbrs_ref/v116/B.gff3.gz"
    shell:
        "wget -O {output} https://ftp.ensembl.org/pub/release-116/gff3/mus_musculus/Mus_musculus.GRCm39.116.gff3.gz"

rule download_reference_gtf:
    output:
        "gbrs_ref/v116/B.gtf.gz"
    shell:
        "wget -O {output} https://ftp.ensembl.org/pub/release-116/gtf/mus_musculus/Mus_musculus.GRCm39.116.gtf.gz"
