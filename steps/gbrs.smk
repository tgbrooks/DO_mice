"""Alignment and read classes, with the GBRS/EMASE tools
(https://github.com/churchill-lab/gbrs):

    bowtie -> emase bam2emase -> [emase get-common-alignments] -> gbrs compress

giving, per mouse, compressed.h5: the read classes (sets of transcript x haplotype
alignments) and how many reads fall in each. Reads are aligned one end at a time, as
EMASE requires: bowtie reports all alignments to the 8-way pooled transcriptome, and
the pairing is applied afterwards on the EMASE matrices by
`emase get-common-alignments`.

From those:
    allele_unique_reads.parquet   per gene and mouse, reads by allele-specificity (a
                                  summary for inspection, and for the size factors)
    class_counts.parquet          per gene, the read-class counts of all the tissue's
                                  mice (outliers excluded), which the models use
"""

def end_fastq(wildcards) -> str:
    """The merged FASTQ for one end of one mouse."""
    return f"processed/{wildcards.tissue}/fastq/{wildcards.mouse}_{wildcards.end}.fastq.gz"


rule bowtie_align:
    """Align one FASTQ end to the pooled 8-way transcriptome, reporting all hits.

    `-a --best --strata -v 3` is the GBRS alignment recipe: every best-stratum
    alignment is kept so that EMASE can apportion reads across founders.
    """
    input:
        fastq = end_fastq,
        # Use our custom-made index
        index = multiext("gbrs_ref/v116/bowtie_index/all_haps", ".1.ebwt", ".2.ebwt", ".3.ebwt", ".4.ebwt", ".rev.1.ebwt", ".rev.2.ebwt"),
    output:
        bam = temp("processed/{tissue}/gbrs/{mouse}.{end}.bam"),
    params:
        index = "gbrs_ref/v116/bowtie_index/all_haps",
        log = "processed/{tissue}/gbrs/{mouse}.{end}.bowtie.log",
    threads: int(GBRS["align_threads"])
    resources:
        mem_mb = 16000,
        runtime = '24h',
    container:
        "images/gbrs.sif"
    shell:
        """
        zcat {input.fastq} \
            | bowtie -p {threads} -q -a --best --strata --sam -v 3 {params.index} - \
                2> {params.log} \
            | samtools view -bS - > {output.bam}
        """


rule bam2emase:
    """Convert one end's alignments into an EMASE incidence matrix."""
    input:
        bam = "processed/{tissue}/gbrs/{mouse}.{end}.bam",
        info = "gbrs_ref/v116/emase.fullTranscripts.info",
    output:
        h5 = temp("processed/{tissue}/gbrs/{mouse}.{end}.h5"),
    params:
        haplotypes = HAPLOTYPES,
    resources:
        mem_mb = 32000,
        runtime = '12h',
    container:
        "images/gbrs.sif"
    shell:
        """
        emase bam2emase \
            -i {input.bam} \
            -m {input.info} \
            -h {params.haplotypes} \
            -o {output.h5}
        """


rule emase_common_alignments:
    """Keep only reads whose two ends agree, for paired-end samples."""
    input:
        r1 = "processed/{tissue}/gbrs/{mouse}.R1.h5",
        r2 = "processed/{tissue}/gbrs/{mouse}.R2.h5",
    output:
        h5 = temp("processed/{tissue}/gbrs/{mouse}.merged.h5"),
    resources:
        mem_mb = lambda wildcards, attempt: 64000+(24000*attempt),
        runtime = '12h',
    container:
        "images/gbrs.sif"
    shell:
        """
        emase get-common-alignments \
            -i {input.r1} \
            -i {input.r2} \
            -o {output.h5}
        """


def emase_h5(wildcards) -> str:
    """The EMASE file to compress (gbrs_compress): the paired intersection, or the
    single end."""
    tissue = wildcards.aligned_tissue
    if is_paired(tissue, wildcards.mouse):
        return f"processed/{tissue}/gbrs/{wildcards.mouse}.merged.h5"
    return f"processed/{tissue}/gbrs/{wildcards.mouse}.SE.h5"


rule gbrs_compress:
    """Collapse reads with identical alignment patterns."""
    input:
        emase_h5,
    output:
        h5 = "processed/{aligned_tissue}/gbrs/{mouse}.compressed.h5",
    resources:
        mem_mb = lambda wildcards, attempt: 20000 + 12000*attempt,
        runtime = '12h',
    container:
        "images/gbrs.sif"
    shell:
        "gbrs compress -i {input} -o {output.h5}"


rule get_allele_unique_reads:
    """ Count how many reads distinguish allele-specificity in each gene """
    input:
        h5 = "processed/{tissue}/gbrs/{mouse}.compressed.h5",
        genotypes = "geno/gbrs_genotypes/{mouse}.genotypes.tsv",
        gtf = "gbrs_ref/v116/reference.gtf.gz",
    output:
        gene_unique = "processed/{tissue}/gbrs_allele_unique_reads/{mouse}.allele_unique_reads.parquet",
    script:
        "../scripts/get_allele_unique_reads.py"

rule combine_allele_unique_reads:
    input:
        allele_unique = lambda w: expand("processed/{tissue}/gbrs_allele_unique_reads/{mouse_id}.allele_unique_reads.parquet",
            mouse_id = MICE[w.tissue_real],
            tissue = w.tissue_real,
        ),
    output:
        allele_unique = "processed/{tissue_real}/allele_unique_reads.parquet"
    script:
        "../scripts/combine_allele_unique_reads.py"

rule gather_class_counts:
    """ Combine the non-outlier mice's compressed.h5 files into unified compat and count matrices """
    input:
        h5 = lambda w: expand(
            "processed/{tissue}/gbrs/{mouse}.compressed.h5",
            tissue = w.tissue,
            mouse = [m for m in MICE[w.tissue] if m not in config['outlier_ids'].get(w.tissue, [])],
        ),
        gtf = "gbrs_ref/v116/reference.gtf.gz",
    output:
        "processed/{tissue}/class_counts.parquet"
    resources:
        mem_mb = 64_000
    shell:
        "python scripts/gather_class_counts.py --gtf {input.gtf} --outfile {output} {input.h5}"
