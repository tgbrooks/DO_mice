# Allele-specific expression and buffering in DO mice

A Snakemake pipeline that measures allele-specific expression (ASE) in Diversity
Outbred (DO) mice, using the mice's own array-based genotypes, and asks how much of
each gene's cis-acting genetic variation reaches its total expression (buffering) and
whether a gene's genetic variation is compensated by its paralogs.

The steps are:

1. Resolve a GEO series into a table of mice and SRA runs, and download the
   FASTQs from the SRA (`steps/download.smk`).
2. Download founder haplotype probabilities (`genoprobs`) from Dryad and convert
   them into per-gene diplotype calls (`steps/genotypes.smk`).
3. Build the 8 founders' transcriptomes from the Ensembl v116 strain assemblies
   (`steps/prepare_reference.smk`), align to them with bowtie and collapse the
   alignments into read classes with EMASE/GBRS (`gbrs compress`), then gather each
   gene's read-class counts over all mice (`steps/gbrs.smk`).
4. Model ASE (`ase_buffering/ase_model.py`), total expression
   (`ase_buffering/total_counts_model.py`) and buffering (`steps/analyze.smk`), and
   paralog compensation (`steps/paralogs.smk`). Simulations at the level of read
   classes check the models (`steps/simulate_classes.smk`).

One tissue is one GEO series. Because the tissues come from the same DO cohort,
genotypes are downloaded and converted once per mouse (under `geno/`) and reused
by every tissue that mouse appears in; RNA-seq results are per tissue (under
`results/{tissue}/`). The adipose series `GSE266549` is configured to start
with; add more tissues under `tissues:` in `config.yaml`.

## Setup

### Prerequisites

[Install `uv`](https://docs.astral.sh/uv/getting-started/installation/), and
have Apptainer available to build and run containers. Snakemake is run through
`uv run` and its Python dependencies are in `pyproject.toml`.

### Containers

Every rule runs inside an Apptainer image, so run Snakemake with
`--use-singularity` (see `run_pipeline.sh`). Build the three images into
`images/`:

```shell
mkdir -p images
# Disable FIPS mode
echo 0 > /tmp/fips_off
# GBRS, EMASE, bowtie, samtools (the Churchill lab's own image)
apptainer build --bind /tmp/fips_off:/proc/sys/crypto/fips_enabled images/gbrs.sif containers/gbrs.def
# R, for reading the genoprobs .RData file
apptainer build --bind /tmp/fips_off:/proc/sys/crypto/fips_enabled images/rgeno.sif containers/rgeno.def
# SRA Toolkit, for downloading the FASTQs
apptainer build --ignore-subuid --ignore-fakeroot-command --bind /tmp/fips_off:/proc/sys/crypto/fips_enabled images/sratools.sif containers/sratools.def
# For R in more general contexts with more libraries installed
apptainer build --bind /tmp/fips_off:/proc/sys/crypto/fips_enabled images/rgeneral.sif containers/rgeneral.def
# For Liftoff
apptainer build --bind /tmp/fips_off:/proc/sys/crypto/fips_enabled images/liftoff.sif containers/liftoff.def
```

Bind any paths the jobs need with `--singularity-args "-B /your/path"`.

### Reference files

The founder transcriptomes, bowtie index and annotation are built from Ensembl v116
(`steps/prepare_reference.smk`). One file comes from the GBRS supporting-files
bundle, [Zenodo 10.5281/zenodo.8289936](https://zenodo.org/records/8289936): the
genome grid (`gbrs: genome_grid:`), used for marker positions when converting the
genotypes. If it is already on disk, point `gbrs: data_dir:` in `config.yaml` at its
directory; otherwise `download_gbrs_genome_grid` fetches it from `gbrs: url:`.

### Sample tables

Each tissue needs `samples/{tissue}.tsv`, which maps mouse IDs to SRA runs.
Generate it with `scripts/setup_geo_samples.py`, which needs internet access
(run it before Snakemake, since cluster nodes are often offline):

```shell
uv run scripts/setup_geo_samples.py --tissue Adipose --geo GSE266549 --srp SRP505574
```

It downloads the GEO series' SOFT file, pulls the mouse ID (e.g. `DO021`) out of
each sample title with the `mouse_id_pattern` regex, then asks the ENA portal API
for each experiment's runs and library layout. The result has one row per run:

```
mouse_id  geo_sample  experiment  run       layout  sex  generation
DO021     GSM8244001  SRX24455001 SRR28921001 PAIRED  F    23
```

`sex` and `generation` are optional and not used by the pipeline. If GEO is
unreachable, pass `--srp SRP...` to work from the SRA study alone (mouse IDs are
then taken from the ENA sample titles). Mice whose ID cannot be found are
reported and skipped.

A mouse with several runs has several rows; its FASTQs are concatenated before
alignment. Single- and paired-end datasets are both handled, but one mouse's
runs must all have the same layout.

### Genotypes

`genotypes: url:` points at the Dryad file of founder haplotype probabilities.
It is an `.RData` file holding a `genoprobs` list with one 3-D array per
chromosome (mice x 8 founders x markers), mice labelled like `DO021` as in GEO.
The pipeline:

1. downloads it to `geno/genoprobs.RData`;
2. exports the selected mice as `geno/alleleprobs/{mouse}.tsv.gz` with
   `scripts/export_genoprobs.R` (base R only — the array margins are identified
   from the dimnames, so the mice/founders/markers order does not have to match);
3. converts each mouse to `geno/gbrs_genotypes/{mouse}.genotypes.tsv` with
   `scripts/genoprobs_to_gbrs.py` (in GBRS's `#Gene_ID<TAB>Diplotype` format), and
   combines all mice's calls into `processed/genotypes.parquet`.

The conversion places each gene by its coordinates in
`gbrs_ref/v116/reference.gtf.gz` (every gene in it is called) and calls it from the markers spanning it: the nearest marker on
each side plus any within it. Each marker's founder probabilities are converted
to dosages (summing to 2) and called homozygous when the top founder reaches
`hom_dosage_threshold` (1.5 by default) or heterozygous between the top two
founders otherwise; the gene gets the most common call. Its confidence (in
`geno/gbrs_genotypes/{mouse}.confidence.tsv` and the combined
`processed/genotypes.parquet`) is the mean, over those markers, of the fraction
of each marker's founder dosage that the call accounts for: 1 when all of them
are certain of the call, lower when they disagree or are uncertain themselves.
Marker positions come from the marker name when it encodes
one (`1_3000000`), from the GBRS genome grid when the names match it, or from a
map object in the `.RData` file; if none of those work the run stops with an
explanation rather than guessing. Genes on chromosomes with no genotype data
(typically Y and MT) are left out — the log says how many.

## Running

Limit how many mice are processed with `max_samples` in `config.yaml` (10 to
start with; set it to `null` for all of them). Mice are taken in sorted order
per tissue.

To also skip RNA-seq samples that have no genotype, generate the list of
genotyped mice first — it downloads the `.RData` file and writes
`geno/genotyped_mice.txt`, which sample selection reads on the next run:

```shell
uv run snakemake --profile <profile> genotyped_mice
```

Then run the pipeline (`-n` first for a dry run):

```shell
uv run snakemake --profile <profile> -j 20 -n
uv run snakemake --profile <profile> -j 20
```

or submit it with `./run_pipeline.sh`, which wraps the same command for LSF.

### Snakemake profile

A profile tells Snakemake how to submit jobs; put one in
`~/.config/snakemake/{name}/config.yaml` and pass it as `--profile {name}`. Rules
set their own `mem_mb`, `runtime`, and `threads`, which are passed on to the
scheduler. The settings this pipeline needs beyond the executor are:

```yaml
executor: slurm            # or lsf, or omit to run locally
default-resources:
  runtime: "4h"
  mem_mb: 8000
resources:
  sra_downloads: 3
use-singularity: true
latency-wait: 60
```

`sra_prefetch` consumes `sra_downloads=1`, so at most three runs download at
once. Extraction (`fasterq-dump`) is a separate rule with no such limit, because
it is slow but not a load on the SRA servers, and the prefetched `.sra` data is
`temp()` so it is deleted as soon as the FASTQs exist. Without a profile, pass
`--resources sra_downloads=3` on the command line.

### Outputs

Per mouse, under `processed/{tissue}/gbrs/`: `{mouse}.compressed.h5`, the read
classes and their counts. Per tissue:

- `processed/{tissue}/class_counts.parquet` — per gene, the read-class counts of
  all the tissue's mice (outliers excluded), which the models read.
- `processed/{tissue}/allele_unique_reads.parquet` — per gene and mouse, reads by
  allele-specificity, a summary for inspection (and the size factors).
- `results/{tissue}/buffering_full_results.parquet` — per gene, the ASE and total
  models' haplotype effects and the buffering estimate (`notebooks/buffering.py`).
- `results/{tissue}/paralog_results.parquet` — paralog compensation
  (`notebooks/paralogs.py`).

## Manuscript

`paper/` holds the manuscript (Quarto). The text (`paper/manuscript.qmd`) contains no
hand-typed results: numbers come from `{{< var ... >}}` (`paper/_variables.yml`),
figures and tables from files, all written by the scripts in `paper/scripts/` from
the pipeline's results, with the gene selection of `util/selection.py` and
`util/gene_qc.py` (thresholds in `config.yaml`: `gene_qc`, `analysis`). Build with

```shell
uv run snakemake --profile <profile> paper        # PDF (+ .tex) and docx
uv run snakemake --profile <profile> paper_docx   # docx only
```

into `paper/_output/`. This needs [Quarto](https://quarto.org) installed, and a LaTeX
distribution for the PDF (`quarto install tinytex`). To add a figure, write
`paper/scripts/{name}.py` (figure, table and numbers, as the existing ones) and add it
to `PAPER_FIGURE_SCRIPTS` in `steps/paper.smk`.

## Notes and caveats

- The Dryad genotype file, the Zenodo bundle, and GEO/SRA were not reachable from
  the environment this pipeline was written in, so the file-name and format
  assumptions above (genome grid, `genoprobs` layout, GEO sample titles) are
  taken from the GBRS documentation and the dataset description. They are all
  configurable, and the scripts check their inputs and fail with a specific
  message rather than silently producing wrong calls — but expect to adjust a
  file name or two on the first run.
- `bowtie` reports every best-stratum alignment (`-a --best --strata -v 3`), as
  EMASE requires; the BAMs are large, so they are marked `temp()` and removed once
  converted to EMASE format.
- Paired-end reads are aligned one end at a time and paired afterwards by
  `emase get-common-alignments`, which is how EMASE/GBRS handle pairing.
