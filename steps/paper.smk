"""
The manuscript (paper/). Figure scripts in paper/scripts/ turn the pipeline's results
into figures, tables and the numbers quoted in the text; Quarto assembles them.

Run with:  snakemake paper          (PDF, with the .tex, and docx)
           snakemake paper_docx     (docx only: no LaTeX needed)
Quarto must be installed (https://quarto.org); for PDF also a LaTeX distribution
(quarto install tinytex).
"""

PAPER_FIGURE_SCRIPTS = {
    "buffering": lambda w: [
        *expand("results/{tissue}/buffering_full_results.parquet", tissue=TISSUES),
        *expand("results/{tissue}/gene_qc.parquet", tissue=TISSUES),
    ],
    "paralogs": lambda w: expand("results/{tissue}/paralog_results.parquet", tissue=TISSUES),
}


rule paper_figure:
    """One figure script: its figure, table and numbers"""
    input:
        results = lambda w: PAPER_FIGURE_SCRIPTS[w.name](w),
        script = "paper/scripts/{name}.py",
        common = "paper/scripts/_common.py",
        config = "config.yaml",
    output:
        figure = multiext("paper/figures/{name}", ".pdf", ".png"),
        table = "paper/tables/{name}.md",
        numbers = "paper/numbers/{name}.yml",
    wildcard_constraints:
        name = "|".join(PAPER_FIGURE_SCRIPTS),
    resources:
        mem_mb = 16_000,
    shell:
        "python {input.script} --outdir paper"


rule paper_variables:
    """The numbers of all figure scripts, for {{< var ... >}} in the text"""
    input:
        numbers = expand("paper/numbers/{name}.yml", name=PAPER_FIGURE_SCRIPTS),
        script = "paper/scripts/variables.py",
    output:
        "paper/_variables.yml"
    shell:
        "python {input.script} --outdir paper {input.numbers}"


PAPER_INPUTS = [
    "paper/manuscript.qmd",
    "paper/_quarto.yml",
    "paper/references.bib",
    "paper/_variables.yml",
    *expand("paper/figures/{name}.{ext}", name=PAPER_FIGURE_SCRIPTS, ext=["pdf", "png"]),
    *expand("paper/tables/{name}.md", name=PAPER_FIGURE_SCRIPTS),
]


rule paper_docx:
    input:
        PAPER_INPUTS,
    output:
        "paper/_output/manuscript.docx"
    shell:
        "cd paper && quarto render manuscript.qmd --to docx"


rule paper_pdf:
    input:
        PAPER_INPUTS,
    output:
        "paper/_output/manuscript.pdf"
    shell:
        "cd paper && quarto render manuscript.qmd --to pdf"


rule paper:
    input:
        "paper/_output/manuscript.pdf",
        "paper/_output/manuscript.docx",
