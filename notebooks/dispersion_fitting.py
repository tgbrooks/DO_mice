import marimo

__generated_with = "0.23.15"
app = marimo.App(width="medium")

with app.setup:
    import numpy as np
    import polars as pl
    import yaml

    from util.compat_classes import load_class_counts
    from ase_buffering.gene_data import DEFAULTS, estimate_class_alpha, prepare_gene_data

    TISSUE = "Adipose"


@app.cell
def _():
    config = yaml.load(open("config.yaml"), Loader=yaml.Loader)
    HAPLOTYPES = config["haplotypes"].split(",")
    MIN_GENOTYPE_CONFIDENCE = config["models"]["min_genotype_confidence"]
    return HAPLOTYPES, MIN_GENOTYPE_CONFIDENCE


@app.cell
def _():
    import marimo as mo
    import lets_plot as lp

    return lp, mo


@app.cell
def _():
    effective_lengths = pl.read_parquet(
        f"processed/{TISSUE}/effective_lengths.by_gene.parquet"
    )
    genotypes = pl.read_parquet("processed/genotypes.parquet").select(
        "gene_id",
        "mouse_id",
        "genotype_confidence",
        diplotype="genotype",
    )
    return effective_lengths, genotypes


@app.cell
def _(HAPLOTYPES, gene_ids):
    # The tissue's mice (outliers excluded) and their reads' classes, as the ASE model uses
    class_counts = load_class_counts(
        f"processed/{TISSUE}/class_counts.parquet", gene_ids, HAPLOTYPES
    )
    return (class_counts,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Dispersion fitting

    Dispersion is given by $\alpha$ parameter such that: $var = \mu + \mu^2/\alpha$ (note: inverse of dispersion parameter used in some situations like DESeq2).
    We fit $\alpha$ as a function of $p$, the proportion of reads coming from a given class, by IRLS (`estimate_class_alpha` in `ase_buffering/gene_data.py`); the ASE model takes the fitted $\alpha$ as fixed.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        "Settings of the fit (`DEFAULTS` in `ase_buffering/gene_data.py`):\n\n"
        + "\n".join(f"- `{k}`: {v}" for k, v in DEFAULTS.items() if k.startswith(("alpha_", "q_hat")))
    )
    return


@app.cell
def _(HAPLOTYPES, alpha_fit_df, lp, mo):
    mo.vstack([
        r"Per-diplotype variances of $p$, plotted against $p$. Fit trend line in magneta shows the variance predicted by the fit value of $\alpha$. Dashed black line shows the multinomial/Poisson-like variance baseline.",
        (
            lp.ggplot(
                alpha_fit_df.with_columns(
                    is_hom = pl.col("diplotype").is_in([f'{hap}{hap}' for hap in HAPLOTYPES]).cast(str).cast(pl.Enum(["false", "true"])),
                ).sample(fraction=1.0),# shuffle
                lp.aes("prop", "var", color="is_hom")
            )
            + lp.facet_wrap("gene_id", ncol=5)
            + lp.geom_point(lp.aes(alpha="in_fit"), tooltips=lp.layer_tooltips(["class_num", "n_samples", "diplotype", "q_hat_close"]))
            + lp.scale_x_log10 ()
            + lp.scale_y_continuous(trans="log10")
            + lp.labs(y="variance (of class proportions)")
            + lp.geom_line(lp.aes("prop", "fit_var"), data=alpha_fit_df.select("prop", "fit_var").drop_nulls(), color="magenta")
            #+ lp.geom_smooth(lp.aes("prop", "var"), inherit_aes=False, method="lm", deg=4, color="green")
            + lp.geom_line(lp.aes("prop", "poisson_var"), color="black", linetype="dashed")
        ),
    ])
    return


@app.cell
def _(alpha_fit_by_sample_df, lp, mo):
    mo.vstack([
        "Per-sample fit values of alpha.",
        (
            lp.ggplot(alpha_fit_by_sample_df.sample(10_000), lp.aes("prop", "alpha"))
            + lp.facet_wrap("gene_id")
            + lp.geom_point()
            + lp.labs(y="alpha (dispersion parameter)")
            + lp.scale_x_log10()
            + lp.scale_y_continuous(trans="log10")
        )
    ])
    return


@app.cell
def _(HAPLOTYPES, gene_ids, get_gene_data_cached):
    def fit_alphas(gene_id):
        gene_data = get_gene_data_cached(gene_id)
        alpha_fit, class_variance_df = estimate_class_alpha(gene_data)

        T = gene_data.counts.sum(axis=1).mean()
        p = pl.col("log_prop").exp()
        # Sum of p^2/alpha for just the classes other than this one
        other_term = (p**2 / pl.col("fit_alpha")).sum().over(["hap1", "hap2"])  - p**2 / pl.col("fit_alpha")
    
        _df = class_variance_df.with_columns(
            gene_id = pl.lit(gene_id),
            diplotype = np.array(HAPLOTYPES)[class_variance_df['hap1']] + np.array(HAPLOTYPES)[class_variance_df['hap2']],
            prop = p,
            poisson_var = pl.col("mean_inv_T") * p * (1-p),
            in_fit = pl.col("q_hat_close").cast(str).cast(pl.Enum(['false', 'true'])),
            # variance of x is mu + mu^2 / alpha,
            # variance of p is p(1-p)/T + p^2 [ (1-p^2)/alpha + sum_{k}p_k^2/alpha_k]
            # where k ranges over the other classes. Since p depends upon saple and class, this is hard to plot.
            # We plug in the mean T and average of the sum_{k} p_k^2/alpha_k term over all 
            fit_var = p*(1-p)/T + p**2 * ( (1-p)**2/pl.col("fit_alpha") + other_term),
            other_term = other_term,
        )

        _df_by_mouse = pl.DataFrame({
            "gene_id": gene_id,
            "mouse_id": gene_data.ids, 
            "alpha": alpha_fit,
            "total": gene_data.counts.sum(axis=1),
        }).join(pl.DataFrame({
            "mouse_id": gene_data.ids,
            "prop": (gene_data.q_hat[gene_data.hap1] + gene_data.q_hat[gene_data.hap2])/2,
        }), how="inner", on="mouse_id").explode(["prop", "alpha"], empty_as_null=False).with_columns(
            poisson_var = pl.col("prop")  / pl.col("total")
        )
        return [_df, _df_by_mouse]
    _dfs = []
    for _gene_id in gene_ids:
        try:
            _dfs.append(fit_alphas(_gene_id))
        except Exception as e:
            print(f"Skipping {_gene_id} due to error: {e}")
            continue

    alpha_fit_df = pl.concat([a for a,b in _dfs])
    alpha_fit_by_sample_df = pl.concat([b for a,b in _dfs])
    return alpha_fit_by_sample_df, alpha_fit_df


@app.cell
def _():
    gene_ids = [x.strip() for x in """
    ENSMUSG00000030738
    ENSMUSG00000041037
    ENSMUSG00000008575
    ENSMUSG00000021255
    ENSMUSG00000038539
    ENSMUSG00000025417
    ENSMUSG00000039457
    ENSMUSG00000046727
    ENSMUSG00000066235
    ENSMUSG00000037933
    ENSMUSG00000040811
    ENSMUSG00000024816
    ENSMUSG00000033111
    ENSMUSG00000121808
    ENSMUSG00000039891
    ENSMUSG00000001323
    ENSMUSG00000051934
    ENSMUSG00000051747
    ENSMUSG00000018286
    ENSMUSG00000038146
    ENSMUSG00000037185
    ENSMUSG00000032366
    ENSMUSG00000039419
    ENSMUSG00000009905
    """.strip().splitlines()]
    return (gene_ids,)


@app.cell
def _(MIN_GENOTYPE_CONFIDENCE, class_counts, effective_lengths, genotypes, mo):
    @mo.cache
    def get_gene_data_cached(gene_id):
        return prepare_gene_data(
            gene_id,
            class_counts[gene_id],
            genotypes,
            effective_lengths.filter(gene_id=gene_id).select(
                "mouse_id", "haplotype", "effective_length"
            ),
            config=dict(min_genotype_confidence=MIN_GENOTYPE_CONFIDENCE),
        )

    return (get_gene_data_cached,)


if __name__ == "__main__":
    app.run()
