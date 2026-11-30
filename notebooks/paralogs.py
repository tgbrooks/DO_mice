import marimo

__generated_with = "0.23.15"
app = marimo.App(width="medium")


@app.cell
def _():
    import pathlib

    import marimo as mo
    import lets_plot as lp
    import numpy as np
    import polars as pl
    import yaml
    from scipy import stats

    from util.netcdf import load_result

    return load_result, lp, mo, np, pathlib, pl, stats, yaml


@app.cell
def _(lp, yaml):
    config = yaml.load(open("config.yaml"), Loader=yaml.Loader)
    HAPLOTYPES = config["haplotypes"].split(",")
    HAPLOTYPE_COLORS = lp.scale_color_brewer(palette="Dark2").palette(len(HAPLOTYPES))
    return HAPLOTYPES, HAPLOTYPE_COLORS, config


@app.cell
def _(config, mo):
    tissue_selector = mo.ui.dropdown(config["run"], value=config["run"][0], label="Tissue")
    tissue_selector
    return (tissue_selector,)


@app.cell
def _(tissue_selector):
    TISSUE = tissue_selector.value
    return (TISSUE,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Paralog compensation

    For ordered paralog pairs (A = locus gene, B = response gene) on different autosomes, a negative binomial model of B's **unique reads** (reads compatible with no other gene):

    $$
    \log \mu_j = \text{intercept} + \log(\text{size factor}_j) + \text{sex} + \text{DO wave}
    + \log\left(e^{b_{h_1}} + e^{b_{h_2}}\right) + \tfrac{1}{2}\left(\theta_{a_1} + \theta_{a_2}\right)
    $$

    with $h_1 h_2$ B's diplotype and $a_1 a_2$ A's. $b$ are B's own (cis) effects, a nuisance term; $\theta$ is the effect of **A's locus on B**. It is compared with A's genetic effects on A itself, $\beta_A$ (total-counts model), by $\theta = \kappa \beta_A$ (Deming-type regression). $\kappa$ is the elasticity of B with respect to A: $\kappa < 0$ means B goes down when A goes up (compensation), $\kappa = 0$ no relation.

    Null pairs are random gene pairs, matched in expression to A and B, on different autosomes and not paralogs, analysed in exactly the same way: their $\kappa$ distribution is what to compare the paralogs' against.
    """)
    return


@app.cell
def _(pl):
    gene_annot = pl.read_csv(
        "processed/gene_annot.txt", separator="\t", schema_overrides={"chrom": pl.String}
    )
    return (gene_annot,)


@app.cell
def _(TISSUE, pl):
    paralog_results_all = pl.read_parquet(f"results/{TISSUE}/paralog_results.parquet")
    return (paralog_results_all,)


@app.cell
def _(gene_annot, paralog_results_all, pl):
    _c = pl.col("compensation")
    paralog_results = (
        paralog_results_all.filter(
            pl.col("error") == "none", pl.col("compensation_error") == "none"
        )
        .select(
            "pair_id", "pair_type", "gene_a", "gene_b", "identity", "family_size",
            "homology_type",
            kappa=_c.struct.field("kappa"),
            kappa_lo=_c.struct.field("kappa_lo"),
            kappa_hi=_c.struct.field("kappa_hi"),
            kappa_bounded=_c.struct.field("kappa_bounded"),
            kappa0_p=_c.struct.field("kappa0_p"),
            p_gof=_c.struct.field("p_gof"),
            theta_p=pl.col("theta_test").struct.field("p"),
            beta_a_chi2=pl.col("beta_a_test").struct.field("chi2"),
            beta_a_p=pl.col("beta_a_test").struct.field("p"),
            n_mice=pl.col("diagnostics").struct.field("n_mice"),
            n_divergences=pl.col("diagnostics").struct.field("n_divergences"),
            max_rhat_theta=pl.col("diagnostics").struct.field("theta").struct.field("max_rhat"),
        )
        .join(gene_annot.select(gene_a="gene_id", gene_name_a="gene_name", chrom_a="chrom"), "gene_a", how="left")
        .join(gene_annot.select(gene_b="gene_id", gene_name_b="gene_name", chrom_b="chrom"), "gene_b", how="left")
        .with_columns(
            converged=(pl.col("n_divergences") <= 10) & (pl.col("max_rhat_theta") < 1.01),
            # kappa is only informative when A's own genetic effects are clear
            informative=pl.col("beta_a_p") < 1e-6,
        )
    )
    paralog_results
    return (paralog_results,)


@app.cell(hide_code=True)
def _(TISSUE, mo, paralog_results_all, pathlib, pl):
    _report = pathlib.Path(f"processed/{TISSUE}/paralogs/pairs/report.txt")
    _errors = paralog_results_all.filter(
        (pl.col("error") != "none") | (pl.col("compensation_error").fill_null("none") != "none")
    )
    mo.vstack([
        mo.md("## Pair selection\nPairs left after each filter (`processed/{tissue}/paralogs/pairs/report.txt`):"),
        mo.md(f"```\n{_report.read_text() if _report.exists() else 'report.txt not found'}\n```"),
        f"{_errors.height} of {paralog_results_all.height} pairs failed or have no compensation estimate:",
        _errors.with_columns(
            reason=pl.when(pl.col("error") != "none").then("error").otherwise("compensation_error").str.slice(0, 80)
        ).group_by(pl.col("reason")).len().sort("len", descending=True),
    ])
    return


@app.cell(hide_code=True)
def _(lp, mo, paralog_results, pl, stats):
    _inf = paralog_results.filter("converged", "informative")
    _summary = (
        paralog_results.group_by("pair_type")
        .agg(
            n_pairs=pl.len(),
            n_converged=pl.col("converged").sum(),
            n_informative=(pl.col("converged") & pl.col("informative")).sum(),
        )
        .join(
            _inf.group_by("pair_type").agg(
                median_kappa=pl.col("kappa").median(),
                frac_kappa_negative=(pl.col("kappa") < 0).mean(),
                frac_kappa0_p_lt_0_05=(pl.col("kappa0_p") < 0.05).mean(),
                frac_neg_and_significant=((pl.col("kappa") < 0) & (pl.col("kappa0_p") < 0.05)).mean(),
                frac_theta_p_lt_0_05=(pl.col("theta_p") < 0.05).mean(),
            ),
            "pair_type",
            how="left",
        )
        .sort("pair_type", descending=True)
    )
    _k_par = _inf.filter(pair_type="paralog")["kappa"].to_numpy()
    _k_null = _inf.filter(pair_type="null")["kappa"].to_numpy()
    _mw = stats.mannwhitneyu(_k_par, _k_null) if len(_k_par) and len(_k_null) else None
    mo.vstack([
        mo.md("## Summary\n*Informative*: A's own genetic effects are clear ($p < 10^{-6}$), so $\\kappa$ is estimable. *Converged*: at most 10 divergences and $\\hat R(\\theta) < 1.01$."),
        _summary,
        f"Paralog vs null kappa (informative pairs), Mann-Whitney p = {_mw.pvalue:.3g}" if _mw else "",
        lp.ggplot(_inf, lp.aes("kappa", fill="pair_type"))
        + lp.geom_density(alpha=0.4)
        + lp.geom_vline(xintercept=0, linetype=2, color="black")
        + lp.labs(x="kappa (elasticity of B w.r.t. A)", title="Informative pairs")
        + lp.ggsize(700, 350),
    ])
    return


@app.cell(hide_code=True)
def _(lp, mo, np, paralog_results, pl):
    _conv = paralog_results.filter("converged")
    # QQ of the kappa = 0 test, within each pair type
    _qq = pl.concat([
        _d.sort("kappa0_p").with_columns(
            observed=-pl.col("kappa0_p").log10(),
            expected=-pl.Series(np.log10((np.arange(_d.height) + 0.5) / _d.height)),
        )
        for _, _d in _conv.group_by("pair_type")
    ])
    # Both directions of each paralog pair
    _both = (
        _conv.filter(pair_type="paralog")
        .select("gene_a", "gene_b", "gene_name_a", "gene_name_b", kappa_ab="kappa", informative_ab="informative")
        .join(
            _conv.filter(pair_type="paralog").select(gene_a="gene_b", gene_b="gene_a", kappa_ba="kappa", informative_ba="informative"),
            ["gene_a", "gene_b"],
        )
        .filter(pl.col("gene_a") < pl.col("gene_b"))
    )
    mo.vstack([
        mo.md("### Tests and consistency"),
        lp.gggrid([
            lp.ggplot(_qq, lp.aes("expected", "observed", color="pair_type"))
            + lp.geom_point(alpha=0.6, tooltips=lp.layer_tooltips(["pair_id", "gene_name_a", "gene_name_b", "kappa"]))
            + lp.geom_abline(slope=1, intercept=0, linetype=2, color="black")
            + lp.labs(x="-log10(expected p)", y="-log10(p), kappa = 0", title="QQ: test of kappa = 0"),
            lp.ggplot(_conv.with_columns(log_beta_a_chi2=pl.col("beta_a_chi2").log10()),
                      lp.aes("log_beta_a_chi2", "kappa", color="pair_type"))
            + lp.geom_point(alpha=0.5, tooltips=lp.layer_tooltips(["pair_id", "gene_name_a", "gene_name_b", "kappa0_p"]))
            + lp.geom_hline(yintercept=0, linetype=2, color="black")
            + lp.labs(x="log10 chi2 of A's own effects (strength)", y="kappa", title="kappa vs strength of A's effects"),
        ]) + lp.ggsize(1000, 400),
        lp.gggrid([
            lp.ggplot(_both, lp.aes("kappa_ab", "kappa_ba"))
            + lp.geom_point(alpha=0.6, tooltips=lp.layer_tooltips(["gene_name_a", "gene_name_b", "informative_ab", "informative_ba"]))
            + lp.geom_hline(yintercept=0, linetype=2, color="black") + lp.geom_vline(xintercept=0, linetype=2, color="black")
            + lp.labs(x="kappa, A -> B", y="kappa, B -> A", title="Paralog pairs: both directions"),
            lp.ggplot(_conv.filter(pair_type="paralog"), lp.aes("identity", "kappa", color="informative"))
            + lp.geom_point(alpha=0.6, tooltips=lp.layer_tooltips(["gene_name_a", "gene_name_b", "family_size"]))
            + lp.geom_hline(yintercept=0, linetype=2, color="black")
            + lp.labs(x="% identity", y="kappa", title="Paralog pairs: kappa vs identity"),
        ]) + lp.ggsize(1000, 400),
        mo.md("Most significant informative pairs:"),
        paralog_results.filter("converged", "informative").sort("kappa0_p").head(30).select(
            "gene_name_a", "gene_name_b", "pair_type", "kappa", "kappa_lo", "kappa_hi", "kappa0_p",
            "theta_p", "beta_a_p", "p_gof", "identity", "chrom_a", "chrom_b",
        ),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Single pair
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    only_informative = mo.ui.checkbox(value=True, label="only informative, converged pairs")
    only_informative
    return (only_informative,)


@app.cell(hide_code=True)
def _(mo, only_informative, paralog_results, pl):
    _res = paralog_results.filter("converged", "informative") if only_informative.value else paralog_results
    _opts = _res.sort("kappa0_p").select(
        "pair_id",
        label=pl.format(
            "{} → {} ({}) | kappa {} | p {}",
            pl.col("gene_name_a").fill_null(pl.col("gene_a")),
            pl.col("gene_name_b").fill_null(pl.col("gene_b")),
            "pair_type",
            pl.col("kappa").round(2),
            pl.col("kappa0_p").round_sig_figs(2),
        ),
    )
    pair_selector = mo.ui.dropdown(
        dict(zip(_opts["label"], _opts["pair_id"])),
        value=_opts["label"][0] if _opts.height else None,
        searchable=True,
        label="Pair (A → B)",
    )
    pair_selector
    return (pair_selector,)


@app.cell
def _(mo, pair_selector, paralog_results_all, pl):
    mo.stop(pair_selector.value is None, "Select a pair")
    pair = paralog_results_all.filter(pair_id=pair_selector.value).to_dicts()[0]
    # The other direction (B -> A), if it was fitted
    _rev = paralog_results_all.filter(
        pl.col("pair_type") == pair["pair_type"],
        pl.col("gene_a") == pair["gene_b"],
        pl.col("gene_b") == pair["gene_a"],
    ).to_dicts()
    reverse_pair = _rev[0] if _rev else None
    return pair, reverse_pair


@app.cell(hide_code=True)
def _(gene_annot, mo, pair, reverse_pair):
    _names = dict(zip(gene_annot["gene_id"], gene_annot["gene_name"]))
    _chrom = dict(zip(gene_annot["gene_id"], gene_annot["chrom"]))

    def _line(p):
        c = p.get("compensation") or {}
        if p["error"] != "none":
            return f"error: {p['error']}"
        if not c:
            return f"no kappa: {p.get('compensation_error')}"
        return (
            f"kappa = {c['kappa']:.2f} ({c['kappa_lo']:.2f} to {c['kappa_hi']:.2f})"
            f"{'' if c['kappa_bounded'] else ' [interval reaches the grid edge]'}, "
            f"p(kappa = 0) = {c['kappa0_p']:.2g}, p(theta = 0) = {p['theta_test']['p']:.2g}, "
            f"p(beta_A = 0) = {p['beta_a_test']['p']:.2g}, goodness of fit p = {c['p_gof']:.2g}"
        )

    _a, _b = pair["gene_a"], pair["gene_b"]
    _d = pair.get("diagnostics") or {}
    mo.md(
        f"""
    **A** = {_names.get(_a, _a)} ({_a}, chr{_chrom.get(_a)}) → **B** = {_names.get(_b, _b)} ({_b}, chr{_chrom.get(_b)}), {pair['pair_type']} pair{f", {pair['identity']:.0f}% identity, family of {pair['family_size']}" if pair['pair_type'] == 'paralog' else f", matched to {_names.get(pair['matched_a'], pair['matched_a'])} → {_names.get(pair['matched_b'], pair['matched_b'])}"}

    - **A → B:** {_line(pair)}
    - **B → A:** {_line(reverse_pair) if reverse_pair else 'not fitted'}
    - {_d.get('n_mice')} mice; {_d.get('n_divergences')} divergences; max R-hat(theta) {(_d.get('theta') or {}).get('max_rhat', float('nan')):.3f}
    """
    )
    return


@app.cell
def _(TISSUE, pathlib, pl):
    # Which chunk's samples file holds each pair
    pair_chunk = {}
    for _f in pathlib.Path(f"processed/{TISSUE}/paralogs/pairs/chunks").glob("*.tsv"):
        for _pid in pl.read_csv(_f, separator="\t")["pair_id"]:
            pair_chunk[_pid] = int(_f.stem)
    return (pair_chunk,)


@app.cell
def _(TISSUE, load_result, np, pair, pair_chunk, pl):
    def _():
        # The pair's posterior samples, including the data the model saw
        _nc = f"processed/{TISSUE}/paralogs/fits/{pair_chunk[pair['pair_id']]}.nc"
        idata, err = load_result(_nc, pair["pair_id"])
        if err is not None:
            raise ValueError(err["error"])
        post = idata.posterior.to_dataset()
        obs = idata.observed_data.to_dataset()
        means = {v: post[v].mean(("chain", "draw")).values for v in post.data_vars}
        means["waves"] = [str(w) for w in post["beta_wave"]["waves"].values]
        return (
            pl.DataFrame({"mouse_id": [str(m) for m in obs["y"]["mice"].values], "y": obs["y"].values.astype(np.int64)}),
            means,
        )

    model_data, model_means = _()
    return model_data, model_means


@app.cell
def _(HAPLOTYPES, TISSUE, model_data, model_means, np, pair, pl):
    def _():
        hap = {h: i for i, h in enumerate(HAPLOTYPES)}
        geno = (
            pl.read_parquet("processed/genotypes.parquet")
            .filter(pl.col("gene_id").is_in([pair["gene_a"], pair["gene_b"]]))
            .select("gene_id", "mouse_id", "genotype")
        )
        # A's reads: all reads (what the total model of beta_A uses) and unique reads
        cc = (
            pl.scan_parquet(f"processed/{TISSUE}/class_counts.parquet")
            .filter(pl.col("gene_id") == pair["gene_a"])
            .select("mouse_ids", "count", "unique_count")
            .collect()
            .to_dicts()[0]
        )
        a_reads = pl.DataFrame({
            "mouse_id": [str(m) for m in cc["mouse_ids"]],
            "a_total": np.sum(np.asarray(cc["count"]), axis=0),
            "a_unique": np.sum(np.asarray(cc["unique_count"]), axis=0),
        })
        df = (
            model_data
            .join(geno.filter(gene_id=pair["gene_a"]).select("mouse_id", diplotype_a="genotype"), "mouse_id")
            .join(geno.filter(gene_id=pair["gene_b"]).select("mouse_id", diplotype_b="genotype"), "mouse_id")
            .join(
                pl.read_csv("phenotypes.csv.gz").select(mouse_id="mouse.id", sex="sex", wave=pl.col("DOwave").cast(str)),
                "mouse_id",
            )
            .join(pl.read_csv(f"processed/{TISSUE}/size_factors.txt", separator="\t"), "mouse_id")
            .join(a_reads, "mouse_id", how="left")
        )
        m = model_means
        a1 = np.array([hap[d[0]] for d in df["diplotype_a"]]); a2 = np.array([hap[d[1]] for d in df["diplotype_a"]])
        b1 = np.array([hap[d[0]] for d in df["diplotype_b"]]); b2 = np.array([hap[d[1]] for d in df["diplotype_b"]])
        wave = np.array([m["waves"].index(w) for w in df["wave"]])
        # Fitted terms of log mu (posterior means), as in the model
        a_effect = (m["theta"][a1] + m["theta"][a2]) / 2
        cis_b = np.logaddexp(m["beta_b"][b1], m["beta_b"][b2])
        covariates = m["beta_male"] * (df["sex"] == "M").to_numpy() + m["beta_wave"][wave]
        log_y = np.log((df["y"].to_numpy() + 0.5) / df["size_factor"].to_numpy())
        beta_a = np.asarray(pair.get("beta_a") or [np.nan] * len(HAPLOTYPES))
        a_own = np.logaddexp(beta_a[a1], beta_a[a2]) - np.log(2)
        log_a = np.log((df["a_total"].to_numpy() + 0.5) / df["size_factor"].to_numpy())
        return df.with_columns(
            fitted_a_effect=a_effect,
            fitted_cis_b=cis_b,
            # B's unique reads with everything but A's locus taken out: theta's part
            resid_for_a=log_y - m["intercept"] - cis_b - covariates,
            # ... with everything but B's own locus taken out: b's part
            resid_for_b=log_y - m["intercept"] - a_effect - covariates,
            log_b=log_y,
            # A's own expression (all reads) and the total model's prediction, both centered
            log_a=log_a - np.nanmean(log_a),
            fitted_a_own=a_own - np.nanmean(a_own),
        )

    pair_mice = _()
    pair_mice
    return (pair_mice,)


@app.cell(hide_code=True)
def _(lp, mo, pair, pair_mice, pl):
    def _():
        max_per_group = 15
        # x: A's diplotype, ordered by A's own genetic effect (total model)
        order = (
            pair_mice.group_by("diplotype_a")
            .agg(pl.col("fitted_a_own").first(), pl.col("fitted_a_effect").first(), n=pl.len())
        )
        x = lp.as_discrete("diplotype_a", order_by="fitted_a_own", order=1)
        # keep the plot readable: at most max_per_group random mice per diplotype
        pts = pair_mice.filter(
            pl.int_range(pl.len()).shuffle(seed=0).over("diplotype_a") < max_per_group
        )
        top = (
            lp.ggplot(pts, lp.aes(x, "log_a"))
            + lp.geom_jitter(width=0.25, height=0, alpha=0.5, tooltips=lp.layer_tooltips(["mouse_id", "diplotype_a", "a_total"]))
            + lp.geom_crossbar(lp.aes(x, y="fitted_a_own", ymin="fitted_a_own", ymax="fitted_a_own"), data=order, color="red", inherit_aes=False)
            + lp.labs(x="", y="log A reads (centered)", title=f"A's locus → A ({pair['gene_a']}): all reads; red = total model (beta_A)")
        )
        bottom = (
            lp.ggplot(pts, lp.aes(x, "resid_for_a"))
            + lp.geom_jitter(width=0.25, height=0, alpha=0.5, tooltips=lp.layer_tooltips(["mouse_id", "diplotype_a", "diplotype_b", "y"]))
            + lp.geom_crossbar(lp.aes(x, y="fitted_a_effect", ymin="fitted_a_effect", ymax="fitted_a_effect"), data=order, color="red", inherit_aes=False)
            + lp.labs(x="A diplotype (ordered by A's own effect)", y="partial residual, log B",
                      title=f"A's locus → B ({pair['gene_b']}): unique reads with B's locus and covariates removed; red = theta")
        )
        return lp.gggrid([top, bottom], ncol=1) + lp.ggsize(1100, 750)

    mo.vstack([
        mo.md(
            "Per-mouse data of the model, against **A's diplotype** (ordered by A's own fitted effect, so A's expression rises left to right). "
            "Top: A's expression, all of A's reads per size factor, which is what $\\beta_A$ is estimated from (the total model also adjusts for covariates and effective lengths, so the red marks are approximate here). "
            "Bottom: B's unique reads, the model's response, as $\\log((y+0.5)/\\text{size factor})$ minus the fitted intercept, B's own-locus term, sex and wave: what is left for A's locus, with red = $(\\theta_{a_1} + \\theta_{a_2})/2$. "
            "Compensation shows as the bottom panel falling where the top rises. At most 15 random mice per diplotype are drawn."
        ),
        _(),
    ])
    return


@app.cell(hide_code=True)
def _(lp, mo, pair, pair_mice, pl):
    def _():
        order = pair_mice.group_by("diplotype_b").agg(pl.col("fitted_cis_b").first())
        x = lp.as_discrete("diplotype_b", order_by="fitted_cis_b", order=1)
        return (
            lp.ggplot(pair_mice, lp.aes(x, "resid_for_b"))
            + lp.geom_jitter(width=0.25, height=0, alpha=0.4, tooltips=lp.layer_tooltips(["mouse_id", "diplotype_b", "y"]))
            + lp.geom_crossbar(lp.aes(x, y="fitted_cis_b", ymin="fitted_cis_b", ymax="fitted_cis_b"), data=order, color="red", inherit_aes=False)
            + lp.labs(x="B diplotype", y="partial residual, log B",
                      title=f"B's own locus → B ({pair['gene_b']}): unique reads with A's locus and covariates removed; red = log(e^b1 + e^b2)")
            + lp.ggsize(1100, 380)
        )

    mo.vstack([mo.md("B's own (cis) effects, the model's nuisance term, for reference:"), _()])
    return


@app.cell(hide_code=True)
def _(HAPLOTYPES, HAPLOTYPE_COLORS, lp, mo, np, pair, pl):
    def _():
        c = pair.get("compensation")
        if not c or pair.get("beta_a") is None:
            return [mo.md(f"No compensation estimate: {pair.get('compensation_error') or pair.get('error')}")]
        se = lambda cov: np.sqrt(np.clip(np.diag(np.asarray(cov)), 0, None))  # noqa: E731
        df = pl.DataFrame({
            "hap": HAPLOTYPES,
            "beta_a": pair["beta_a"], "beta_a_se": se(pair["cov_beta_a"]),
            "theta": pair["theta"], "theta_se": se(pair["cov_theta"]),
            "beta_b": pair["beta_b"], "beta_b_se": se(pair["cov_beta_b"]),
        }).with_columns(
            x_min=pl.col("beta_a") - 1.96 * pl.col("beta_a_se"), x_max=pl.col("beta_a") + 1.96 * pl.col("beta_a_se"),
            y_min=pl.col("theta") - 1.96 * pl.col("theta_se"), y_max=pl.col("theta") + 1.96 * pl.col("theta_se"),
        )
        lim = float(np.nanmax(np.abs(df.select("x_min", "x_max", "y_min", "y_max").to_numpy()))) * 1.05
        lines = pl.DataFrame({
            "slope": [c["kappa"], c["kappa_lo"], c["kappa_hi"], -1.0],
            "intercept": [0.0] * 4,
            "line": ["kappa", "kappa interval", "kappa interval", "full compensation (kappa = -1)"],
        })
        scatter = (
            lp.ggplot(df, lp.aes("beta_a", "theta", color="hap"))
            + lp.geom_errorbar(lp.aes(xmin="x_min", xmax="x_max"))
            + lp.geom_errorbar(lp.aes(ymin="y_min", ymax="y_max"))
            + lp.geom_point(size=4, tooltips=lp.layer_tooltips(["hap", "beta_a", "theta"]))
            + lp.geom_abline(lp.aes(slope="slope", intercept="intercept", linetype="line"), data=lines, inherit_aes=False)
            + lp.scale_linetype_manual(values={"kappa": "solid", "kappa interval": "dashed", "full compensation (kappa = -1)": "dotted"})
            + lp.geom_hline(yintercept=0, color="grey") + lp.geom_vline(xintercept=0, color="grey")
            + lp.scale_color_manual(values=HAPLOTYPE_COLORS, breaks=HAPLOTYPES)
            + lp.coord_fixed() + lp.xlim(-lim, lim) + lp.ylim(-lim, lim)
            + lp.labs(x="beta_A: A's locus → A (total model)", y="theta: A's locus → B",
                      title=f"kappa = {c['kappa']:.2f} ({c['kappa_lo']:.2f} to {c['kappa_hi']:.2f})",
                      color="haplotype", linetype="")
            + lp.ggsize(750, 600)
        )
        long = pl.concat([
            df.select("hap", effect=pl.lit(name), estimate=name, lo=pl.col(name) - 1.96 * pl.col(f"{name}_se"),
                      hi=pl.col(name) + 1.96 * pl.col(f"{name}_se"))
            for name in ["beta_a", "theta", "beta_b"]
        ])
        bars = (
            lp.ggplot(long, lp.aes("hap", "estimate", color="hap"))
            + lp.geom_pointrange(lp.aes(ymin="lo", ymax="hi"))
            + lp.facet_grid(x="effect", x_order=0)
            + lp.geom_hline(yintercept=0, color="grey")
            + lp.scale_color_manual(values=HAPLOTYPE_COLORS, breaks=HAPLOTYPES)
            + lp.guides(color="none")
            + lp.labs(x="haplotype", y="effect (log scale, sums to zero)",
                      title="beta_a: A's locus → A;  theta: A's locus → B;  beta_b: B's locus → B (nuisance)")
            + lp.ggsize(1100, 380)
        )
        return [scatter, bars]

    mo.vstack([
        mo.md("Haplotype effects, with 95% intervals. The fit $\\theta = \\kappa \\beta_A$ accounts for the covariance between haplotypes' estimates, so the line need not pass through the points; its intercept is 0. Dotted: what full compensation ($\\kappa = -1$) would look like."),
        *_(),
    ])
    return


if __name__ == "__main__":
    app.run()
