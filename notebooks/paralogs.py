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

    For paralog pairs on different autosomes, each gene's **unique reads** (reads compatible with no other gene) are modelled by a negative binomial regression on its own locus and on the other gene's locus. With B as the response:

    $$
    \log \mu_j = \text{intercept} + \log(\text{size factor}_j) + \text{sex} + \text{DO wave}
    + \log\left(e^{b_{h_1}} + e^{b_{h_2}}\right) + \tfrac{1}{2}\left(\theta_{a_1} + \theta_{a_2}\right)
    $$

    with $h_1 h_2$ B's diplotype and $a_1 a_2$ A's. The own locus is allelic (the two alleles' transcripts add up); the other locus is a free additive term, so it can take any shape. Each pair is fitted twice, once with each gene as the response, on the same mice, which gives both directions. For **A → B**, $\theta$ (from B's fit) is the effect of A's locus on B. A's own effect comes from A's fit. Both use unique reads, so reads A shares with B cannot make A's own effect mirror its effect on B.

    If B responds to A's expression with elasticity $\kappa$, A's locus adds $\kappa \log(e^{b_{a_1}} + e^{b_{a_2}})$ to $\log \mu_B$ ($b$ of A's fit), which is not of $\theta$'s additive form. So A's own effect is put on $\theta$'s scale first: $\beta_A$ is the additive projection of A's fitted own-locus term, the $z$ of the least-squares fit $\log(e^{b_{a_1}} + e^{b_{a_2}}) \approx \tfrac{1}{2}(z_{a_1} + z_{a_2})$ + B's locus + covariates over the pair's mice (`z_cis`). Projection is linear, so under the hypothesis $\theta = \kappa \beta_A$ exactly, whatever the shape of A's own effects ($\beta_A \approx b$ when effects are small; they differ when an allele's effect is large). They are compared by $\theta = \kappa \beta_A$ (Deming-type regression): $\kappa$ is the elasticity of B with respect to A, $\kappa < 0$ means B goes down when A goes up (compensation), $\kappa = 0$ no relation. The goodness of fit tests whether one $\kappa$ explains all of $\theta$: a significant $\theta$ that is not proportional to $\beta_A$ is not compensation.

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
    _fb = pl.col("fit_b").struct.field("diagnostics")  # B's fit: theta
    _fa = pl.col("fit_a").struct.field("diagnostics")  # A's fit: beta_A
    paralog_results = (
        paralog_results_all.filter(pl.col("error") == "none")
        .select(
            "pair_id", "fit_id", "pair_type", "gene_a", "gene_b", "identity", "family_size",
            "homology_type",
            kappa=_c.struct.field("kappa"),
            kappa_lo=_c.struct.field("kappa_lo"),
            kappa_hi=_c.struct.field("kappa_hi"),
            kappa_bounded=_c.struct.field("kappa_bounded"),
            kappa0_p=_c.struct.field("kappa0_p"),
            # score test of kappa = 0: exactly N(0, 1) under kappa = 0; < 0 = compensation
            kappa0_z=_c.struct.field("kappa0_z"),
            kappa0_z_p=_c.struct.field("kappa0_z_p"),
            phi=_c.struct.field("phi"),
            profile_Q=_c.struct.field("profile_Q"),
            p_gof=_c.struct.field("p_gof"),
            theta_p=pl.col("theta_test").struct.field("p"),
            beta_a_chi2=pl.col("beta_a_test").struct.field("chi2"),
            beta_a_p=pl.col("beta_a_test").struct.field("p"),
            n_mice=_fb.struct.field("n_mice"),
            n_divergences_b=_fb.struct.field("n_divergences"),
            max_rhat_theta=_fb.struct.field("theta").struct.field("max_rhat"),
            n_divergences_a=_fa.struct.field("n_divergences"),
            max_rhat_beta_a=_fa.struct.field("z_cis").struct.field("max_rhat"),
        )
        .join(gene_annot.select(gene_a="gene_id", gene_name_a="gene_name", chrom_a="chrom"), "gene_a", how="left")
        .join(gene_annot.select(gene_b="gene_id", gene_name_b="gene_name", chrom_b="chrom"), "gene_b", how="left")
        .with_columns(
            # both fits of the direction: B's (theta) and A's (beta_A)
            converged=(pl.col("n_divergences_b") <= 10) & (pl.col("max_rhat_theta") < 1.01)
            & (pl.col("n_divergences_a") <= 10) & (pl.col("max_rhat_beta_a") < 1.01),
            # kappa is only informative when A's own genetic effects are clear
            informative=pl.col("beta_a_p") < 1e-6,
        )
    )
    paralog_results
    return (paralog_results,)


@app.cell(hide_code=True)
def _(TISSUE, mo, paralog_results_all, pathlib, pl):
    _report = pathlib.Path(f"processed/{TISSUE}/paralogs/pairs/report.txt")
    _errors = paralog_results_all.filter(pl.col("error") != "none")
    mo.vstack([
        mo.md("## Pair selection\nPairs left after each filter (`processed/{tissue}/paralogs/pairs/report.txt`):"),
        mo.md(f"```\n{_report.read_text() if _report.exists() else 'report.txt not found'}\n```"),
        f"{_errors.height} of {paralog_results_all.height} directions failed:",
        _errors.group_by(reason=pl.col("error").str.slice(0, 100)).len().sort("len", descending=True),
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
                frac_kappa0_lr_p_lt_0_05=(pl.col("kappa0_p") < 0.05).mean(),
                frac_kappa0_z_p_lt_0_05=(pl.col("kappa0_z_p") < 0.05).mean(),
                frac_z_lt_m1_96=(pl.col("kappa0_z") < -1.96).mean(),
                frac_z_gt_1_96=(pl.col("kappa0_z") > 1.96).mean(),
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
        mo.md("## Summary\n*Informative*: A's own genetic effects are clear ($p < 10^{-6}$), so $\\kappa$ is estimable. *Converged*: in both fits, at most 10 divergences and $\\hat R < 1.01$ for $\\theta$ (B's fit) and $\\beta_A$ (A's fit)."),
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
def _(mo):
    mo.md(r"""
    ## How much compensation?

    Converged, informative directions only.

    **Flipped null and null pairs.** The score statistic $z$ of $\kappa = 0$ is $N(0, 1)$ when A's locus does not affect B, negative for compensation ($\kappa < 0$) and positive for co-regulation ($\kappa > 0$). Effects of A's locus on B that are not proportional to A's own (e.g. a trans effect unrelated to A's expression) move $z$ either way alike. Two estimates of the false discovery rate of "compensated" at $z < -t$: from the same pairs' positive side, $\#\{z > t\} / \#\{z < -t\}$ (if no pair has $\kappa > 0$), and from the null pairs, scaled to the number of paralog directions.

    **Distribution of $\kappa$** across directions, estimated from each direction's profile likelihood of $\kappa$ (`ase_buffering/deconvolution.py`), for paralog and null pairs separately. Intervals are bootstrap intervals over directions; `upper_95` is a one-sided 95% upper bound.
    """)
    return


@app.cell(hide_code=True)
def _(lp, mo, np, paralog_results, pl):
    def _():
        inf = paralog_results.filter("converged", "informative")
        z_par = inf.filter(pair_type="paralog")["kappa0_z"].drop_nulls().drop_nans().to_numpy()
        z_null = inf.filter(pair_type="null")["kappa0_z"].drop_nulls().drop_nans().to_numpy()
        thresholds = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]
        scale = len(z_par) / max(len(z_null), 1)
        table = pl.DataFrame({
            "t": thresholds,
            "paralog: z < -t": [int(np.sum(z_par < -t)) for t in thresholds],
            "paralog: z > t": [int(np.sum(z_par > t)) for t in thresholds],
            "null (scaled): z < -t": [float(np.sum(z_null < -t) * scale) for t in thresholds],
        }).with_columns(
            fdr_flipped=pl.col("paralog: z > t") / pl.col("paralog: z < -t"),
            fdr_null_pairs=pl.col("null (scaled): z < -t") / pl.col("paralog: z < -t"),
        )
        hist = pl.concat([
            pl.DataFrame({"z": z_par, "pairs": "paralog"}),
            pl.DataFrame({"z": -z_par, "pairs": "paralog, flipped"}),
            pl.DataFrame({"z": z_null, "pairs": "null"}),
        ])
        plot = (
            lp.ggplot(hist, lp.aes("z", color="pairs"))
            + lp.geom_density(fill='#00000000')
            + lp.geom_vline(xintercept=0, linetype=2, color="black")
            + lp.labs(x="z (score test of kappa = 0; < 0: compensation)",
                      title=f"{len(z_par)} paralog and {len(z_null)} null directions")
            + lp.ggsize(800, 350)
            + lp.scale_y_log10()
        )
        return mo.vstack([plot, table])

    _()
    return


@app.cell
def _(np, paralog_results, pl):
    from ase_buffering import deconvolution

    KAPPA_RANGES = {
        "kappa <= -0.5": (-np.inf, -0.5),
        "-0.5 < kappa <= -0.1": (-0.5, -0.1),
        "kappa <= -0.1 (compensation > 10%)": (-np.inf, -0.1),
        "-0.1 < kappa <= 0.1": (-0.1, 0.1),
        "kappa > 0.1": (0.1, np.inf),
    }

    def _fit(pair_type):
        d = paralog_results.filter("converged", "informative", pair_type=pair_type)
        if d.height == 0:
            return None
        return deconvolution.fit(np.array(d["profile_Q"].to_list()), KAPPA_RANGES, n_boot=100)

    kappa_deconv = {t: _fit(t) for t in ["paralog", "null"]}
    kappa_deconv_table = pl.DataFrame([
        dict(pair_type=t, range=k, **v)
        for t, f in kappa_deconv.items() if f is not None
        for k, v in f["summary"].items()
    ])
    return deconvolution, kappa_deconv, kappa_deconv_table


@app.cell(hide_code=True)
def _(deconvolution, kappa_deconv, kappa_deconv_table, lp, mo, pl):
    _g = pl.concat([
        pl.DataFrame({"phi": deconvolution.PHI_GRID, "weight": f["w"], "pair_type": t})
        for t, f in kappa_deconv.items() if f is not None
    ])
    mo.vstack([
        kappa_deconv_table,
        lp.ggplot(_g, lp.aes("phi", "weight", fill="pair_type"))
        + lp.geom_bar(stat="identity", width=1, position="dodge")
        + lp.geom_vline(xintercept=0, linetype="dashed")
        + lp.geom_vline(xintercept=-45, linetype="dotted")
        + lp.labs(x="phi = atan(kappa), degrees (0: no effect on B, -45: full compensation)",
                  y="estimated fraction of directions", title="Distribution of kappa (NPMLE)")
        + lp.ggsize(800, 300),
    ])
    return


@app.cell(hide_code=True)
def _(lp, mo, np, paralog_results, pl):
    _conv = paralog_results.filter("converged")
    # QQ of the kappa = 0 tests, within each pair type
    _qq = pl.concat([
        _d.sort(_col).with_columns(
            observed=-pl.col(_col).log10(),
            expected=-pl.Series(np.log10((np.arange(_d.height) + 0.5) / _d.height)),
            test=pl.lit(_test),
        )
        for _col, _test in [("kappa0_p", "likelihood ratio"), ("kappa0_z_p", "score z")]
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
            + lp.facet_grid(x="test")
            + lp.labs(x="-log10(expected p)", y="-log10(p), kappa = 0", title="QQ: tests of kappa = 0"),
            lp.ggplot(_conv.with_columns(log_beta_a_chi2=pl.col("beta_a_chi2").log10()),
                      lp.aes("log_beta_a_chi2", "kappa", color="pair_type"))
            + lp.geom_point(alpha=0.5, tooltips=lp.layer_tooltips(["pair_id", "gene_name_a", "gene_name_b", "kappa0_p"]))
            + lp.geom_hline(yintercept=0, linetype=2, color="black")
            + lp.labs(x="log10 chi2 of A's own effects (strength)", y="kappa", title="kappa vs strength of A's effects"),
        ], widths=[2, 1]) + lp.ggsize(1300, 400),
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
        paralog_results.filter("converged", "informative").sort("kappa0_z_p").head(30).select(
            "gene_name_a", "gene_name_b", "pair_type", "kappa", "kappa_lo", "kappa_hi", "kappa0_z", "kappa0_z_p",
            "kappa0_p", "theta_p", "beta_a_p", "p_gof", "identity", "chrom_a", "chrom_b",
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
    _opts = _res.sort("kappa0_z_p").select(
        "pair_id",
        label=pl.format(
            "{} → {} ({}) | kappa {} | p {}",
            pl.col("gene_name_a").fill_null(pl.col("gene_a")),
            pl.col("gene_name_b").fill_null(pl.col("gene_b")),
            "pair_type",
            pl.col("kappa").round(2),
            pl.col("kappa0_z_p").round_sig_figs(2),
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
        if p["error"] != "none":
            return f"error: {p['error']}"
        c = p["compensation"]
        if c["kappa_bounded"]:
            interval = f"{c['kappa_lo']:.2f} to {c['kappa_hi']:.2f}"
        elif c["ci_whole"]:
            interval = "every slope"
        else:
            interval = f"through infinity: below {c['kappa_hi']:.2f} or above {c['kappa_lo']:.2f}"
        return (
            f"kappa = {c['kappa']:.2f} ({interval}), "
            f"score z of kappa = 0: {c['kappa0_z']:.2f} (p = {c['kappa0_z_p']:.2g}), LRT p = {c['kappa0_p']:.2g}, "
            f"p(theta = 0) = {p['theta_test']['p']:.2g}, "
            f"p(beta_A = 0) = {p['beta_a_test']['p']:.2g}, goodness of fit p = {c['p_gof']:.2g}"
        )

    def _qc(gene, fit):
        if not fit:
            return f"{_names.get(gene, gene)}'s fit: failed"
        d = fit["diagnostics"]
        return (
            f"{_names.get(gene, gene)}'s fit: {d['n_mice']} mice, {d['n_divergences']} divergences, "
            f"max R-hat theta {d['theta']['max_rhat']:.3f}, own locus {d['beta_cis']['max_rhat']:.3f}"
            f" (additive {d['z_cis']['max_rhat']:.3f})"
        )

    _a, _b = pair["gene_a"], pair["gene_b"]
    _which = (
        f", {pair['identity']:.0f}% identity, family of {pair['family_size']}"
        if pair["pair_type"] == "paralog"
        else f", matched to the paralogs {_names.get(pair['matched_1'], pair['matched_1'])} and {_names.get(pair['matched_2'], pair['matched_2'])}"
    )
    mo.md(
        f"""
    **A** = {_names.get(_a, _a)} ({_a}, chr{_chrom.get(_a)}) → **B** = {_names.get(_b, _b)} ({_b}, chr{_chrom.get(_b)}), {pair['pair_type']} pair{_which}

    - **A → B:** {_line(pair)}
    - **B → A:** {_line(reverse_pair) if reverse_pair else 'not fitted'}
    - QC: {_qc(_b, pair.get('fit_b'))}; {_qc(_a, pair.get('fit_a'))}
    """
    )
    return


@app.cell
def _(TISSUE, pathlib, pl):
    # Which chunk's samples file holds each pair's fits
    fit_chunk = {}
    for _f in pathlib.Path(f"processed/{TISSUE}/paralogs/pairs/chunks").glob("*.tsv"):
        for _fid in pl.read_csv(_f, separator="\t")["fit_id"]:
            fit_chunk[_fid] = int(_f.stem)
    return (fit_chunk,)


@app.cell
def _(TISSUE, fit_chunk, load_result, np, pair, pl):
    def _load(gene):
        """Posterior means and observed counts of the fit with `gene` as the response."""
        nc = f"processed/{TISSUE}/paralogs/fits/{fit_chunk[pair['fit_id']]}.nc"
        idata, err = load_result(nc, f"{pair['fit_id']}__{gene}")
        if err is not None:
            raise ValueError(err["error"])
        post = idata.posterior.to_dataset()
        obs = idata.observed_data.to_dataset()
        means = {v: post[v].mean(("chain", "draw")).values for v in post.data_vars}
        means["waves"] = [str(w) for w in post["beta_wave"]["waves"].values]
        data = pl.DataFrame({"mouse_id": [str(m) for m in obs["y"]["mice"].values], "y": obs["y"].values.astype(np.int64)})
        return data, means

    # The data each model saw, and its fitted terms: B's fit (theta) and A's fit (beta_A)
    fit_b_data, fit_b_means = _load(pair["gene_b"])
    fit_a_data, fit_a_means = _load(pair["gene_a"])
    return fit_a_data, fit_a_means, fit_b_data, fit_b_means


@app.cell
def _(
    HAPLOTYPES,
    TISSUE,
    fit_a_data,
    fit_a_means,
    fit_b_data,
    fit_b_means,
    np,
    pair,
    pl,
):
    def _():
        hap = {h: i for i, h in enumerate(HAPLOTYPES)}
        geno = (
            pl.read_parquet("processed/genotypes.parquet")
            .filter(pl.col("gene_id").is_in([pair["gene_a"], pair["gene_b"]]))
            .select("gene_id", "mouse_id", "genotype")
        )
        # Both fits use the same mice
        df = (
            fit_b_data.rename({"y": "y_b"})
            .join(fit_a_data.rename({"y": "y_a"}), "mouse_id")
            .join(geno.filter(gene_id=pair["gene_a"]).select("mouse_id", diplotype_a="genotype"), "mouse_id")
            .join(geno.filter(gene_id=pair["gene_b"]).select("mouse_id", diplotype_b="genotype"), "mouse_id")
            .join(
                pl.read_csv("phenotypes.csv.gz").select(mouse_id="mouse.id", sex="sex", wave=pl.col("DOwave").cast(str)),
                "mouse_id",
            )
            .join(pl.read_csv(f"processed/{TISSUE}/size_factors.txt", separator="\t"), "mouse_id")
        )
        a = [np.array([hap[d[k]] for d in df["diplotype_a"]]) for k in (0, 1)]
        b = [np.array([hap[d[k]] for d in df["diplotype_b"]]) for k in (0, 1)]
        male = (df["sex"] == "M").to_numpy()
        sf = df["size_factor"].to_numpy()

        def terms(m, y, own, other):
            """Fitted own-locus and other-locus terms and the partial residuals of each,
            from a fit's posterior means: log((y + 0.5) / size factor) minus everything
            else in log mu."""
            wave = np.array([m["waves"].index(w) for w in df["wave"]])
            covariates = m["intercept"] + m["beta_male"] * male + m["beta_wave"][wave]
            own_term = np.logaddexp(m["beta_cis"][own[0]], m["beta_cis"][own[1]])
            other_term = (m["theta"][other[0]] + m["theta"][other[1]]) / 2
            log_y = np.log((y + 0.5) / sf)
            return own_term, other_term, log_y - covariates - other_term, log_y - covariates - own_term

        own_b, theta_ab, resid_own_b, resid_theta_ab = terms(fit_b_means, df["y_b"].to_numpy(), b, a)
        own_a, _theta_ba, resid_own_a, _ = terms(fit_a_means, df["y_a"].to_numpy(), a, b)
        # A's own effect on the additive scale (beta_A = z of A's fit), placed at the
        # allelic term's mean over mice, and what kappa * beta_A predicts for B
        additive_a = (fit_a_means["z_cis"][a[0]] + fit_a_means["z_cis"][a[1]]) / 2
        kappa = (pair.get("compensation") or {}).get("kappa", np.nan)
        return df.with_columns(
            # A's fit: A's unique reads vs A's own locus
            fitted_own_a=own_a,
            fitted_additive_a=additive_a - additive_a.mean() + own_a.mean(),
            resid_own_a=resid_own_a,
            # B's fit: B's unique reads vs A's locus (theta) and vs B's own locus
            fitted_theta=theta_ab,
            fitted_kappa=kappa * additive_a - np.mean(kappa * additive_a) + theta_ab.mean(),
            resid_theta=resid_theta_ab,
            fitted_own_b=own_b,
            resid_own_b=resid_own_b,
        )

    pair_mice = _()
    pair_mice
    return (pair_mice,)


@app.cell(hide_code=True)
def _(lp, mo, pair, pair_mice, pl):
    def _():
        max_per_group = 15
        # x: A's diplotype, ordered by A's own fitted effect
        order = pair_mice.group_by("diplotype_a").agg(
            pl.col("fitted_own_a", "fitted_additive_a", "fitted_theta", "fitted_kappa").first()
        )
        x = lp.as_discrete("diplotype_a", order_by="fitted_own_a", order=1)
        # keep the plot readable: at most max_per_group random mice per diplotype
        pts = pair_mice.filter(
            pl.int_range(pl.len()).shuffle(seed=0).over("diplotype_a") < max_per_group
        )
        top = (
            lp.ggplot(pts, lp.aes(x, "resid_own_a"))
            + lp.geom_jitter(width=0.25, height=0, alpha=0.5, tooltips=lp.layer_tooltips(["mouse_id", "diplotype_a", "diplotype_b", "y_a"]))
            + lp.geom_crossbar(lp.aes(x, y="fitted_own_a", ymin="fitted_own_a", ymax="fitted_own_a"), data=order, color="red", inherit_aes=False)
            + lp.geom_point(lp.aes(x, y="fitted_additive_a"), data=order, color="blue", shape=18, size=4, inherit_aes=False)
            + lp.labs(x="", y="partial residual, log A",
                      title=f"A's locus → A ({pair['gene_a']}): red = fitted log(e^b_a1 + e^b_a2); blue = its additive projection (beta_a1 + beta_a2) / 2")
        )
        bottom = (
            lp.ggplot(pts, lp.aes(x, "resid_theta"))
            + lp.geom_jitter(width=0.25, height=0, alpha=0.5, tooltips=lp.layer_tooltips(["mouse_id", "diplotype_a", "diplotype_b", "y_b"]))
            + lp.geom_crossbar(lp.aes(x, y="fitted_theta", ymin="fitted_theta", ymax="fitted_theta"), data=order, color="red", inherit_aes=False)
            + lp.geom_point(lp.aes(x, y="fitted_kappa"), data=order, color="blue", shape=18, size=4, inherit_aes=False)
            + lp.labs(x="A diplotype (ordered by A's own effect)", y="partial residual, log B",
                      title=f"A's locus → B ({pair['gene_b']}): red = fitted (theta_a1 + theta_a2) / 2; blue = kappa * (beta_a1 + beta_a2) / 2")
        )
        return lp.gggrid([top, bottom], ncol=1) + lp.ggsize(1100, 750)

    mo.vstack([
        mo.md(
            "Per-mouse data of the two fits, against **A's diplotype** (ordered by A's own fitted effect, so A's expression rises left to right). "
            "Each panel shows a gene's unique reads, the models' response, as $\\log((y+0.5)/\\text{size factor})$ minus the fitted intercept, sex, wave and the term for the locus not on the x-axis, with the fitted term for A's locus in red. "
            "Top: A (A's fit): A's own (allelic) effect in red, and in blue its additive projection $\\beta_A$, which is what $\\theta$ is compared with. "
            "Bottom: B (B's fit): A's effect on B, $\\theta$, in red, and in blue what a single elasticity predicts, $\\kappa \\beta_A$; where red and blue disagree, $\\theta$ is not proportional to A's own effect (the goodness of fit). "
            "Compensation shows as the bottom panel falling where the top rises. Vertical offsets of the blue marks are arbitrary (absorbed by the intercept). At most 15 random mice per diplotype are drawn."
        ),
        _(),
    ])
    return


@app.cell(hide_code=True)
def _(lp, mo, pair, pair_mice, pl):
    def _():
        order = pair_mice.group_by("diplotype_b").agg(pl.col("fitted_own_b").first())
        x = lp.as_discrete("diplotype_b", order_by="fitted_own_b", order=1)
        return (
            lp.ggplot(pair_mice, lp.aes(x, "resid_own_b"))
            + lp.geom_jitter(width=0.25, height=0, alpha=0.4, tooltips=lp.layer_tooltips(["mouse_id", "diplotype_b", "y_b"]))
            + lp.geom_crossbar(lp.aes(x, y="fitted_own_b", ymin="fitted_own_b", ymax="fitted_own_b"), data=order, color="red", inherit_aes=False)
            + lp.labs(x="B diplotype", y="partial residual, log B",
                      title=f"B's own locus → B ({pair['gene_b']}): unique reads with A's locus and covariates removed; red = log(e^b1 + e^b2)")
            + lp.ggsize(1100, 380)
        )

    mo.vstack([mo.md("B's own-locus (cis) effects in B's fit, a nuisance term there, for reference:"), _()])
    return


@app.cell(hide_code=True)
def _(HAPLOTYPES, HAPLOTYPE_COLORS, lp, mo, np, pair, pl):
    def _():
        c = pair.get("compensation")
        if not c or pair.get("beta_a") is None:
            return [mo.md(f"No compensation estimate: {pair.get('error')}")]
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
        # interval lines: its two boundary slopes (the region between them, or outside them
        # when the interval passes through vertical; none when it is every slope)
        lines = pl.DataFrame({
            "slope": [c["kappa"], c["kappa_lo"], c["kappa_hi"], -1.0],
            "intercept": [0.0] * 4,
            "line": ["kappa", "kappa interval", "kappa interval", "full compensation (kappa = -1)"],
        }).filter(pl.col("slope").is_finite())
        if c["kappa_bounded"]:
            interval = f"{c['kappa_lo']:.2f} to {c['kappa_hi']:.2f}"
        elif c["ci_whole"]:
            interval = "every slope"
        else:
            interval = f"below {c['kappa_hi']:.2f} or above {c['kappa_lo']:.2f}"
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
            + lp.labs(x="beta_A: A's locus → A (A's unique reads, additive scale)", y="theta: A's locus → B",
                      title=f"kappa = {c['kappa']:.2f} ({interval})",
                      color="haplotype", linetype="")
            + lp.ggsize(750, 600)
        )
        df = df.with_columns(
            beta_a_allelic=pl.Series(pair["beta_a_allelic"]),
            beta_a_allelic_se=pl.Series(se(pair["cov_beta_a_allelic"])),
        )
        effects = ["beta_a", "theta", "beta_a_allelic", "beta_b"]
        if pair.get("beta_a_total") is not None:
            # A's effects from the total-counts model (all reads), for comparison
            df = df.with_columns(
                beta_a_total=pl.Series(pair["beta_a_total"]),
                beta_a_total_se=pl.Series(se(pair["cov_beta_a_total"])),
            )
            effects.append("beta_a_total")
        long = pl.concat([
            df.select("hap", effect=pl.lit(name), estimate=name, lo=pl.col(name) - 1.96 * pl.col(f"{name}_se"),
                      hi=pl.col(name) + 1.96 * pl.col(f"{name}_se"))
            for name in effects
        ])
        bars = (
            lp.ggplot(long, lp.aes("hap", "estimate", color="hap"))
            + lp.geom_pointrange(lp.aes(ymin="lo", ymax="hi"))
            + lp.facet_grid(x="effect", x_order=0)
            + lp.geom_hline(yintercept=0, color="grey")
            + lp.scale_color_manual(values=HAPLOTYPE_COLORS, breaks=HAPLOTYPES)
            + lp.guides(color="none")
            + lp.labs(x="haplotype", y="effect (log scale, sums to zero)")
            + lp.ggsize(1300, 380)
        )
        return [scatter, bars]

    mo.vstack([
        mo.md("Haplotype effects, with 95% intervals. $\\beta_A$ is on the additive scale, like $\\theta$ (see the top). The fit $\\theta = \\kappa \\beta_A$ accounts for the covariance between haplotypes' estimates, so the line need not pass through the points; its intercept is 0. Dotted: what full compensation ($\\kappa = -1$) would look like. "
               "Panels below: `beta_a`, A's locus → A on the additive scale (compared with $\\theta$); `theta`, A's locus → B; "
               "`beta_a_allelic`, the allelic $b$ of A's fit that `beta_a` is projected from; `beta_b`, B's locus → B (additive; a nuisance term); "
               "`beta_a_total`, the total-counts model's allelic effects from all of A's reads, to compare with `beta_a_allelic`."),
        *_(),
    ])
    return


if __name__ == "__main__":
    app.run()
