"""
Per-gene data for the ASE model (ase_buffering/ase_model_joint.py): the read-class
counts of the gene's mice with their diplotypes and effective lengths
(prepare_gene_data), and the plug-in quantities the model takes as fixed:

    q_hat   per haplotype, the proportion of its reads in each read class, assuming no
            allelic imbalance (estimate_class_proportions)
    alpha   negative-binomial dispersion of each mouse's class counts, from a trend of
            dispersion with class proportion fitted across the gene's diplotypes
            (estimate_class_alpha; justified in notebooks/dispersion_fitting.py)
    info    plug-in Fisher information about each mouse's allelic log-ratio
            (eta_information)
"""

from dataclasses import dataclass

import formulaic
import numpy as np
import polars as pl
import scipy.optimize

from util.compat_classes import CompatClassesDf

DEFAULTS = dict(
    # Leave out mice with no reads of the gene (no information about their ASE)
    drop_all_zeros=True,
    # q_hat: class proportions below this are raised to it (a class a haplotype never
    # produces in the data keeps a small probability, so the model can move it)
    q_hat_floor=1e-5,
    # Dispersion (alpha) trend, fitted on the variance of class proportions among mice
    # of the same diplotype (justified in notebooks/dispersion_fitting.py):
    alpha_min_mice=4,  # diplotypes with fewer mice are left out of the fit
    # Only classes where the diplotype's two haplotypes have similar q_hat (|log ratio|
    # below this) enter the fit, so that ASE does not inflate the variance
    alpha_max_abs_log_q_ratio=0.5,
    alpha_trend_formula="~ log_prop",  # log(1 / alpha) as a function of log(proportion)
    alpha_floor=0.1,  # fitted alpha is clipped to [alpha_floor, alpha_ceil]
    alpha_ceil=1e10,
)


@dataclass
class GeneData:
    ids: list
    counts: np.ndarray  # samples x classes
    hap1: np.ndarray
    hap2: np.ndarray
    eff_len1: np.ndarray  # effective length of hap1 per sample
    eff_len2: np.ndarray
    log_eff_ratio: np.ndarray  # log(eff_len1) - log(eff_len2), per mouse
    haplotypes: list
    class_names: list
    q_hat: np.ndarray  # haplotypes x classes
    alpha: np.ndarray  # samples x classes
    info: np.ndarray  # plug-in Fisher information about eta, per mouse
    est_hap_class_counts: np.ndarray  # haplotypes x classes
    pairs: list  # [(a, b), ...] with a < b
    pair_names: list
    idx: np.ndarray  # per mouse: index into pairs (0 for homozygotes)
    sign: np.ndarray  # per mouse: +1 / -1 for hets (AB vs BA), 0 for homozygotes
    Bm: np.ndarray  # pairs x haplotypes, rows e_a - e_b
    P_B: np.ndarray
    P_G: np.ndarray


def prepare_gene_data(
    gene_id: str,
    gene_class_counts: CompatClassesDf,
    diplotypes: pl.DataFrame,
    gene_effective_lengths: pl.DataFrame,
    config: dict,
) -> GeneData:
    """
    The gene's data as the ASE model takes it. config: min_genotype_confidence
    (mice whose call has confidence at or below it are left out; required) and
    overrides of DEFAULTS.
    """
    config = {**DEFAULTS, **config}
    total_counts = pl.DataFrame(
        {
            "mouse_id": gene_class_counts.ids,
            "total_counts": gene_class_counts.counts.sum(axis=1),
        }
    )

    gene_diplotypes = (
        diplotypes.filter(
            gene_id=gene_id,
        )
        .join(
            total_counts,
            "mouse_id",
        )
        .filter(
            # All-zero samples are useless for ASE model
            # (though they still need to be retained for the total counts model)
            pl.col("total_counts") > 0 if config["drop_all_zeros"] else True,
            pl.col("genotype_confidence") > config["min_genotype_confidence"],
            pl.col("mouse_id").is_in(gene_class_counts.ids),
        )
        .select("diplotype", "mouse_id")
        .join(
            pl.DataFrame({"mouse_id": gene_class_counts.ids}),
            "mouse_id",
            how="left",
            maintain_order="right",
        )
        .with_columns(
            hap1=pl.col("diplotype").str.slice(0, 1),
            hap2=pl.col("diplotype").str.slice(1, 1),
        )
        .join(
            gene_effective_lengths.select(
                "mouse_id", "haplotype", eff_len1="effective_length"
            ),
            left_on=["mouse_id", "hap1"],
            right_on=["mouse_id", "haplotype"],
            maintain_order="left",
        )
        .join(
            gene_effective_lengths.select(
                "mouse_id", "haplotype", eff_len2="effective_length"
            ),
            left_on=["mouse_id", "hap2"],
            right_on=["mouse_id", "haplotype"],
            maintain_order="left",
        )
    )
    gene_class_counts = gene_class_counts.subset_samples(
        list(gene_diplotypes["mouse_id"])
    )
    assert list(gene_class_counts.ids) == gene_diplotypes["mouse_id"].to_list()

    haplotypes = list(gene_class_counts.haplotypes)
    hap_to_num = {h: i for i, h in enumerate(haplotypes)}
    hap1 = gene_diplotypes.select(pl.col("hap1").replace_strict(hap_to_num))[
        "hap1"
    ].to_numpy()
    hap2 = gene_diplotypes.select(pl.col("hap2").replace_strict(hap_to_num))[
        "hap2"
    ].to_numpy()
    eff_len1 = gene_diplotypes["eff_len1"].to_numpy()
    eff_len2 = gene_diplotypes["eff_len2"].to_numpy()
    log_eff_ratio = np.log(eff_len1) - np.log(eff_len2)

    counts = gene_class_counts.counts
    n_samples, n_classes = counts.shape
    n_haps = len(haplotypes)
    class_names = [
        "".join(h for j, h in enumerate(haplotypes) if gene_class_counts.compat[i, j])
        for i in range(n_classes)
    ]

    q_hat = estimate_class_proportions(counts, hap1, hap2, n_haps, floor=config["q_hat_floor"])
    # TODO: estimate_class_alpha fails if no diplotype has >= alpha_min_mice mice; needs
    # a fallback curve.
    alpha, _ = estimate_class_alpha(gene_class_counts, q_hat, hap1, hap2, config=config)
    info = eta_information(counts, q_hat, hap1, hap2, alpha)

    est_hap_total_counts = np.array(
        [counts[(hap1 == i) | (hap2 == i)].sum(axis=0) / 2 for i in range(n_haps)]
    )
    est_hap_class_counts = est_hap_total_counts * q_hat

    pairs = [(a, b) for a in range(n_haps) for b in range(a + 1, n_haps)]
    pair_index = {pr: k for k, pr in enumerate(pairs)}
    pair_names = [f"pair_{haplotypes[a]}{haplotypes[b]}" for a, b in pairs]
    Bm = np.zeros((len(pairs), n_haps))
    for k, (a, b) in enumerate(pairs):
        Bm[k, a], Bm[k, b] = 1.0, -1.0
    P_B = Bm @ Bm.T / n_haps
    P_G = np.eye(len(pairs)) - P_B

    idx = np.zeros(n_samples, dtype=int)
    sign = np.zeros(n_samples)
    for j, (a, b) in enumerate(zip(hap1, hap2)):
        if a != b:
            idx[j] = pair_index[(min(a, b), max(a, b))]
            sign[j] = 1.0 if a < b else -1.0

    return GeneData(
        ids=list(gene_class_counts.ids),
        counts=counts,
        hap1=hap1,
        hap2=hap2,
        eff_len1=eff_len1,
        eff_len2=eff_len2,
        log_eff_ratio=log_eff_ratio,
        haplotypes=haplotypes,
        class_names=class_names,
        q_hat=q_hat,
        alpha=alpha,
        info=info,
        est_hap_class_counts=est_hap_class_counts,
        pairs=pairs,
        pair_names=pair_names,
        idx=idx,
        sign=sign,
        Bm=Bm,
        P_B=P_B,
        P_G=P_G,
    )


def estimate_class_proportions(
    class_counts, hap1, hap2, n_haps, floor=DEFAULTS["q_hat_floor"]
):
    """Simple estimate of q_gi (the proportion of reads from haplotype g going to class i) assuming NO ASE

    So p_j = 1/2 for all samples j. This reduces to a linear equation.

    c_ji proportional to (q_{g1,i} + q_{g2,i})/2
    """
    class_props = class_counts / (class_counts.sum(axis=1)[:, None] + 1e-9)
    n_samples, n_classes = class_counts.shape
    X = np.zeros((n_samples, n_haps))
    for g in range(n_haps):
        X[hap1 == g, g] += 1 / 2
        X[hap2 == g, g] += 1 / 2
    q_hat = np.array(
        [scipy.optimize.nnls(X, class_props[:, i])[0] for i in range(n_classes)]
    ).T
    # Force not too tiny to be conservative
    q_hat[q_hat < floor] = floor
    q_hat /= q_hat.sum(axis=1)[:, None]
    return q_hat  # n_haps x n_classes


def estimate_class_alpha(gene_data, q_hat=None, hap1=None, hap2=None, config=None):
    """
    Compute alpha as a function of read class proportion (p).
    Fit by IRLS alpha by first estimating variance of p
    within mice of each diplotype and then fitting alpha as a function of p.

    q_hat from estimate_class_proportions()
    If q_hat, hap1, or hap2 are not provided, expected to be in gene_data
    config: overrides of DEFAULTS (the alpha_* settings)
    """
    config = {**DEFAULTS, **(config or {})}
    temp = []
    q_hat = q_hat if q_hat is not None else gene_data.q_hat
    hap1 = hap1 if hap1 is not None else gene_data.hap1
    hap2 = hap2 if hap2 is not None else gene_data.hap2
    haps = pl.DataFrame({"mouse_id": gene_data.ids, "hap1": hap1, "hap2": hap2})
    # NOTE: this works best if diplotypes are always sorted (AB not BA), which they are in
    # our dataset but may not be in general (e.g., simulated). Estimate is just noisier otherwise.
    for (h1, h2), dat in haps.group_by(["hap1", "hap2"]):
        these_mice = dat["mouse_id"]
        these_mice_ids = np.where(np.isin(gene_data.ids, these_mice))
        if len(these_mice) < config["alpha_min_mice"]:
            # Variance too high in this diplotype, ignore
            continue
        these_counts = gene_data.counts[these_mice_ids]
        tots = np.sum(these_counts, axis=1)
        q_hat_close = (
            np.abs(np.log(q_hat[h1] / q_hat[h2])) < config["alpha_max_abs_log_q_ratio"]
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            props = these_counts / np.sum(these_counts, axis=1, keepdims=True)
            mprops = np.mean(props, axis=0)
            log_mprops = np.log(mprops)
            true_var = props.var(axis=0, ddof=1)
        temp.append(
            pl.DataFrame(
                {
                    "hap1": h1,
                    "hap2": h2,
                    "class_num": np.arange(mprops.shape[0]),
                    "var": true_var,
                    "mean_T": np.mean(tots),
                    "mean_inv_T": np.mean(1 / tots),
                    "q_hat_close": q_hat_close,
                    "log_prop": log_mprops,
                    "n_samples": len(these_mice),
                }
            )
        )
    # TODO: handle the case where no diplotype has enough mice. Currently this crashes
    # and those genes are ignored.
    df = pl.concat(temp)
    X, inv_alpha_fit_coeffs, model_spec = _fit_inv_alpha_trend(
        df, formula=config["alpha_trend_formula"]
    )

    # Report fit curve
    inv_alpha_fit = np.exp(X @ inv_alpha_fit_coeffs)
    df_out = df.with_columns(fit_alpha=1 / inv_alpha_fit)

    # Now get sample-level trend-curve values
    q_hat_mean = (q_hat[hap1] + q_hat[hap2]) / 2
    alpha = _predict_alpha(
        model_spec,
        inv_alpha_fit_coeffs,
        q_hat_mean,
        floor=config["alpha_floor"],
        ceil=config["alpha_ceil"],
    )
    return alpha, df_out


def _fit_inv_alpha_trend(df: pl.DataFrame, formula: str, n_iter: int = 20):
    """Quasi-likelihood fit of E[V] = m*invT + m^2 * exp(f(log m)), f given by formula.
    Uses all classes."""
    df = df.with_row_index("_index")
    fit_mask = (df["q_hat_close"] & df["log_prop"].is_finite()).to_numpy()
    _, g = np.unique(df.select("hap1", "hap2").to_numpy(), axis=0, return_inverse=True)
    g = g.ravel()  # genotypes coded as integers
    m = np.exp(df["log_prop"].to_numpy())
    V = df["var"].to_numpy()
    nu = df["n_samples"].to_numpy() - 1
    invT = df["mean_inv_T"].to_numpy()

    finite = df["log_prop"].is_finite().to_numpy()
    spec = (
        formulaic.Formula(formula)
        .get_model_matrix(df.filter(fit_mask))
        .model_spec
    )
    Xn = np.zeros((len(df), len(spec.column_names)))
    Xn[finite] = spec.get_model_matrix(df.filter(finite)).to_numpy()

    def s2_all(c):
        ia = np.exp(Xn @ c)  # 1/alpha for every row
        contrib = m**2 * ia
        S_other = (
            np.bincount(g, weights=contrib)[g] - contrib
        )  # sum over other classes in group
        return m * (1 - m) * invT + m**2 * ((1 - m) ** 2 * ia + S_other)

    def resid(c, sd_V):
        return (V[fit_mask] - s2_all(c)[fit_mask]) / sd_V

    c = np.zeros(Xn.shape[1])  # start at 1/alpha = 1
    for _ in range(n_iter):  # IRLS: weights fixed within each step
        sd_V = np.sqrt(2 * s2_all(c) ** 2 / nu)[
            fit_mask
        ]  # sd of a sample variance (normal theory)
        c_new = scipy.optimize.least_squares(lambda c: resid(c, sd_V), c).x
        if np.max(np.abs(c_new - c)) < 1e-6:
            c = c_new
            break
        c = c_new
    return Xn, c, spec


def _predict_alpha(spec, c, q_hat_mean, floor, ceil):
    X2 = spec.get_model_matrix(pl.DataFrame({"log_prop": np.log(q_hat_mean.ravel())}))
    inv_alpha = np.exp(X2.to_numpy() @ c).reshape(q_hat_mean.shape)
    return np.clip(1 / inv_alpha, floor, ceil)


def eta_information(counts, q_hat, hap1, hap2, alpha, p=0.5):
    """information content of eta, the logit-scaled proprtion of hap1 versus hap2

    Using negative binomial log-likelihoods (dispersion parameter alpha)
    and plugging in ASE ratio of p
    """
    T = counts.sum(axis=1, keepdims=True)
    p = np.broadcast_to(np.asarray(p, dtype=float), counts.shape)
    q1, q2 = q_hat[hap1], q_hat[hap2]
    mu = T * (p * q1 + (1 - p) * q2)
    dmu = T * p * (1 - p) * (q1 - q2)
    return (dmu**2 / (mu * (1 + mu / alpha))).sum(axis=1)
