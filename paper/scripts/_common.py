"""
Helpers for the manuscript's figure scripts: config, figure saving, and the numbers
quoted in the text.

Each script writes
    paper/figures/{name}.pdf / .png     the figure (PDF for LaTeX, PNG for docx)
    paper/numbers/{name}.yml            numbers for the text, already formatted, under
                                        a top-level key {name}
    paper/tables/{name}.md              tables (markdown), if any
and paper/scripts/variables.py merges the numbers into paper/_variables.yml, which
the text reads with {{< var name.key >}}.
"""

import pathlib

import lets_plot as lp
import yaml


CONFIG = yaml.safe_load(open("config.yaml"))
TISSUES = list(CONFIG["run"])
HAPLOTYPES = CONFIG["haplotypes"].split(",")


def save_figure(plot, outdir: str | pathlib.Path, name: str, width: float, height: float):
    """plot (lets-plot) as figures/{name}.pdf and .png; width, height in inches."""
    figdir = pathlib.Path(outdir) / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    plot = plot + lp.ggsize(int(width * 96), int(height * 96))
    lp.ggsave(plot, f"{name}.pdf", path=str(figdir))
    lp.ggsave(plot, f"{name}.png", path=str(figdir), scale=2)


def write_numbers(outdir, name: str, numbers: dict):
    path = pathlib.Path(outdir) / "numbers"
    path.mkdir(parents=True, exist_ok=True)
    with open(path / f"{name}.yml", "w") as f:
        yaml.safe_dump({name: numbers}, f, sort_keys=False, allow_unicode=True)


def write_table(outdir, name: str, df):
    """A polars DataFrame as a markdown (pipe) table, cells as strings."""
    path = pathlib.Path(outdir) / "tables"
    path.mkdir(parents=True, exist_ok=True)
    cols = df.columns
    rows = [[str(v) for v in r] for r in df.iter_rows()]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    (path / f"{name}.md").write_text("\n".join(lines) + "\n")


# Formatting of numbers in the text: one place, so they read the same everywhere
def fmt_int(n) -> str:
    return f"{int(n):,}"


def fmt_pct(x, digits: int = 0) -> str:
    return f"{100 * x:.{digits}f}%"


def fmt_pct_range(lo, hi, digits: int = 0) -> str:
    return f"{100 * lo:.{digits}f}–{100 * hi:.{digits}f}%"


def fmt_num(x, digits: int = 2) -> str:
    return f"{x:.{digits}f}"


def binned_weights(phi, w, bin_deg: float = 5.0):
    """NPMLE weights (spiky: on single grid points) summed into bins of the angle, for
    plotting: DataFrame xmin, xmax, weight."""
    import numpy as np
    import polars as pl

    edges = np.arange(-90.0, 90.0 + bin_deg, bin_deg)
    idx = np.clip(np.digitize(phi, edges) - 1, 0, len(edges) - 2)
    sums = np.bincount(idx, weights=w, minlength=len(edges) - 1)
    return pl.DataFrame({"xmin": edges[:-1], "xmax": edges[1:], "ymin": 0.0, "weight": sums}).filter(pl.col("weight") > 1e-6)


def log_histogram(values: dict, n_bins: int = 50):
    """Histogram rectangles of several groups ({label: array}) with shared bins, from
    0.5 so that bins with one count show on a log scale: xmin, xmax, ymin, count, group."""
    import numpy as np
    import polars as pl

    allv = np.concatenate([np.asarray(v, float) for v in values.values() if len(v)])
    edges = np.linspace(allv.min(), allv.max(), n_bins + 1)
    return pl.concat([
        pl.DataFrame({
            "xmin": edges[:-1], "xmax": edges[1:],
            "count": np.histogram(v, bins=edges)[0].astype(float), "group": label,
        })
        for label, v in values.items()
    ]).filter(pl.col("count") > 0).with_columns(ymin=pl.lit(0.5))


def flipped_fdr(z, threshold_grid=None):
    """
    Flipped-null FDR of calling z < -t: #(z > t) / #(z < -t), for t on a grid, and the
    number of calls at the smallest t with estimated FDR <= 0.1 (and that t).
    """
    import numpy as np

    z = np.asarray(z, float)
    z = z[np.isfinite(z)]
    grid = np.linspace(1.0, 8.0, 141) if threshold_grid is None else threshold_grid
    rows = []
    for t in grid:
        n_neg, n_pos = int(np.sum(z < -t)), int(np.sum(z > t))
        rows.append((float(t), n_neg, n_pos, n_pos / n_neg if n_neg else np.nan))
    ok = [r for r in rows if r[1] > 0 and r[3] <= 0.1]
    best = ok[0] if ok else None
    return rows, (best[1] if best else 0), (best[0] if best else None)
