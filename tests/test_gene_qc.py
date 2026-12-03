"""Tests of util/gene_qc.py on a small made-up simulation."""

import polars as pl

from util.gene_qc import gene_qc

PARAMS = dict(
    max_total_read_discrepancy=20,
    max_unique_reads_ratio=1.05,
    max_overmapping_ratio=1.05,
    max_incompatible_mice=3,
    incompatible_read_frac=0.05,
)
HAPS = ["A", "B", "C"]


def sim_rows(gene, total=100, unique=40, leak=0, incompat=0, unique_of=None):
    """One row per (source, other) diplotype; unique_of overrides a source's yield."""
    rows = []
    for s in HAPS:
        for o in HAPS:
            rows.append(dict(
                gene_id=gene, source_haplotype=s, other_haplotype=o, total_reads=total,
                haplotype_1_unique=(unique_of or {}).get(s, unique), haplotype_2_unique=leak,
                diplotype_incompat_reads=incompat,
            ))
    return rows


def test_gene_qc_stages():
    sim = pl.DataFrame(
        sim_rows("good")
        + sim_rows("leaky", leak=1)
        + sim_rows("unbalanced", unique_of={"A": 40, "B": 30})
        + sim_rows("overmapped", total=200)
        + sim_rows("incompat")
    )
    source = pl.DataFrame([
        dict(gene_id=g, haplotype=h, num_reads=100)
        for g in ["good", "leaky", "unbalanced", "overmapped", "incompat"] for h in HAPS
    ])
    allele_unique = pl.DataFrame([
        dict(gene_id=g, mouse_id=f"m{i}", total_reads=100,
             diplotype_incompat_reads=10 if (g == "incompat" and i < 5) else 0)
        for g in ["good", "leaky", "unbalanced", "overmapped", "incompat"] for i in range(10)
    ])
    qc = {r["gene_id"]: r for r in gene_qc(sim, source, allele_unique, [], PARAMS).to_dicts()}
    assert qc["good"]["passes"]
    assert not qc["leaky"]["passes_1"]
    assert qc["unbalanced"]["passes_2"] and not qc["unbalanced"]["passes_3"]
    assert qc["overmapped"]["passes_3"] and not qc["overmapped"]["passes_4"]
    assert qc["incompat"]["passes_4"] and not qc["incompat"]["passes_5"]
    assert qc["incompat"]["num_incompat"] == 5
