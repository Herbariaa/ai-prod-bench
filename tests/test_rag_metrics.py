import math

from prodbench.rag.evaluate import (
    BM25Index,
    hit_at_k,
    mcnemar_exact,
    ndcg_at_k,
    paired_bootstrap,
    reciprocal_rank,
    rrf,
)


def test_metrics_basic():
    ranked = ["a", "b", "c"]
    assert hit_at_k(ranked, "b", 2) == 1
    assert hit_at_k(ranked, "c", 2) == 0
    assert reciprocal_rank(ranked, "b") == 0.5
    assert math.isclose(ndcg_at_k(ranked, "b", 5), 1 / math.log2(3))


def test_rrf_prefers_consensus():
    fused = rrf([["a", "b", "c"], ["b", "a", "d"]], k=60)
    assert fused[:2] == ["a", "b"] or fused[:2] == ["b", "a"]
    assert "d" in fused


def test_bm25_finds_exact_term():
    index = BM25Index(
        ["c1", "c2"],
        ["星河精密 的 资产负债率 是 45%", "远山能源 的 净利率 是 8%"],
    )
    assert index.search("星河精密 资产负债率", 1) == ["c1"]


def test_paired_statistics_are_deterministic():
    a = [0, 0, 1, 1, 0, 0]
    b = [1, 0, 1, 1, 1, 0]
    result = paired_bootstrap(a, b, samples=200, seed=7)
    assert result["delta"] == 1 / 3
    assert result["ci95"][0] <= result["delta"] <= result["ci95"][1]
    mc = mcnemar_exact(a, b)
    assert mc["b_only"] == 2
    assert mc["a_only"] == 0
    assert 0 <= mc["p_value"] <= 1
