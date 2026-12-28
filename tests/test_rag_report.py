import json
from pathlib import Path

import pytest

from prodbench.rag.report import (
    ReportError,
    build_report,
    compute_metrics,
    main,
    render_markdown,
)

RESULTS = Path(__file__).resolve().parents[1] / "results" / "rag_results.json"


def _load():
    return json.loads(RESULTS.read_text(encoding="utf-8"))


def _row(query_id, hit1=0, hit3=0, hit5=0, mrr=0.0, ndcg=0.0):
    return {
        "query_id": query_id,
        "type": "named",
        "hit@1": hit1,
        "hit@3": hit3,
        "hit@5": hit5,
        "mrr": mrr,
        "ndcg@5": ndcg,
    }


def _mini(results_configs, paired=None):
    return {"configs": results_configs, "paired": paired or {}}


def test_compute_metrics_matches_every_recorded_config():
    results = _load()
    for name, config in results["configs"].items():
        assert compute_metrics(config["per_query"]) == config["metrics"], name


def test_default_report_reproduces_committed_paired_statistics_exactly():
    results = _load()
    report = build_report(results)
    assert report["meta"]["pairs"] == [{"baseline": "hybrid", "candidate": "hybrid_rerank"}]
    assert report["meta"]["metric"] == "recall@5"
    assert report["meta"]["bootstrap_samples"] == 2000
    assert report["meta"]["seed"] == 20261227
    assert report["meta"]["n_queries"] == 200
    assert report["paired"] == results["paired"]


def test_markdown_tables_include_metrics_and_paired_rows():
    report = build_report(_load())
    markdown = render_markdown(report)
    assert "| Config | Recall@1 | Recall@3 | Recall@5 | MRR | nDCG@5 |" in markdown
    assert "| bm25 | 0.4000 | 0.6450 | 0.8500 | 0.5733 | 0.6300 |" in markdown
    assert "| hybrid_rerank | 0.5000 | 0.7500 | 0.9550 | 0.6508 | 0.7229 |" in markdown
    assert (
        "| hybrid | hybrid_rerank | recall@5 | +0.0700 | [0.0350, 0.1100] | "
        "1 | 15 | 16 | 0.000518799 |"
    ) in markdown


def test_cli_stdout_markdown_and_file_outputs(tmp_path, capsys):
    out_dir = tmp_path / "reports"
    main(["--input", str(RESULTS), "--out-dir", str(out_dir)])
    stdout = capsys.readouterr().out
    assert stdout.startswith("# RAG retrieval report")
    assert "| hybrid | hybrid_rerank | recall@5 |" in stdout

    md = (out_dir / "rag_report.md").read_text(encoding="utf-8")
    payload = json.loads((out_dir / "rag_report.json").read_text(encoding="utf-8"))
    assert md == stdout
    stored = _load()
    assert payload["paired"] == stored["paired"]
    for name, config in stored["configs"].items():
        assert payload["metrics"][name] == config["metrics"]

    markdown_out = tmp_path / "only.md"
    json_out = tmp_path / "only.json"
    main(
        [
            "--input",
            str(RESULTS),
            "--markdown-out",
            str(markdown_out),
            "--json-out",
            str(json_out),
            "--quiet",
        ]
    )
    assert capsys.readouterr().out == ""
    assert markdown_out.read_text(encoding="utf-8") == md
    assert json.loads(json_out.read_text(encoding="utf-8")) == payload


def test_custom_pair_k_samples_and_seed():
    results = _load()
    report = build_report(
        results, baseline="bm25", candidates=["dense"], k=1, samples=300, seed=7
    )
    assert report["meta"]["metric"] == "recall@1"
    assert report["meta"]["bootstrap_samples"] == 300
    assert report["meta"]["seed"] == 7
    stat = report["paired"]["bm25_vs_dense"]["recall@1"]
    assert set(stat) == {
        "delta",
        "ci95",
        "bootstrap_samples",
        "a_only",
        "b_only",
        "discordant",
        "p_value",
    }
    assert stat["bootstrap_samples"] == 300
    bm25 = [row["hit@1"] for row in results["configs"]["bm25"]["per_query"]]
    dense = [row["hit@1"] for row in results["configs"]["dense"]["per_query"]]
    assert stat["delta"] == pytest.approx(sum(dense) / 200 - sum(bm25) / 200)
    assert stat["a_only"] == sum(1 for a, b in zip(bm25, dense) if a == 1 and b == 0)
    assert stat["b_only"] == sum(1 for a, b in zip(bm25, dense) if a == 0 and b == 1)
    assert stat["discordant"] == stat["a_only"] + stat["b_only"]
    assert stat["ci95"][0] <= stat["delta"] <= stat["ci95"][1]


def test_multiple_candidates_and_baseline_only_uses_recorded_partners():
    results = _load()
    multi = build_report(results, baseline="hybrid", candidates=["bm25", "hybrid_rerank"])
    assert list(multi["paired"]) == ["hybrid_vs_bm25", "hybrid_vs_hybrid_rerank"]
    baseline_only = build_report(results, baseline="hybrid")
    assert list(baseline_only["paired"]) == ["hybrid_vs_hybrid_rerank"]


def test_rows_are_aligned_by_query_id_not_list_position():
    a = [_row("q1", hit5=0), _row("q2", hit5=1)]
    b = [_row("q2", hit5=1), _row("q1", hit5=1)]
    report = build_report(
        _mini({"a": {"per_query": a}, "b": {"per_query": b}}),
        baseline="a",
        candidates=["b"],
        samples=50,
        seed=1,
    )
    stat = report["paired"]["a_vs_b"]["recall@5"]
    assert stat["delta"] == 0.5
    assert stat["b_only"] == 1 and stat["a_only"] == 0 and stat["discordant"] == 1


def test_mismatched_or_duplicate_query_ids_are_rejected():
    a = [_row("q1", hit5=0), _row("q2", hit5=1)]
    missing = [_row("q1", hit5=0), _row("q3", hit5=1)]
    with pytest.raises(ReportError, match="missing in b"):
        build_report(_mini({"a": {"per_query": a}, "b": {"per_query": missing}}), baseline="a", candidates=["b"])
    duplicate = [_row("q1", hit5=0), _row("q1", hit5=1)]
    with pytest.raises(ReportError, match="duplicate query_id"):
        build_report(_mini({"a": {"per_query": a}, "b": {"per_query": duplicate}}), baseline="a", candidates=["b"])
    different_length = [_row("q1", hit5=0)]
    with pytest.raises(ReportError, match="has 2 queries but b has 1"):
        build_report(_mini({"a": {"per_query": a}, "b": {"per_query": different_length}}), baseline="a", candidates=["b"])


def test_invalid_inputs_raise_report_errors():
    row = _row("q1", hit5=1)
    with pytest.raises(ReportError, match="no 'paired'"):
        build_report(_mini({"a": {"per_query": [row]}}))
    with pytest.raises(ReportError, match="unknown candidate"):
        build_report(_mini({"a": {"per_query": [row]}}), baseline="a", candidates=["nope"])
    with pytest.raises(ReportError, match="with itself"):
        build_report(_mini({"a": {"per_query": [row]}}), baseline="a", candidates=["a"])
    with pytest.raises(ReportError, match="k must be one of"):
        build_report(_mini({"a": {"per_query": [row]}}), baseline="a", candidates=["b"], k=2)
    with pytest.raises(ReportError, match="no per_query"):
        build_report({"configs": {"a": {}, "b": {"per_query": [row]}}}, baseline="a", candidates=["b"])
    with pytest.raises(ReportError, match="per_query is empty"):
        compute_metrics([])
    with pytest.raises(ReportError, match="samples must be positive"):
        build_report(_mini({"a": {"per_query": [row]}, "b": {"per_query": [row]}}), baseline="a", candidates=["b"], samples=0)

    non_binary = _row("q1", hit5=2)
    with pytest.raises(ReportError, match="non-binary hit@5"):
        build_report(_mini({"a": {"per_query": [row]}, "b": {"per_query": [non_binary]}}), baseline="a", candidates=["b"])


def test_cli_reports_bad_input_files_and_arguments(tmp_path, capsys):
    missing = tmp_path / "missing.json"
    with pytest.raises(SystemExit) as exc:
        main(["--input", str(missing)])
    assert exc.value.code == 2
    assert "cannot read input" in capsys.readouterr().err

    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["--input", str(broken)])
    assert "not valid JSON" in capsys.readouterr().err

    with pytest.raises(SystemExit):
        main(["--input", str(RESULTS), "--k", "2"])
    assert "invalid choice" in capsys.readouterr().err

    with pytest.raises(SystemExit):
        main(["--input", str(RESULTS), "--baseline", "hybrid", "--candidate", "ghost"])
    assert "unknown candidate config" in capsys.readouterr().err
