from prodbench.rag.generate import build_dataset


def test_dataset_shape_and_qrels():
    data = build_dataset(4)
    assert len(data["docs"]) == 4
    assert len(data["chunks"]) == 40
    assert len(data["queries"]) == 20
    assert len(data["qrels"]) == 20
    chunk_ids = {c["chunk_id"] for c in data["chunks"]}
    query_ids = {q["query_id"] for q in data["queries"]}
    assert len(query_ids) == 20
    assert all(q["chunk_id"] in chunk_ids for q in data["queries"])
    assert all(r["chunk_id"] in chunk_ids for r in data["qrels"])
    assert {q["type"] for q in data["queries"]} == {"named", "descriptor"}


def test_descriptor_queries_use_synonyms_not_company_name():
    data = build_dataset(4)
    descriptors = [q for q in data["queries"] if q["type"] == "descriptor"]
    assert descriptors
    for query in descriptors:
        assert "那家做" in query["query"]
        assert query["query"].startswith("那家做")
