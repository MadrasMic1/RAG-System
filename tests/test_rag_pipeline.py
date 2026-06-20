from app.services.rag_pipeline import _reciprocal_rank_fusion


def _payload(text="chunk text", source="doc1"):
    return {"text": text, "source": source}


def test_fusion_boosts_items_ranked_high_in_both_lists():
    dense = [("a", 0.9, _payload()), ("b", 0.8, _payload()), ("c", 0.7, _payload())]
    bm25 = [("b", 5.0, _payload()), ("a", 4.0, _payload()), ("d", 3.0, _payload())]

    fused = _reciprocal_rank_fusion(dense, bm25, rrf_k=60, top_k=4)
    fused_ids = [f["chunk_id"] for f in fused]

    # "a" and "b" appear near the top of both lists, so they should outrank
    # "c" and "d" which only appear in one list each
    assert fused_ids.index("a") < fused_ids.index("c")
    assert fused_ids.index("b") < fused_ids.index("d")


def test_fusion_respects_top_k():
    dense = [(str(i), 1.0 - i * 0.01, _payload()) for i in range(20)]
    bm25 = []
    fused = _reciprocal_rank_fusion(dense, bm25, rrf_k=60, top_k=5)
    assert len(fused) == 5


def test_fusion_handles_empty_bm25():
    dense = [("a", 0.9, _payload()), ("b", 0.8, _payload())]
    fused = _reciprocal_rank_fusion(dense, [], rrf_k=60, top_k=10)
    assert {f["chunk_id"] for f in fused} == {"a", "b"}
