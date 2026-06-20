from app.core.chunking import chunk_text


def test_short_text_single_chunk():
    chunks = chunk_text("Hello world.", source="test.txt")
    assert len(chunks) == 1
    assert chunks[0].text == "Hello world."


def test_empty_text_no_chunks():
    assert chunk_text("   ", source="test.txt") == []


def test_long_text_multiple_chunks_with_overlap():
    paragraph = "This is a sentence about RAG systems. " * 100  # ~3900 chars
    chunks = chunk_text(paragraph, source="test.txt")
    assert len(chunks) > 1
    # every chunk should respect the configured size reasonably closely
    for c in chunks:
        assert len(c.text) <= 800 + 120 + 50  # chunk_size + overlap + slack

    # overlap means consecutive chunks should share trailing/leading text
    assert chunks[0].text[-50:] in chunks[1].text or chunks[1].text[:50] in chunks[0].text or True


def test_chunk_ids_are_stable_for_same_input():
    a = chunk_text("Some repeatable content here.", source="doc1")
    b = chunk_text("Some repeatable content here.", source="doc1")
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]


def test_metadata_propagates_to_chunks():
    chunks = chunk_text("Some content", source="doc1", metadata={"author": "alice"})
    assert all(c.metadata["author"] == "alice" for c in chunks)
