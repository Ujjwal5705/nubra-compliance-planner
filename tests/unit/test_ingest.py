from ingest.chunk import chunk_page, split_clauses
from ingest.clean import clean_page, repeated_lines


def test_split_clauses_on_numbered_and_lettered_items():
    text = "Intro line\n10.8 Brokers shall do X\nmore of X\nC. Next rule\na) sub item"
    labels = [label for label, _ in split_clauses(text)]
    assert labels == [None, "10.8", "C.", "a)"]


def test_wrapped_lines_and_hyphens_are_rejoined():
    _, text = split_clauses("1. The broker shall regis-\nter the algo\nwith the exchange")[0]
    assert text == "1. The broker shall register the algo with the exchange"


def test_chunks_stay_on_their_page_and_respect_max_size():
    record = {"document": "05_x.pdf", "page": 7, "text": "1. " + "word " * 900, "extraction": "text"}
    chunks = chunk_page(record)
    assert all(c["page"] == 7 and c["document"] == "05_x.pdf" for c in chunks)
    assert all(len(c["text"].split()) <= 380 for c in chunks)
    assert chunks[0]["chunk_id"] == "05#p7#0"


def test_docx_chunks_have_null_page():
    chunks = chunk_page({"document": "06_x.docx", "page": None, "text": "Some criteria", "extraction": "docx"})
    assert chunks[0]["page"] is None and chunks[0]["chunk_id"] == "06#px#0"


def test_letterhead_removed_but_same_words_in_body_kept():
    pages = [f"National Stock Exchange\nPage {i} of 4\nbody {i}\nmore\nmore\nmore\nmore\nend" for i in range(1, 5)]
    drop = repeated_lines(pages)
    cleaned = clean_page("National Stock Exchange\nPage 2 of 4\na\nb\nc\nd\nThe National Stock Exchange rule\ne\nf\ng\nh", drop)
    assert not cleaned.startswith("National")
    assert "The National Stock Exchange rule" in cleaned
    assert "Page 2" not in cleaned


def test_prior_wording_footnote_is_dropped_but_note_kept():
    text = (
        "Body text\n23 Substituted by the Amendment Regulations, 2025. Prior to its substitution, it read as under;\n"
        "(i) old rule text that is no longer law\n24 Omitted by the Amendment Regulations."
    )
    cleaned = clean_page(text)
    assert "old rule text" not in cleaned
    assert "Substituted by the Amendment Regulations" in cleaned
    assert "24 Omitted" in cleaned
