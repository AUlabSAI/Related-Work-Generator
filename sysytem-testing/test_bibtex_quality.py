"""Offline checks for BibTeX provenance and metadata validation."""
from __future__ import annotations

import scholar


class TextResponse:
    def __init__(self, text: str):
        self.text = text


def test_doi_bibtex_takes_precedence_over_stale_arxiv_entry(monkeypatch):
    calls = []
    paper = scholar.Paper(
        "example2024work", "A Matching Work", ["Ada Lovelace"], 2024,
        arxiv_id="2401.00001", doi="10.1234/matching",
        bibtex="@misc{old, title={A Matching Work}, author={Lovelace, Ada}, "
               "year={2024}, eprint={2401.00001}}",
    )

    def cached_get(url, **kwargs):
        calls.append(url)
        return TextResponse(
            "@article{remote, title={A Matching Work}, author={Lovelace, Ada}, "
            "year={2024}, doi={10.1234/matching}}")

    monkeypatch.setattr(scholar, "_cached_get", cached_get)
    monkeypatch.setattr(scholar, "_s2_json_response", lambda *_a, **_k: (_ for _ in ()).throw(
        AssertionError("DOI BibTeX should be used before S2/arXiv")))

    entry = scholar.get_bibtex(paper)

    assert calls == ["https://doi.org/10.1234/matching"]
    assert "doi={10.1234/matching}" in entry
    assert "eprint={2401.00001}" not in entry


def test_mismatched_doi_is_rejected_and_local_entry_uses_record_doi(monkeypatch):
    monkeypatch.setattr(scholar, "_cached_get", lambda *_a, **_k: TextResponse(
        "@article{remote, title={A Matching Work}, author={Lovelace, Ada}, "
        "year={2024}, doi={10.9999/wrong}}"))
    paper = scholar.Paper("example2024work", "A Matching Work", ["Ada Lovelace"], 2024,
                          doi="10.1234/matching")

    entry = scholar.get_bibtex(paper)

    assert "@article{example2024work," in entry
    assert "doi = {10.1234/matching}" in entry
    assert "10.9999/wrong" not in entry


def test_author_mismatch_falls_back_to_record_authors(monkeypatch):
    monkeypatch.setattr(scholar, "_cached_get", lambda *_a, **_k: TextResponse(
        "@article{remote, title={A Matching Work}, author={John Smith}, "
        "year={2024}, doi={10.1234/matching}}"))
    paper = scholar.Paper("example2024work", "A Matching Work", ["Jane Smith"], 2024,
                          doi="10.1234/matching")

    entry = scholar.get_bibtex(paper)

    assert "author = {Jane Smith}" in entry
    assert "John Smith" not in entry


def test_arxiv_entry_with_wrong_eprint_is_rejected(monkeypatch):
    wrong = "@misc{remote, title={A Matching Work}, author={Lovelace, Ada}, " \
            "year={2024}, eprint={2401.99999}}"
    monkeypatch.setattr(scholar, "_s2_json_response", lambda *_a, **_k: {
        "citationStyles": {"bibtex": wrong}})
    monkeypatch.setattr(scholar, "_cached_get", lambda *_a, **_k: TextResponse(wrong))
    paper = scholar.Paper("example2024work", "A Matching Work", ["Ada Lovelace"], 2024,
                          arxiv_id="2401.00001")

    entry = scholar.get_bibtex(paper)

    assert "eprint = {2401.00001}" in entry
    assert "2401.99999" not in entry


def test_sparse_local_entry_omits_unknown_year_and_identifier_fields():
    paper = scholar.Paper("oldwork", "A Work Without Known Date", ["Ada Lovelace"])

    entry = scholar.get_bibtex(paper)

    assert "@misc{oldwork," in entry
    assert "year" not in entry
    assert "doi" not in entry
    assert "arxiv" not in entry.lower()


def test_suspicious_record_author_is_logged_and_paper_still_gets_entry(caplog):
    paper = scholar.Paper("saha2008hybrid", "A Hybrid Approach", [
        "Sujan Kumar Saha", "West Bengal", "Pabitra Mitra"])

    entry = scholar.get_bibtex(paper)

    assert "@misc{saha2008hybrid," in entry
    assert "West Bengal" in entry
    assert "needs review" in caplog.text
