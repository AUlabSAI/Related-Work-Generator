"""Mocked tests for the scholarly retrieval layer."""
import json
import re

import pytest

import scholar


class Response:
    def __init__(self, text="", data=None, status_code=200):
        self.text = text if text else json.dumps(data) if data is not None else ""
        self._data = data
        self.status_code = status_code
        self.url = "https://example.test"

    def json(self):
        return self._data if self._data is not None else json.loads(self.text)


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(scholar, "CACHE_DIR", tmp_path / ".cache")
    monkeypatch.setattr(scholar, "_last_arxiv_request", 0.0)
    monkeypatch.setattr(scholar.time, "sleep", lambda _: None)


def test_search_merges_arxiv_and_openalex(monkeypatch):
    arxiv = [{"title": "A Retrieval Paper", "authors": ["Ada Lovelace"], "year": 2024,
              "abstract": "Short", "arxiv_id": "2401.00001", "doi": "10.1/x", "pdf": "pdf"}]
    openalex = [{"title": "A Retrieval Paper", "authorships": [{"author": {"display_name": "Ada Lovelace"}}],
                 "publication_year": 2024, "abstract_inverted_index": {"Longer": [0], "abstract": [1]},
                 "ids": {"arxiv": "https://arxiv.org/abs/2401.00001", "doi": "https://doi.org/10.1/x"}}]
    monkeypatch.setattr(scholar, "_arxiv_search", lambda *_: arxiv)
    monkeypatch.setattr(scholar, "_json_response", lambda *_a, **_k: {"results": openalex})
    papers = scholar.search_papers("retrieval")
    assert len(papers) == 1
    assert set(papers[0].sources) == {"arxiv", "openalex"}
    assert papers[0].abstract == "Longer abstract"


def test_openalex_abstract_reconstruction():
    paper = scholar._from_openalex({"title": "Example", "abstract_inverted_index": {
        "This": [0], "is": [1], "an": [2], "abstract.": [3]}, "publication_year": 2020})
    assert paper.abstract == "This is an abstract."


@pytest.mark.parametrize("s2_text", ["429", "invalid"])
def test_bibtex_falls_through_s2(monkeypatch, s2_text):
    calls = []

    def get(url, **kwargs):
        calls.append(url)
        if "semanticscholar" in url:
            if s2_text == "429":
                raise RuntimeError("rate limited 429")
            return Response(data={"citationStyles": {"bibtex": "not bibtex"}})
        if "doi.org" in url:
            return Response("@article{wrong, title={Retrieval}, author={Lovelace, Ada}, year={2024}}")
        raise AssertionError(url)

    monkeypatch.setattr(scholar.helpers, "get", get)
    p = scholar.Paper("ada2024retrieval", "Retrieval", ["Ada Lovelace"], 2024,
                      arxiv_id="2401.00001", doi="10.1234/test")
    result = scholar.get_bibtex(p)
    assert "@article{ada2024retrieval," in result
    assert not scholar.helpers.validate_bibtex(result)
    assert "https://doi.org/10.1234/test" in calls


def test_keys_unique_across_three_same_author_papers(monkeypatch):
    arxiv = [
        {"title": f"Model {i}", "authors": ["Jane Smith"], "year": 2024,
         "arxiv_id": f"2401.0000{i + 1}"}
        for i in range(3)
    ]
    monkeypatch.setattr(scholar, "_arxiv_search", lambda *_: arxiv)
    monkeypatch.setattr(scholar, "_json_response", lambda *_a, **_k: {"results": []})
    papers = scholar.search_papers("model")
    entries = [scholar.get_bibtex(paper) for paper in papers]
    keys = [re.search(r"@\w+\{([^,]+)", entry).group(1) for entry in entries]
    assert len(set(keys)) == 3
    assert keys == [paper.key for paper in papers]


def test_rrf_ranks_papers_found_by_both_sources_first(monkeypatch):
    arxiv = [
        {"title": "Arxiv Only", "authors": ["A One"], "year": 2024, "arxiv_id": "2401.00001"},
        {"title": "Shared Paper", "authors": ["B Two"], "year": 2024, "arxiv_id": "2401.00002"},
    ]
    openalex = [
        {"title": "Shared Paper", "authorships": [{"author": {"display_name": "B Two"}}],
         "publication_year": 2024, "ids": {"arxiv": "https://arxiv.org/abs/2401.00002"}},
        {"title": "OpenAlex Only", "authorships": [{"author": {"display_name": "C Three"}}],
         "publication_year": 2024},
    ]
    monkeypatch.setattr(scholar, "_arxiv_search", lambda *_: arxiv)
    monkeypatch.setattr(scholar, "_json_response", lambda *_a, **_k: {"results": openalex})

    papers = scholar.search_papers("shared", limit=3)

    assert papers[0].title == "Shared Paper"
    assert set(papers[0].sources) == {"arxiv", "openalex"}


def test_arxiv_query_ands_query_terms(monkeypatch):
    seen = {}

    class XmlResponse:
        text = '<feed xmlns="http://www.w3.org/2005/Atom" />'

    def cached_get(url, **kwargs):
        seen.update(kwargs["params"])
        return XmlResponse()

    monkeypatch.setattr(scholar, "_cached_get", cached_get)
    scholar._arxiv_search("retrieval augmented generation", 5)

    query = seen["search_query"].lower()
    assert all(term in query for term in ("retrieval", "augmented", "generation"))
    assert "and" in query


def test_openalex_only_fallback_bibtex_omits_arxiv_fields(monkeypatch):
    monkeypatch.setattr(scholar, "_cached_get", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("offline")))
    paper = scholar.Paper("smith2024retrieval", "Retrieval", ["Jane Smith"], 2024,
                          doi="10.1234/retrieval")

    entry = scholar.get_bibtex(paper)

    assert not scholar.helpers.validate_bibtex(entry)
    assert "arxiv" not in entry.lower()


def test_bibtex_rejects_title_mismatch(monkeypatch):
    monkeypatch.setattr(scholar, "_cached_get", lambda *_a, **_k: Response(
        "@article{remote, title={A Different Paper}, author={Smith, Jane}, year={2024}}"))
    paper = scholar.Paper("smith2024retrieval", "Retrieval Methods", ["Jane Smith"], 2024,
                          doi="10.1234/retrieval")

    entry = scholar.get_bibtex(paper)

    assert "A Different Paper" not in entry
    assert "Retrieval Methods" in entry


def test_s2_circuit_breaker_stops_repeated_requests(monkeypatch):
    calls = []

    def cached_get(url, **kwargs):
        calls.append(url)
        raise RuntimeError("rate limited 429")

    monkeypatch.setattr(scholar, "_cached_get", cached_get)
    for i in range(8):
        scholar.enrich(scholar.Paper(f"smith2024paper{i}", "Paper", ["Jane Smith"], 2024,
                                     arxiv_id=f"2401.{i:05d}"))

    assert len(calls) < 8


def test_doi_links_arxiv_and_openalex_records_for_merge(monkeypatch):
    arxiv = [{"title": "Linked Work", "authors": ["Ada Lovelace"], "year": 2024,
              "arxiv_id": "2401.00001", "doi": "10.1000/linked"}]
    openalex = [{"title": "Linked Work", "authorships": [{"author": {"display_name": "Ada Lovelace"}}],
                 "publication_year": 2024, "ids": {"doi": "https://doi.org/10.1000/linked"}}]
    monkeypatch.setattr(scholar, "_arxiv_search", lambda *_: arxiv)
    monkeypatch.setattr(scholar, "_json_response", lambda *_a, **_k: {"results": openalex})

    papers = scholar.search_papers("linked")

    assert len(papers) == 1
    assert set(papers[0].sources) == {"arxiv", "openalex"}


def test_one_search_source_failure_keeps_other_results(monkeypatch):
    monkeypatch.setattr(scholar, "_arxiv_search", lambda *_: (_ for _ in ()).throw(RuntimeError("offline")))
    monkeypatch.setattr(scholar, "_json_response", lambda *_a, **_k: {"results": [
        {"title": "OpenAlex Result", "authorships": [], "publication_year": 2024},
    ]})

    papers = scholar.search_papers("result")

    assert [paper.title for paper in papers] == ["OpenAlex Result"]
    assert papers[0].sources == ["openalex"]


def test_cache_hit_avoids_second_http_call(monkeypatch):
    calls = []

    def get(url, **kwargs):
        calls.append((url, kwargs))
        return Response(data={"value": 42})

    monkeypatch.setattr(scholar.helpers, "get", get)
    assert scholar._json_response("https://example.test/api", params={"q": "x"}) == {"value": 42}
    assert scholar._json_response("https://example.test/api", params={"q": "x"}) == {"value": 42}
    assert len(calls) == 1


@pytest.mark.live
def test_live_search_and_bibtex():
    papers = scholar.search_papers("retrieval augmented generation", limit=5)
    assert len(papers) >= 3
    for paper in papers:
        assert not scholar.helpers.validate_bibtex(scholar.get_bibtex(paper))
