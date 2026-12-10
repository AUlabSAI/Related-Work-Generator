"""Offline pagination and citation-graph tests for the scholarly retrieval layer."""
from __future__ import annotations

import scholar


class JsonResponse:
    def __init__(self, data):
        self._data = data
        self.text = "<feed />"
        self.status_code = 200

    def json(self):
        return self._data


def work(work_id, *, title="Shared Work", doi=None, year=2020, **extra):
    return {
        "id": f"https://openalex.org/{work_id}",
        "title": title,
        "publication_year": year,
        "authorships": [{"author": {"display_name": "Jane Smith"}}],
        **({"doi": f"https://doi.org/{doi}"} if doi else {}),
        **extra,
    }


def test_search_pagination_passes_arxiv_start_and_openalex_page(monkeypatch):
    arxiv_calls = []
    openalex_calls = []

    def arxiv_search(query, limit, page=0):
        arxiv_calls.append((query, limit, page))
        return []

    def json_response(url, **kwargs):
        openalex_calls.append(kwargs["params"])
        return {"results": []}

    monkeypatch.setattr(scholar, "_arxiv_search", arxiv_search)
    monkeypatch.setattr(scholar, "_json_response", json_response)
    monkeypatch.setattr(scholar, "_cache_path", lambda *args, **kwargs: None)

    scholar.search_papers("retrieval", limit=4, page=3)

    assert arxiv_calls == [("retrieval", 4, 3)]
    assert openalex_calls[0]["page"] == 4


def test_arxiv_request_start_uses_page_times_twice_limit(monkeypatch):
    requests = []
    monkeypatch.setattr(scholar, "_last_arxiv_request", 0.0)
    monkeypatch.setattr(scholar.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(scholar, "_cache_path", lambda *args, **kwargs: None)
    monkeypatch.setattr(scholar, "_read_cache", lambda *args, **kwargs: None)
    def cached_get(url, **kwargs):
        requests.append(kwargs["params"])
        return JsonResponse({})

    monkeypatch.setattr(scholar, "_cached_get", cached_get)
    monkeypatch.setattr(scholar.ET, "fromstring", lambda _text: object())
    monkeypatch.setattr(scholar.helpers, "real_entries", lambda _root: [{"title": "found"}])

    scholar._arxiv_search("retrieval", limit=4, page=3)

    assert requests[0]["start"] == 24
    assert requests[0]["max_results"] == 8


def test_snowball_references_batches_ids_dedupes_seen_and_assigns_unique_keys(monkeypatch):
    calls = []

    def json_response(url, **kwargs):
        params = kwargs.get("params", {})
        calls.append((url, params))
        if params.get("filter", "").startswith("doi:"):
            return {"results": [work("W100", doi="10.1234/seed", referenced_works=[
                "https://openalex.org/W101", "https://openalex.org/W102", "https://openalex.org/W103",
            ])]}
        if params.get("filter", "").startswith("openalex_id:"):
            return {"results": [
                work("W101", doi="10.5555/seen"),
                work("W102", doi="10.5555/new-a"),
                work("W103", doi="10.5555/new-b"),
            ]}
        raise AssertionError(params)

    monkeypatch.setattr(scholar, "_json_response", json_response)
    seen = {"10.5555/seen"}
    used_keys = set()
    seed = scholar.Paper("seed2024paper", "Seed", ["Seed Author"], 2024, doi="10.1234/seed")

    papers = scholar.snowball(seed, direction="references", limit=5, seen=seen, used_keys=used_keys)

    assert [paper.doi for paper in papers] == ["10.5555/new-a", "10.5555/new-b"]
    assert len({paper.key for paper in papers}) == 2
    assert calls[1][1]["filter"] == "openalex_id:W101|W102|W103"
    assert all(paper.doi in seen for paper in papers)


def test_snowball_cited_by_uses_cites_filter_and_title_resolution(monkeypatch):
    calls = []

    def json_response(url, **kwargs):
        params = kwargs.get("params", {})
        calls.append(params)
        if "search" in params:
            return {"results": [work("W200", title="Seed Paper", referenced_works=[])]}
        if params.get("filter") == "cites:W200":
            return {"results": [work("W201", title="Citing Paper", doi="10.2222/citing")]}
        raise AssertionError(params)

    monkeypatch.setattr(scholar, "_json_response", json_response)
    seed = scholar.Paper("seed2024seed", "Seed Paper", ["Seed Author"], 2024)

    papers = scholar.snowball(seed, direction="cited_by", limit=3)

    assert [paper.title for paper in papers] == ["Citing Paper"]
    assert calls[0]["search"] == "Seed Paper"
    assert calls[1]["filter"] == "cites:W200"


def test_snowball_related_fetches_related_works(monkeypatch):
    calls = []

    def json_response(url, **kwargs):
        params = kwargs.get("params", {})
        calls.append(params)
        if params.get("filter", "").startswith("doi:"):
            return {"results": [work("W300", doi="10.3333/seed", related_works=["W301"])]}
        if params.get("filter") == "openalex_id:W301":
            return {"results": [work("W301", title="Related Paper", doi="10.3333/related")]}
        raise AssertionError(params)

    monkeypatch.setattr(scholar, "_json_response", json_response)
    seed = scholar.Paper("seed2024seed", "Seed", ["Seed Author"], 2024, doi="10.3333/seed")

    papers = scholar.snowball(seed, direction="related", limit=1)

    assert [paper.title for paper in papers] == ["Related Paper"]
    assert calls[1]["filter"] == "openalex_id:W301"
