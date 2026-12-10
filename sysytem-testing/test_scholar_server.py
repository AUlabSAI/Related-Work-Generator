"""Offline tests for the scholarly MCP server."""
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

import scholar
import scholar_server


@pytest.fixture(autouse=True)
def clear_session_state():
    scholar_server.registry.clear()
    scholar_server.used_keys.clear()
    yield
    scholar_server.registry.clear()
    scholar_server.used_keys.clear()


def make_paper(key: str, title: str, abstract: str = "Abstract", authors: list[str] | None = None,
               arxiv_id: str | None = None, sources: list[str] | None = None):
    return scholar.Paper(key=key, title=title, authors=authors or ["Ada Lovelace"], year=2024,
                         abstract=abstract, arxiv_id=arxiv_id or f"test-{key}",
                         pdf_url="https://example.test/paper.pdf",
                         sources=sources or ["arxiv"], has_abstract=bool(abstract))


def test_search_papers_populates_registry_and_keys_unique_across_searches(monkeypatch):
    def fake_search(query, limit=10, year_min=None, used_keys=None, page=0):
        key = scholar.helpers.unique_key("smith2024shared", used_keys)
        return [make_paper(key, f"Paper for {query}")]

    monkeypatch.setattr(scholar, "search_papers", fake_search)

    first = scholar_server.search_papers("first topic")
    second = scholar_server.search_papers("second topic")

    assert first[0]["key"] != second[0]["key"]
    assert set(scholar_server.registry) == {first[0]["key"], second[0]["key"]}


def test_get_bibtex_unknown_key_has_clear_error():
    with pytest.raises(ValueError, match=r"unknown key: missing, call search_papers first"):
        scholar_server.get_bibtex("missing")


def test_build_bib_preserves_order_and_deduplicates(monkeypatch):
    scholar_server.registry.update({
        "a": make_paper("a", "First"),
        "b": make_paper("b", "Second"),
    })
    monkeypatch.setattr(scholar, "get_bibtex", lambda paper: f"@misc{{{paper.key}}}")

    bib = scholar_server.build_bib(["b", "a", "b"])

    assert bib == "@misc{b}\n\n@misc{a}"


def test_check_citations_flags_unknown_and_parses_comma_group():
    scholar_server.registry.update({"a": make_paper("a", "First"), "b": make_paper("b", "Second")})

    result = scholar_server.check_citations(r"Use \citep{a, b, fabricated}.")

    assert result == {
        "cited": ["a", "b", "fabricated"],
        "unknown": ["fabricated"],
        "uncited_in_registry": [],
    }


def test_search_output_is_compact_under_eight_kilobytes(monkeypatch):
    papers = [make_paper(f"smith2024paper{i}", f"Paper {i}", "x" * 1200,
                         [f"Author {j}" for j in range(8)]) for i in range(10)]
    monkeypatch.setattr(scholar, "search_papers", lambda *args, **kwargs: papers)

    result = scholar_server.search_papers("topic", limit=10)

    assert len(json.dumps(result).encode("utf-8")) < 8 * 1024
    assert all(len(paper["abstract"]) <= 400 for paper in result)
    assert all(paper["authors"][-1] == "et al." for paper in result)


def test_stdio_client_lists_exactly_five_tools():
    async def run_client():
        server_file = Path(__file__).with_name("scholar_server.py")
        params = StdioServerParameters(
            command=sys.executable,
            args=[str(server_file)],
            cwd=str(server_file.parent),
            env=os.environ.copy(),
        )
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                listed = await session.list_tools()
                return [tool.name for tool in listed.tools]

    names = asyncio.run(run_client())

    assert names == ["search_papers", "snowball", "get_paper", "get_bibtex", "build_bib", "check_citations"]


def test_search_reuses_registered_paper_key_across_searches(monkeypatch):
    results = {
        "first": [make_paper("first-key", "Same Paper", arxiv_id="2401.00001")],
        "second": [make_paper("second-key", "Same Paper", arxiv_id="2401.00001")],
    }
    monkeypatch.setattr(scholar, "search_papers", lambda query, **kwargs: results[query])

    first = scholar_server.search_papers("first")
    second = scholar_server.search_papers("second")

    assert len(scholar_server.registry) == 1
    assert first[0]["key"] == second[0]["key"] == "first-key"


def test_search_merges_longer_abstract_and_sources(monkeypatch):
    results = {
        "first": [make_paper("first-key", "Same Paper", "short", arxiv_id="2401.00001")],
        "second": [make_paper("second-key", "Same Paper", "a longer abstract",
                               arxiv_id="2401.00001", sources=["openalex"])],
    }
    monkeypatch.setattr(scholar, "search_papers", lambda query, **kwargs: results[query])

    scholar_server.search_papers("first")
    merged = scholar_server.search_papers("second")

    registered = scholar_server.registry["first-key"]
    assert registered.abstract == "a longer abstract"
    assert set(registered.sources) == {"arxiv", "openalex"}
    assert merged[0]["abstract"] == "a longer abstract"


def test_search_registers_new_second_result_with_unique_key(monkeypatch):
    first_paper = make_paper("shared-key", "Shared", arxiv_id="2401.00001")
    duplicate = make_paper("duplicate-key", "Shared", arxiv_id="2401.00001")
    new_paper = make_paper("new-key", "New Work", arxiv_id="2401.00002")
    results = {"first": [first_paper], "second": [duplicate, new_paper]}
    monkeypatch.setattr(scholar, "search_papers", lambda query, **kwargs: results[query])

    scholar_server.search_papers("first")
    second = scholar_server.search_papers("second")

    assert len(scholar_server.registry) == 2
    assert second[0]["key"] == "shared-key"
    assert second[1]["key"] == "new-key"
    assert len({item["key"] for item in second}) == len(second)
