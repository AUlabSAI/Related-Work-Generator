"""MCP stdio server exposing scholarly search and citation utilities."""
from __future__ import annotations

import json
import logging
import re
import sys
from typing import Any, Literal

from mcp.server.fastmcp import FastMCP

import scholar

logging.basicConfig(stream=sys.stderr, level=logging.INFO)
logger = logging.getLogger(__name__)

mcp = FastMCP("scholar-server", instructions=(
    "Search scholarly papers, inspect full records, retrieve BibTeX, and check citations. "
    "Search results are registered by citation key for later tool calls."
))

# These collections live for the lifetime of the stdio server session.
registry: dict[str, scholar.Paper] = {}
used_keys: set[str] = set()


def _require_paper(key: str) -> scholar.Paper:
    try:
        return registry[key]
    except KeyError:
        raise ValueError(f"unknown key: {key}, call search_papers first") from None


def _paper_record(paper: scholar.Paper, *, compact: bool) -> dict[str, Any]:
    authors = paper.authors
    if compact and len(authors) > 5:
        authors = [*authors[:5], "et al."]
    abstract = paper.abstract
    if compact:
        abstract = abstract[:400]
    return {
        "key": paper.key,
        "title": paper.title,
        "authors": authors,
        "year": paper.year,
        "abstract": abstract,
        "arxiv_id": paper.arxiv_id,
        "doi": paper.doi,
        "citation_count": paper.citation_count,
        "sources": paper.sources,
        "has_abstract": paper.has_abstract,
        **({"pdf_url": paper.pdf_url} if not compact else {}),
    }


@mcp.tool()
def search_papers(query: str, limit: int = 10, year_min: int | None = None,
                  page: int = 0) -> list[dict[str, Any]]:
    """Search arXiv and OpenAlex for papers relevant to a topic.

    Results are ranked and registered by unique citation key for use with the
    other tools. Abstracts are shortened to 400 characters here; call
    get_paper(key) to retrieve a full abstract. Use year_min to restrict the
    earliest publication year and limit to control result count.
    """
    papers = scholar.search_papers(query, limit=limit, year_min=year_min,
                                   used_keys=used_keys, page=page)
    response: list[dict[str, Any]] = []
    returned_keys: set[str] = set()
    for paper in papers:
        existing = next((registered for registered in registry.values()
                          if scholar._same_paper(registered, paper)), None)
        if existing is not None:
            scholar._merge_paper(existing, paper)
            paper = existing
        else:
            registry[paper.key] = paper
        if paper.key not in returned_keys:
            response.append(_paper_record(paper, compact=True))
            returned_keys.add(paper.key)
    return response


@mcp.tool()
def snowball(key: str, direction: Literal["references", "cited_by", "related"] = "related",
             limit: int = 10) -> list[dict[str, Any]]:
    """Find papers linked to a registered paper through OpenAlex.

    Choose references to find works cited by this paper, cited_by to find works
    that cite it, or related to find OpenAlex's related works. Results are added
    to the session registry and receive unique citation keys. Their abstracts
    are shortened to 400 characters; call get_paper(key) for a full record.
    """
    paper = _require_paper(key)
    seen = set(registry)
    for known in registry.values():
        seen.update(value for value in (known.doi, known.arxiv_id) if value)
    papers = scholar.snowball(paper, direction=direction, limit=limit,
                              seen=seen, used_keys=used_keys)
    for found in papers:
        registry[found.key] = found
    return [_paper_record(found, compact=True) for found in papers]


@mcp.tool()
def get_paper(key: str) -> dict[str, Any]:
    """Retrieve a registered paper's full record and abstract by citation key.

    This may enrich the record with citation metadata from Semantic Scholar.
    First call search_papers to register the key. Unknown keys raise an error.
    """
    paper = scholar.enrich(_require_paper(key))
    return _paper_record(paper, compact=False)


@mcp.tool()
def get_bibtex(key: str) -> str:
    """Return a validated BibTeX citation for a registered paper key."""
    return scholar.get_bibtex(_require_paper(key))


@mcp.tool()
def build_bib(keys: list[str]) -> str:
    """Build one BibTeX bibliography from registered keys, preserving order.

    Duplicate keys are included only once. Any unknown key raises an error
    listing all missing keys instead of silently omitting entries.
    """
    unique_keys = list(dict.fromkeys(keys))
    unknown = [key for key in unique_keys if key not in registry]
    if unknown:
        raise ValueError("unknown key(s): " + ", ".join(unknown))
    return "\n\n".join(scholar.get_bibtex(registry[key]) for key in unique_keys)


@mcp.tool()
def check_citations(draft: str) -> dict[str, list[str]]:
    r"""Check LaTeX citation keys in a draft against the current registry.

    Recognizes commands such as cite, citep, citet, and citealp, including
    comma-separated keys. Returns cited keys, fabricated/unknown keys, and
    registered keys that the draft does not cite. This is a local code check;
    it does not make network calls or use an LLM.
    """
    cited: list[str] = []
    pattern = re.compile(r"\\cite[a-zA-Z]*\*?(?:\s*\[[^\]]*\]){0,2}\s*\{([^}]*)\}")
    for group in pattern.findall(draft):
        for key in (part.strip() for part in group.split(",")):
            if key and key not in cited:
                cited.append(key)
    unknown = [key for key in cited if key not in registry]
    cited_set = set(cited)
    uncited = [key for key in registry if key not in cited_set]
    return {"cited": cited, "unknown": unknown, "uncited_in_registry": uncited}


@mcp.resource("registry://papers", name="Paper registry",
              description="Citation keys and titles registered by search_papers in this session.",
              mime_type="application/json")
def papers_registry() -> str:
    """List the registered citation keys and their paper titles."""
    return json.dumps([{"key": key, "title": paper.title} for key, paper in registry.items()],
                      ensure_ascii=False)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
