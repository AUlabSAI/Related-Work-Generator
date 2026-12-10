"""Search and enrich scholarly papers using arXiv and OpenAlex."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlencode

import init_checks as helpers

logger = logging.getLogger(__name__)
CACHE_DIR = Path(".cache")
CACHE_TTL = 7 * 24 * 60 * 60
EMAIL = os.getenv("CONTACT_EMAIL", "you@example.com")
_cache_lock = threading.Lock()
_arxiv_lock = threading.Lock()
_last_arxiv_request = 0.0
_s2_lock = threading.Lock()
_last_s2_request = 0.0
_s2_open_until = 0.0


@dataclass
class Paper:
    """A scholarly work assembled from public bibliographic APIs."""

    key: str
    title: str
    authors: list[str] = field(default_factory=list)
    year: int | None = None
    abstract: str = ""
    arxiv_id: str = ""
    doi: str = ""
    url: str = ""
    pdf_url: str = ""
    citation_count: int = 0
    bibtex: str = ""
    sources: list[str] = field(default_factory=list)
    has_abstract: bool = False


def _request_key(url: str, params: dict[str, Any] | None,
                 headers: dict[str, Any] | None = None) -> str:
    cache_headers = {k.lower(): v for k, v in (headers or {}).items()
                     if k.lower() not in {"user-agent", "x-api-key"}}
    payload = url + json.dumps(
        {"params": params or {}, "headers": cache_headers},
        sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def _cache_path(url: str, params: dict[str, Any] | None,
                headers: dict[str, Any] | None = None) -> Path:
    return CACHE_DIR / f"{_request_key(url, params, headers)}.json"


def _read_cache(path: Path, url: str, now: float) -> Any | None:
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))
        if now - cached["timestamp"] <= CACHE_TTL:
            return _CachedResponse(cached["status"], cached["text"], cached.get("url", url))
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def _cached_get(url: str, **kwargs: Any) -> Any:
    """GET through the shared retry helper, with a seven-day JSON cache."""
    params = kwargs.get("params")
    headers = kwargs.get("headers")
    path = _cache_path(url, params, headers)
    now = time.time()
    with _cache_lock:
        cached = _read_cache(path, url, now)
        if cached is not None:
            return cached
    response = helpers.get(url, **kwargs)
    record = {"timestamp": now, "status": response.status_code, "text": response.text,
              "url": getattr(response, "url", url)}
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record), encoding="utf-8")
    except OSError as exc:
        logger.warning("Could not write cache %s: %s", path, exc)
    return response


class _CachedResponse:
    """Minimal requests.Response-compatible object restored from cache."""

    def __init__(self, status_code: int, text: str, url: str) -> None:
        self.status_code, self.text, self.url = status_code, text, url

    def json(self) -> Any:
        return json.loads(self.text)


def _json_response(url: str, **kwargs: Any) -> dict[str, Any]:
    response = _cached_get(url, **kwargs)
    return response.json()


def _arxiv_search(query: str, limit: int, page: int = 0) -> list[dict[str, Any]]:
    global _last_arxiv_request
    terms = [t for t in re.findall(r"[A-Za-z0-9]+", query)
             if t.lower() not in helpers.STOP][:8]
    and_query = " AND ".join(f"all:{term}" for term in terms) or f'all:"{query}"'
    phrase_query = f'all:"{query}"'

    def fetch(search_query: str) -> tuple[list[dict[str, Any]], bool]:
        global _last_arxiv_request
        params = {"search_query": search_query, "max_results": limit * 2,
                  "start": page * limit * 2, "sortBy": "relevance"}
        path = _cache_path("https://export.arxiv.org/api/query", params)
        now = time.time()
        with _arxiv_lock:
            with _cache_lock:
                cached = _read_cache(path, "https://export.arxiv.org/api/query", now)
            if cached is not None:
                response = cached
            else:
                wait = 3.0 - (time.monotonic() - _last_arxiv_request)
                if _last_arxiv_request and wait > 0:
                    time.sleep(wait)
                response = _cached_get("https://export.arxiv.org/api/query", params=params)
                _last_arxiv_request = time.monotonic()
        status = getattr(response, "status_code", None)
        successful = isinstance(status, int) and 200 <= status < 300
        return helpers.real_entries(ET.fromstring(response.text)), successful

    result, successful = fetch(and_query)
    if not result and successful and phrase_query != and_query:
        result, _ = fetch(phrase_query)
    return result


def _openalex_abstract(index: dict[str, list[int]] | None) -> str:
    if not index:
        return ""
    words: list[str] = []
    for token, positions in index.items():
        for position in positions:
            if position >= 0:
                while len(words) <= position:
                    words.append("")
                words[position] = token
    return " ".join(word for word in words if word).strip()


def _from_arxiv(item: dict[str, Any]) -> Paper | None:
    if not item.get("title"):
        return None
    aid = helpers.normalize_arxiv_id(item.get("arxiv_id") or "")
    abstract = item.get("abstract", "")
    return Paper(key="", title=item["title"], authors=item.get("authors", []), year=item.get("year"),
                 abstract=abstract, arxiv_id=aid, doi=item.get("doi") or "",
                 url=f"https://arxiv.org/abs/{aid}" if aid else "",
                 pdf_url=item.get("pdf") or (f"https://arxiv.org/pdf/{aid}" if aid else ""),
                 sources=["arxiv"], has_abstract=bool(abstract))


def _from_openalex(item: dict[str, Any]) -> Paper | None:
    title = (item.get("title") or "").strip()
    if not title:
        return None
    authors = [a.get("author", {}).get("display_name", "") for a in item.get("authorships", [])]
    authors = [a for a in authors if a]
    ids = item.get("ids") or {}
    raw_arxiv = ids.get("arxiv") or ""
    doi = re.sub(r"^https://doi\.org/", "", ids.get("doi") or item.get("doi") or "", flags=re.I)
    doi_arxiv = re.match(r"10\.48550/arxiv\.(.+)$", doi, flags=re.I)
    if not raw_arxiv and doi_arxiv:
        raw_arxiv = doi_arxiv.group(1)
    if not raw_arxiv:
        for location in item.get("locations", []) or []:
            landing = location.get("landing_page_url") or ""
            if "arxiv.org/" in landing:
                raw_arxiv = landing
                break
    aid = helpers.normalize_arxiv_id(raw_arxiv) if raw_arxiv else ""
    abstract = _openalex_abstract(item.get("abstract_inverted_index"))
    year = item.get("publication_year")
    return Paper(key="", title=title, authors=authors, year=year, abstract=abstract,
                 arxiv_id=aid, doi=doi, url=item.get("doi") or item.get("id") or "",
                 citation_count=int(item.get("cited_by_count") or 0), sources=["openalex"],
                 has_abstract=bool(abstract))


def _same_paper(a: Paper, b: Paper) -> bool:
    if a.arxiv_id and b.arxiv_id and a.arxiv_id.lower() == b.arxiv_id.lower():
        return True
    if a.doi and b.doi and a.doi.lower() == b.doi.lower():
        return True
    return bool(a.year is not None and b.year is not None and abs(a.year - b.year) <= 1
                and helpers.title_sim(a.title, b.title) > 0.92)


def _merge_paper(target: Paper, incoming: Paper) -> None:
    for attr in ("arxiv_id", "doi", "url", "pdf_url"):
        if not getattr(target, attr) and getattr(incoming, attr):
            setattr(target, attr, getattr(incoming, attr))
    if len(incoming.abstract) > len(target.abstract):
        target.abstract = incoming.abstract
    target.has_abstract = bool(target.abstract)
    if not target.authors and incoming.authors:
        target.authors = incoming.authors
    if target.year is None:
        target.year = incoming.year
    target.citation_count = max(target.citation_count, incoming.citation_count)
    for source in incoming.sources:
        if source not in target.sources:
            target.sources.append(source)


def search_papers(query: str, limit: int = 10, year_min: int | None = None,
                  used_keys: set[str] | None = None, page: int = 0) -> list[Paper]:
    """Search arXiv and OpenAlex, merge duplicates, and rank the results."""
    if not query.strip() or limit <= 0:
        return []
    candidates: list[Paper] = []
    ranked: dict[str, list[Paper]] = {"arxiv": [], "openalex": []}
    for source, fetch, convert in (
        ("arxiv", lambda: _arxiv_search(query, limit, page), _from_arxiv),
        ("openalex", lambda: _json_response("https://api.openalex.org/works", params={
            "search": query, "per-page": max(limit * 2, limit), "page": page + 1, "mailto": EMAIL,
        }).get("results", []), _from_openalex),
    ):
        try:
            records = fetch()
            for record in records:
                paper = convert(record)
                if paper is not None and (year_min is None or paper.year is None or paper.year >= year_min):
                    candidates.append(paper)
                    ranked[source].append(paper)
        except Exception as exc:  # APIs should degrade independently
            logger.warning("%s search failed: %s", source, exc)
    merged: list[Paper] = []
    for paper in candidates:
        match = next((existing for existing in merged if _same_paper(existing, paper)), None)
        if match:
            _merge_paper(match, paper)
        else:
            merged.append(paper)
    current_year = time.gmtime().tm_year
    scores: dict[int, float] = {id(paper): 0.0 for paper in merged}
    for source_papers in ranked.values():
        for rank, source_paper in enumerate(source_papers, start=1):
            match = next((paper for paper in merged if _same_paper(paper, source_paper)), None)
            if match is not None:
                scores[id(match)] += 1.0 / (60 + rank)
    for paper in merged:
        recency = max(0, min(1, ((paper.year or 0) - (current_year - 10)) / 10))
        citations = min(1, math.log1p(max(0, paper.citation_count)) / math.log1p(10000))
        scores[id(paper)] += 0.001 * recency + 0.001 * citations
    merged.sort(key=lambda p: (-scores[id(p)], helpers.norm_title(p.title)))
    key_registry = used_keys if used_keys is not None else set()
    results = merged[:limit]
    for paper in results:
        paper.key = helpers.unique_key(helpers.make_key(_as_helper_dict(paper)), key_registry)
    return results


def _openalex_id(value: str) -> str:
    return value.rstrip("/").rsplit("/", 1)[-1]


def _resolve_openalex_work(paper: Paper) -> dict[str, Any] | None:
    """Resolve a paper to its OpenAlex work, preferring DOI over title search."""
    if paper.url and "openalex.org/works/" in paper.url:
        work_id = _openalex_id(paper.url)
        response = _json_response(f"https://api.openalex.org/works/{work_id}",
                                  params={"mailto": EMAIL})
        return response if response.get("id") else None

    if paper.doi:
        data = _json_response("https://api.openalex.org/works", params={
            "filter": f"doi:https://doi.org/{paper.doi}", "per-page": 5, "mailto": EMAIL,
        })
        results = data.get("results", [])
        if results:
            return results[0]

    data = _json_response("https://api.openalex.org/works", params={
        "search": paper.title, "per-page": 10, "mailto": EMAIL,
    })
    results = data.get("results", [])
    if paper.doi:
        doi = paper.doi.lower().removeprefix("https://doi.org/")
        exact_doi = next((item for item in results
                          if (item.get("doi") or "").lower().removeprefix("https://doi.org/") == doi), None)
        if exact_doi:
            return exact_doi
    return next((item for item in results
                 if helpers.title_sim(item.get("title", ""), paper.title) >= 0.85), None)


def _paper_identities(paper: Paper) -> set[str]:
    return {value.lower() for value in (paper.key, paper.doi, paper.arxiv_id)
            if value}


def snowball(paper: Paper, direction: Literal["references", "cited_by", "related"] = "related",
             limit: int = 10, seen: set[str] | None = None,
             used_keys: set[str] | None = None) -> list[Paper]:
    """Retrieve a paper's references, citing works, or related works from OpenAlex.

    Resolve the input work through its DOI or title, then fetch the selected
    OpenAlex relationship. A caller-owned ``seen`` set may contain paper keys,
    DOIs, or arXiv IDs; discovered identities are added to it. ``used_keys``
    can be shared across calls to keep generated citation keys unique.
    """
    if direction not in {"references", "cited_by", "related"}:
        raise ValueError(f"unsupported snowball direction: {direction}")
    if limit <= 0:
        return []
    work = _resolve_openalex_work(paper)
    if not work:
        return []
    work_id = _openalex_id(work.get("id") or "")
    if not work_id:
        return []

    if direction == "cited_by":
        data = _json_response("https://api.openalex.org/works", params={
            "filter": f"cites:{work_id}", "per-page": limit, "mailto": EMAIL,
        })
        records = data.get("results", [])
    else:
        relation = "referenced_works" if direction == "references" else "related_works"
        work_ids = work.get(relation) or []
        if not work_ids:
            return []
        data = _json_response("https://api.openalex.org/works", params={
            "filter": "openalex_id:" + "|".join(_openalex_id(value) for value in work_ids),
            "per-page": min(limit, len(work_ids)), "mailto": EMAIL,
        })
        records = data.get("results", [])

    seen_ids = {_value.lower() for _value in (seen or set())}
    key_ids = used_keys if used_keys is not None else set()
    key_ids.update(seen_ids)
    papers: list[Paper] = []
    identities: set[str] = set()
    for record in records:
        candidate = _from_openalex(record)
        if candidate is None:
            continue
        base_key = helpers.make_key(_as_helper_dict(candidate)).lower()
        candidate_ids = (_paper_identities(candidate) - {candidate.key.lower()}
                         | {str(record.get("id", "")).lower()})
        if candidate_ids & seen_ids or base_key in seen_ids or candidate_ids & identities:
            continue
        identities.update(candidate_ids)
        candidate.key = helpers.unique_key(helpers.make_key(_as_helper_dict(candidate)), key_ids)
        papers.append(candidate)
        if seen is not None:
            seen.update(candidate_ids)
            seen.add(base_key)
        if len(papers) >= limit:
            break
    return papers


def _as_helper_dict(paper: Paper) -> dict[str, Any]:
    return {"title": paper.title, "authors": paper.authors, "year": paper.year or "", 
            "arxiv_id": paper.arxiv_id, "doi": paper.doi}


def enrich(paper: Paper) -> Paper:
    """Add citation metadata from Semantic Scholar by arXiv ID when available."""
    if not paper.arxiv_id:
        return paper
    headers = {"x-api-key": os.environ["S2_API_KEY"]} if os.getenv("S2_API_KEY") else {}
    try:
        data = _s2_json_response(f"https://api.semanticscholar.org/graph/v1/paper/arXiv:{paper.arxiv_id}",
                                 params={"fields": "title,year,abstract,citationCount,externalIds,citationStyles"},
                                 headers=headers)
    except Exception as exc:
        if "429" not in str(exc):
            logger.warning("Semantic Scholar enrichment failed for %s: %s", paper.arxiv_id, exc)
        return paper
    if not paper.abstract and data.get("abstract"):
        paper.abstract = data["abstract"]
        paper.has_abstract = True
    paper.citation_count = int(data.get("citationCount") or paper.citation_count)
    paper.doi = paper.doi or (data.get("externalIds") or {}).get("DOI", "")
    paper.bibtex = (data.get("citationStyles") or {}).get("bibtex", "") or paper.bibtex
    return paper


def _force_key(entry: str, key: str) -> str:
    return re.sub(r"^(\s*@\w+\s*\{\s*)[^,\s]+", lambda m: m.group(1) + key, entry, count=1)


def _s2_json_response(url: str, **kwargs: Any) -> dict[str, Any]:
    """Make a serialized, throttled Semantic Scholar request with a 429 circuit breaker."""
    global _last_s2_request, _s2_open_until
    with _s2_lock:
        now = time.monotonic()
        if now < _s2_open_until:
            raise RuntimeError("Semantic Scholar circuit open after rate limit")
        wait = 1.1 - (now - _last_s2_request)
        if _last_s2_request and wait > 0:
            time.sleep(wait)
        _last_s2_request = time.monotonic()
        try:
            response = _cached_get(url, _retries=1, **kwargs)
            return response.json()
        except Exception as exc:
            response = getattr(exc, "response", None)
            if "429" in str(exc) or getattr(response, "status_code", None) == 429:
                _s2_open_until = time.monotonic() + 60.0
            raise


def _bibtex_title(entry: str) -> str:
    return _bibtex_field(entry, "title")


def _bibtex_field(entry: str, field_name: str) -> str:
    match = re.search(r"\b" + re.escape(field_name) + r"\s*=\s*", entry, re.I)
    if not match:
        return ""
    start = match.end()
    if start >= len(entry):
        return ""
    opener = entry[start]
    if opener == "{":
        depth = 1
        chars: list[str] = []
        for char in entry[start + 1:]:
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    break
            chars.append(char)
        return "".join(chars).replace("{", "").replace("}", "").strip()
    if opener == '"':
        end = entry.find('"', start + 1)
        return entry[start + 1:end if end >= 0 else None].strip()
    plain = re.match(r"[^\s,}]+", entry[start:])
    return plain.group(0).strip() if plain else ""


def _normalise_identifier(value: str) -> str:
    return re.sub(r"^https?://(?:dx\.)?doi\.org/", "", value.strip(), flags=re.I).rstrip(" .;}").casefold()


def _normalise_arxiv_id(value: str) -> str:
    value = value.strip()
    value = re.sub(r"^https?://arxiv\.org/(?:abs|pdf)/", "", value, flags=re.I)
    value = re.sub(r"^arxiv:", "", value, flags=re.I)
    return value.removesuffix(".pdf").strip(" /{}")


def _bibtex_author_names(entry: str) -> list[str]:
    value = _bibtex_field(entry, "author")
    return [name.strip().strip("{}") for name in re.split(r"\s+and\s+", value, flags=re.I)
            if name.strip()]


def _author_core(name: str) -> set[str]:
    # BibTeX permits both "Given Family" and "Family, Given" orderings. Treat
    # punctuation and initials as formatting, and compare the substantive name
    # tokens so an abbreviated given name can still match the paper metadata.
    words = re.findall(r"[a-z0-9]+", name.casefold())
    return {word for word in words if len(word) > 1 and word not in {"dr", "prof"}}


_AUTHOR_AFFILIATION_CUES = re.compile(
    r"\b(?:university|institute|department|laboratory|college|school|faculty|"
    r"research centre|research center|west bengal)\b", re.I)


def _authors_match(entry: str, authors: list[str]) -> bool:
    bib_authors = _bibtex_author_names(entry)
    if not authors:
        return True
    if not bib_authors or len(bib_authors) != len(authors):
        return False
    if any(_AUTHOR_AFFILIATION_CUES.search(name) for name in [*authors, *bib_authors]):
        return False
    expected = [_author_core(name) for name in authors]
    actual = [_author_core(name) for name in bib_authors]
    if any(not name for name in [*expected, *actual]):
        return False

    # Find a one-to-one author mapping. Requiring a shared non-initial token
    # accepts abbreviated forenames but rejects missing/extra author records.
    def assign(index: int, remaining: set[int]) -> bool:
        if index == len(actual):
            return True
        for candidate in remaining:
            if actual[index] & expected[candidate]:
                if assign(index + 1, remaining - {candidate}):
                    return True
        return False

    return assign(0, set(range(len(expected))))


def _with_doi(entry: str, doi: str) -> str:
    if re.search(r"\bdoi\s*=", entry, re.I):
        return entry
    closing = entry.rstrip().rfind("}")
    if closing < 0:
        return entry
    return entry[:closing].rstrip() + f",\n  doi = {{{doi}}}\n" + entry[closing:]


def _local_bibtex(paper: Paper, key: str) -> str:
    fields: list[tuple[str, str]] = [
        ("title", "{" + helpers.tex_escape(paper.title) + "}"),
        ("author", " and ".join(paper.authors)),
    ]
    if paper.year is not None:
        fields.append(("year", str(paper.year)))
    if paper.doi:
        fields.append(("doi", paper.doi))
    if paper.arxiv_id:
        fields.extend([
            ("eprint", paper.arxiv_id),
            ("archivePrefix", "arXiv"),
            ("url", f"https://arxiv.org/abs/{paper.arxiv_id}"),
        ])
    body = ",\n".join(f"  {name} = {{{value}}}" for name, value in fields)
    entry_type = "article" if paper.doi else "misc"
    return f"@{entry_type}{{{key},\n{body}\n}}"


def get_bibtex(paper: Paper) -> str:
    """Fetch valid BibTeX through trusted API sources, then build locally."""
    key = paper.key or helpers.make_key(_as_helper_dict(paper))
    sources: list[tuple[str, str, dict[str, Any]]] = []
    if paper.bibtex:
        sources.append(("", "cached", {"entry": paper.bibtex}))
    if paper.doi:
        sources.append((f"https://doi.org/{paper.doi}", "doi", {
            "headers": {"Accept": "application/x-bibtex"}}))
    if paper.arxiv_id:
        headers = {"x-api-key": os.environ["S2_API_KEY"]} if os.getenv("S2_API_KEY") else {}
        sources.append((f"https://api.semanticscholar.org/graph/v1/paper/arXiv:{paper.arxiv_id}", "s2", {
            "params": {"fields": "citationStyles"}, "headers": headers,
        }))
    if paper.arxiv_id:
        sources.append((f"https://arxiv.org/bibtex/{paper.arxiv_id}", "arxiv", {}))
    for url, kind, kwargs in sources:
        try:
            if kind == "s2":
                data = _s2_json_response(url, **kwargs)
                entry = (data.get("citationStyles") or {}).get("bibtex", "")
            elif "entry" in kwargs:
                entry = kwargs["entry"]
            else:
                response = _cached_get(url, **kwargs)
                entry = response.text
            entry = _force_key(entry.strip(), key)
            title = _bibtex_title(entry)
            if not (entry and not helpers.validate_bibtex(entry) and title
                    and helpers.title_sim(title, paper.title) >= 0.85
                    and _authors_match(entry, paper.authors)):
                continue

            if paper.doi:
                candidate_doi = _normalise_identifier(_bibtex_field(entry, "doi"))
                expected_doi = _normalise_identifier(paper.doi)
                # A response fetched directly from this DOI's canonical endpoint
                # can omit the DOI field; add the identifier guaranteed by the URL.
                if kind == "doi" and not candidate_doi:
                    entry = _with_doi(entry, paper.doi)
                    candidate_doi = expected_doi
                if candidate_doi != expected_doi:
                    logger.debug("BibTeX DOI mismatch for %s from %s", key, kind)
                    continue
            elif paper.arxiv_id:
                candidate_arxiv = _normalise_arxiv_id(_bibtex_field(entry, "eprint"))
                if candidate_arxiv != _normalise_arxiv_id(paper.arxiv_id):
                    logger.debug("BibTeX arXiv identifier mismatch for %s from %s", key, kind)
                    continue

            paper.bibtex = entry
            return entry
        except Exception as exc:
            logger.debug("BibTeX source %s failed: %s", url, exc)
    suspicious_authors = [name for name in paper.authors if _AUTHOR_AFFILIATION_CUES.search(name)]
    if suspicious_authors:
        logger.warning("BibTeX for %s uses paper-record author metadata that needs review: %s",
                       key, "; ".join(suspicious_authors))
    entry = _local_bibtex(paper, key)
    paper.bibtex = entry
    return entry
