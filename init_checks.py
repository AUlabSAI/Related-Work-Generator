"""
preflight.py - sanity checks for the related-work agent's retrieval layer.

Run:   pip install requests && python preflight.py
       python preflight.py --offline     (only the local-logic checks)
Optional env vars: S2_API_KEY (Semantic Scholar key, avoids 429s), CONTACT_EMAIL
"""
import os
import re
import sys
import time
import unicodedata
import xml.etree.ElementTree as ET
from difflib import SequenceMatcher

import requests

EMAIL = os.getenv("CONTACT_EMAIL", "you@example.com")
UA = {"User-Agent": f"related-work-agent-preflight/0.1 (mailto:{EMAIL})"}
TIMEOUT = 20
ATOM = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}

KNOWN_ID = "1706.03762"
KNOWN_TITLE = "Attention Is All You Need"
KNOWN_DOI = "10.1038/nature14539"

shared = {}  # results passed between checks


class Skip(Exception):
    pass


# ----------------------------------------------------------------- helpers
def get(url, **kw):
    """GET with retries/backoff on 429/5xx."""
    extra = kw.pop("headers", {})
    retries = max(1, int(kw.pop("_retries", 3)))
    r = None
    for i in range(retries):
        r = requests.get(url, headers={**UA, **extra}, timeout=TIMEOUT, **kw)
        if r.status_code not in (429, 500, 502, 503):
            break
        time.sleep(2 ** (i + 1))
    if r.status_code == 429:
        raise Skip("rate limited (429) - add an API key / retry later")
    r.raise_for_status()
    return r


def normalize_arxiv_id(s):
    s = s.strip()
    s = re.sub(r"^https?://arxiv\.org/(abs|pdf)/", "", s)
    s = re.sub(r"\.pdf$", "", s)
    s = re.sub(r"^arxiv:", "", s, flags=re.I)
    return re.sub(r"v\d+$", "", s)


def norm_title(t):
    t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9 ]", "", t.lower()).strip()


def title_sim(a, b):
    return SequenceMatcher(None, norm_title(a), norm_title(b)).ratio()


def ascii_part(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Za-z0-9]", "", s).lower()


STOP = {"a", "an", "the", "on", "of", "for", "and", "in", "to", "with", "is", "are"}


def make_key(p):
    last = p["authors"][0].split()[-1] if p["authors"] else "anon"
    word = next((w for w in re.findall(r"[A-Za-z0-9]+", p["title"])
                 if w.lower() not in STOP), "paper")
    return f"{ascii_part(last)}{p['year']}{ascii_part(word)}"


def unique_key(key, used):
    if key not in used:
        used.add(key)
        return key
    for suffix in "bcdefghijklmnopqrstuvwxyz":
        if key + suffix not in used:
            used.add(key + suffix)
            return key + suffix
    raise ValueError("too many collisions")


def tex_escape(s):
    for ch in "&%$#_":
        s = s.replace(ch, "\\" + ch)
    return s


def build_bibtex(p, key=None):
    key = key or make_key(p)
    fields = {
        "title": "{" + tex_escape(p["title"]) + "}",
        "author": " and ".join(p["authors"]),
        "year": str(p["year"]),
        "eprint": p["arxiv_id"],
        "archivePrefix": "arXiv",
        "url": f"https://arxiv.org/abs/{p['arxiv_id']}",
    }
    if p.get("doi"):
        fields["doi"] = p["doi"]
    body = ",\n".join(f"  {k} = {{{v}}}" for k, v in fields.items())
    return f"@article{{{key},\n{body}\n}}"


def validate_bibtex(entry):
    problems = []
    if not re.match(r"\s*@(\w+)\s*\{\s*([^,\s]+)\s*,", entry):
        return ["no valid '@type{key,' header"]
    depth = 0
    for ch in entry:
        depth += (ch == "{") - (ch == "}")
        if depth < 0:
            break
    if depth != 0:
        problems.append("unbalanced braces")
    required = ["title", "author"]
    if not re.search(r"^\s*@misc\b", entry, re.I):
        required.append("year")
    for f in required:
        if not re.search(rf"\b{f}\s*=", entry, re.I):
            problems.append(f"missing {f}")
    return problems


def arxiv_query(params):
    time.sleep(3)  # arXiv API etiquette: max 1 request / 3 s
    r = get("https://export.arxiv.org/api/query", params=params)
    return ET.fromstring(r.text)


def parse_entry(e):
    def g(p):
        return (e.findtext(p, namespaces=ATOM) or "").strip()
    published = g("a:published")
    return {
        "arxiv_id": normalize_arxiv_id(g("a:id")),
        "title": " ".join(g("a:title").split()),
        "abstract": " ".join(g("a:summary").split()),
        "authors": [(a.findtext("a:name", namespaces=ATOM) or "").strip()
                    for a in e.findall("a:author", ATOM)],
        "year": int(published[:4]) if published else None,
        "doi": g("arxiv:doi"),
        "pdf": next((l.get("href") for l in e.findall("a:link", ATOM)
                     if l.get("title") == "pdf"), None),
    }


def real_entries(root):
    out = []
    for e in root.findall("a:entry", ATOM):
        if "/api/errors" in (e.findtext("a:id", namespaces=ATOM) or ""):
            continue
        out.append(parse_entry(e))
    return out


# ------------------------------------------------------------ online checks
def arxiv_search():
    papers = real_entries(arxiv_query(
        {"search_query": 'all:"retrieval augmented generation"',
         "max_results": 5, "sortBy": "relevance"}))
    assert papers, "no results"
    for p in papers:
        missing = [k for k in ("arxiv_id", "title", "abstract", "authors", "year") if not p[k]]
        assert not missing, f"entry missing fields: {missing}"
    shared["arxiv_search"] = papers
    return "PASS", f"{len(papers)} results, first: {papers[0]['title'][:60]!r}"


def arxiv_lookup():
    papers = real_entries(arxiv_query({"id_list": KNOWN_ID}))
    assert len(papers) == 1, f"expected 1 entry, got {len(papers)}"
    p = papers[0]
    assert title_sim(p["title"], KNOWN_TITLE) > 0.9, f"title mismatch: {p['title']}"
    assert p["arxiv_id"] == KNOWN_ID, f"id normalisation gave {p['arxiv_id']}"
    shared["arxiv_known"] = p
    return "PASS", f"{p['title']} ({p['year']}), {len(p['authors'])} authors, pdf={bool(p['pdf'])}"


def arxiv_bad_id():
    papers = real_entries(arxiv_query({"id_list": "0000.00000"}))
    assert not papers, "invalid id returned a real paper"
    return "PASS", "invalid id handled (no real entries)"


def arxiv_bibtex_endpoint():
    r = get(f"https://arxiv.org/bibtex/{KNOWN_ID}")
    text = r.text.strip()
    assert text.startswith("@"), f"not BibTeX: {text[:60]!r}"
    problems = validate_bibtex(text)
    assert not problems, problems
    return "PASS", "arxiv.org/bibtex/<id> works (still prefer building locally)"


def s2_by_arxiv_id():
    headers = {"x-api-key": os.environ["S2_API_KEY"]} if os.getenv("S2_API_KEY") else {}
    r = get(f"https://api.semanticscholar.org/graph/v1/paper/arXiv:{KNOWN_ID}",
            params={"fields": "title,year,authors,externalIds,citationCount,citationStyles"},
            headers=headers)
    d = r.json()
    shared["s2_known"] = d
    bib = (d.get("citationStyles") or {}).get("bibtex", "")
    assert bib.startswith("@"), "no bibtex in citationStyles"
    problems = validate_bibtex(bib)
    assert not problems, problems
    return "PASS", f"citations={d.get('citationCount')}, bibtex ok, ids={list(d['externalIds'])[:4]}"


def s2_search():
    headers = {"x-api-key": os.environ["S2_API_KEY"]} if os.getenv("S2_API_KEY") else {}
    r = get("https://api.semanticscholar.org/graph/v1/paper/search",
            params={"query": "retrieval augmented generation", "limit": 5,
                    "fields": "title,year,abstract,externalIds"}, headers=headers)
    data = r.json().get("data", [])
    assert data, "no results"
    no_abs = sum(1 for d in data if not d.get("abstract"))
    return "PASS", f"{len(data)} results, {no_abs} without abstract (expect some)"


def crossref_doi_bibtex():
    r = get(f"https://doi.org/{KNOWN_DOI}", headers={"Accept": "application/x-bibtex"})
    text = r.text.strip()
    assert text.startswith("@"), f"not BibTeX: {text[:60]!r}"
    problems = validate_bibtex(text)
    assert not problems, problems
    return "PASS", "DOI content negotiation gives BibTeX"


def openalex_search():
    r = get("https://api.openalex.org/works",
            params={"search": "retrieval augmented generation", "per-page": 3, "mailto": EMAIL})
    res = r.json().get("results", [])
    assert res, "no results"
    return "PASS", f"{len(res)} results, first: {res[0].get('title','')[:60]!r}"


def cross_source_consistency():
    if "arxiv_known" not in shared or "s2_known" not in shared:
        raise Skip("needs arxiv_lookup and s2_by_arxiv_id to pass first")
    a, s = shared["arxiv_known"], shared["s2_known"]
    sim = title_sim(a["title"], s["title"])
    assert sim > 0.9, f"title similarity {sim:.2f}"
    assert abs(a["year"] - s["year"]) <= 1, f"year {a['year']} vs {s['year']}"
    return "PASS", f"title sim {sim:.2f}, year {a['year']} vs {s['year']}"


def built_bibtex_from_live_data():
    if "arxiv_known" not in shared:
        raise Skip("needs arxiv_lookup to pass first")
    entry = build_bibtex(shared["arxiv_known"])
    problems = validate_bibtex(entry)
    assert not problems, problems
    return "PASS", f"key={make_key(shared['arxiv_known'])}"


# ----------------------------------------------------------- offline checks
def id_normalisation():
    cases = {
        "arXiv:1706.03762v5": "1706.03762",
        "https://arxiv.org/abs/1706.03762v2": "1706.03762",
        "https://arxiv.org/pdf/1706.03762.pdf": "1706.03762",
        "http://arxiv.org/abs/hep-th/9901001v1": "hep-th/9901001",
    }
    for raw, want in cases.items():
        got = normalize_arxiv_id(raw)
        assert got == want, f"{raw} -> {got}, wanted {want}"
    return "PASS", f"{len(cases)} id formats normalise correctly"


def dedup_titles():
    assert title_sim("Attention Is All You Need", "attention is all you need.") > 0.95
    assert title_sim("Attention Is All You Need", "BERT: Pre-training of Deep Bidirectional Transformers") < 0.5
    return "PASS", "same title matches, different titles don't"


def key_generation():
    p = {"authors": ["Łukasz Kaiser"], "year": 2017, "title": "The Attention Mechanism"}
    k = make_key(p)
    assert k == "kaiser2017attention", k
    used = set()
    keys = [unique_key(k, used) for _ in range(3)]
    assert len(set(keys)) == 3, keys
    return "PASS", f"{k}, collisions -> {keys[1:]}"


def tex_escaping():
    p = {"authors": ["A B"], "year": 2020, "title": "R&D: 100% of A_B", "arxiv_id": "2001.00001"}
    entry = build_bibtex(p)
    assert r"R\&D" in entry and r"100\%" in entry and r"A\_B" in entry, entry
    assert not validate_bibtex(entry)
    return "PASS", "special characters escaped, entry valid"


def validator_catches_bad_bibtex():
    assert validate_bibtex("@article{k, title = {x}, author = {y}")  # unbalanced
    assert validate_bibtex("@article{k,\n title = {x}\n}")           # missing fields
    assert validate_bibtex("not bibtex")
    return "PASS", "malformed entries are rejected"


def citation_guard():
    allowed = {"vaswani2017attention", "kaiser2017attention"}
    draft = r"Transformers \cite{vaswani2017attention} and \citep{madeup2023fake, kaiser2017attention}."
    cited = set()
    for grp in re.findall(r"\\cite[a-z]*\{([^}]*)\}", draft):
        cited |= {k.strip() for k in grp.split(",")}
    bad = cited - allowed
    assert bad == {"madeup2023fake"}, bad
    return "PASS", f"fabricated key caught: {sorted(bad)}"


ONLINE = [
    ("arXiv: keyword search", arxiv_search),
    ("arXiv: lookup by ID", arxiv_lookup),
    ("arXiv: invalid ID handled", arxiv_bad_id),
    ("arXiv: official BibTeX endpoint", arxiv_bibtex_endpoint),
    ("Semantic Scholar: by arXiv ID + BibTeX", s2_by_arxiv_id),
    ("Semantic Scholar: search", s2_search),
    ("Crossref/DOI: BibTeX via content negotiation", crossref_doi_bibtex),
    ("OpenAlex: search", openalex_search),
    ("Cross-source: arXiv vs S2 agree", cross_source_consistency),
    ("BibTeX: built locally from live arXiv data", built_bibtex_from_live_data),
]
OFFLINE = [
    ("arXiv ID normalisation", id_normalisation),
    ("Title dedup similarity", dedup_titles),
    ("Citation-key generation + collisions", key_generation),
    ("LaTeX escaping in built BibTeX", tex_escaping),
    ("BibTeX validator rejects bad entries", validator_catches_bad_bibtex),
    ("Citation guard catches fabricated keys", citation_guard),
]


def main():
    checks = OFFLINE if "--offline" in sys.argv else ONLINE + OFFLINE
    counts = {"PASS": 0, "FAIL": 0, "SKIP": 0}
    for name, fn in checks:
        t = time.time()
        try:
            status, detail = fn()
        except Skip as e:
            status, detail = "SKIP", str(e)
        except Exception as e:  # noqa: BLE001
            status, detail = "FAIL", f"{type(e).__name__}: {e}"
        counts[status] += 1
        print(f"[{status}] {name} ({time.time() - t:.1f}s) {detail}")
    print(f"\n{counts['PASS']} passed, {counts['FAIL']} failed, {counts['SKIP']} skipped")
    sys.exit(1 if counts["FAIL"] else 0)


if __name__ == "__main__":
    main()
