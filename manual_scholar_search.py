"""Search scholarly sources and print results for manual relevance review."""
from __future__ import annotations

import argparse

import scholar


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Search arXiv and OpenAlex, then inspect paper results manually."
    )
    parser.add_argument("query", help="Research topic or search phrase")
    parser.add_argument("--limit", type=int, default=5, help="Maximum results to show (default: 5)")
    args = parser.parse_args()

    papers = scholar.search_papers(args.query, limit=args.limit)
    if not papers:
        print("No papers found.")
        return

    for i, paper in enumerate(papers, 1):
        print(f"\n{i}. {paper.title} ({paper.year or 'year unknown'})")
        print(f"Authors: {', '.join(paper.authors) or 'unknown'}")
        print(f"Sources: {', '.join(paper.sources) or 'unknown'}")
        print(f"URL: {paper.url or paper.pdf_url or 'unavailable'}")
        print(f"Abstract: {paper.abstract or 'unavailable'}")


if __name__ == "__main__":
    main()
