"""
CLI entry point for job_matcher.

Usage:
    python -m job_matcher search "Working Student AI Engineer" --location Germany
    python -m job_matcher search "Fuel Cell Engineer" "Hydrogen Safety" --location Germany --pages 3
    python -m job_matcher demo
"""

import argparse
import csv
import sys
import io
from typing import List

from job_matcher.matcher import HybridJobMatcher
from job_matcher.scraper import scrape_linkedin


def cmd_search(args: argparse.Namespace) -> None:
    """Scrape LinkedIn and rank results with hybrid matcher."""
    # Fix Windows unicode output
    if sys.platform == "win32":
        sys.stdout = io.TextIOWrapper(
            sys.stdout.buffer, encoding="utf-8", errors="replace"
        )

    keywords: List[str] = args.keywords
    location: str = args.location
    pages: int = args.pages
    threshold: float = args.threshold
    output: str = args.output

    # LinkedIn filters
    date_map = {"24h": "r86400", "week": "r604800", "month": "r2592000"}
    filters = {}
    if args.date_posted:
        filters["f_TPR"] = date_map[args.date_posted]

    print("Loading embedding model...")
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(HybridJobMatcher.DEFAULT_MODEL)
    print("Model loaded.\n")

    all_results = []

    for idx, keyword in enumerate(keywords, 1):
        print("=" * 80)
        print(f"[{idx}/{len(keywords)}] Scraping: \"{keyword}\" in {location}")
        print("=" * 80)

        # Scrape
        raw_jobs = scrape_linkedin(
            keyword=keyword,
            location=location,
            max_pages=pages,
            filters=filters,
        )
        print(f"\n  Scraped {len(raw_jobs)} jobs\n")

        if not raw_jobs:
            print("  No jobs found. Skipping.\n")
            continue

        # Build matcher
        titles = [j["Title"] for j in raw_jobs]
        matcher = HybridJobMatcher(
            npmi_threshold=0.25,
            min_phrase_freq=2,
            weights=HybridJobMatcher.DEFAULT_WEIGHTS,
        )
        matcher._embed_model = model  # reuse loaded model
        matcher.fit(titles)

        # Show discovered phrases
        phrases = matcher.discovered_phrases
        if phrases:
            print(f"  Discovered {len(phrases)} compound phrases:")
            for (w1, w2), npmi in list(phrases.items())[:8]:
                print(f"    '{w1} {w2}' -> NPMI={npmi}")
            print()

        # Match
        results = matcher.search(keyword, top_k=min(15, len(raw_jobs)))

        # Display
        print(f"  {'#':<3} {'Score':>6} {'Cov':>5} {'Dom':>5} {'Emb':>5}  Title")
        print(f"  {'-'*90}")

        used = set()
        for rank, r in enumerate(results, 1):
            if r.combined < threshold:
                break
            for ji, j in enumerate(raw_jobs):
                if ji not in used and j["Title"] == r.title:
                    used.add(ji)
                    t = j["Title"][:60]
                    c = j["Company"][:25]
                    loc = j["Location"][:35]
                    print(
                        f"  {rank:<3} {r.combined:>6.3f} {r.coverage:>5.2f} "
                        f"{r.domain:>5.2f} {r.embedding:>5.2f}  {t}"
                    )
                    print(f"      -> {c} | {loc}")
                    all_results.append({
                        "Query": keyword,
                        "Score": round(r.combined, 4),
                        "Coverage": round(r.coverage, 4),
                        "Domain": round(r.domain, 4),
                        "Embedding": round(r.embedding, 4),
                        "Title": j["Title"],
                        "Company": j["Company"],
                        "Location": j["Location"],
                        "Date Posted": j["Date Posted"],
                        "Link": j["Link"],
                    })
                    break
        print()

    # Save CSV
    if all_results:
        if not output:
            safe = keywords[0].replace(" ", "_")[:25]
            output = f"output/matched_{safe}.csv"

        fieldnames = [
            "Query", "Score", "Coverage", "Domain", "Embedding",
            "Title", "Company", "Location", "Date Posted", "Link",
        ]
        with open(output, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_results)

        print("=" * 80)
        print(f"Saved {len(all_results)} matched jobs to: {output}")
    else:
        print("No results found for any query.")


def cmd_demo(args: argparse.Namespace) -> None:
    """Run demo with a built-in corpus."""
    if sys.platform == "win32":
        sys.stdout = io.TextIOWrapper(
            sys.stdout.buffer, encoding="utf-8", errors="replace"
        )

    corpus = [
        "Working Student AI Engineer",
        "Working Student Machine Learning Engineer",
        "Working Student Data Science",
        "Working Student Software Engineer",
        "Working Student Hydrogen System Engineer",
        "AI Engineer",
        "Senior AI Engineer",
        "Machine Learning Engineer",
        "Senior Machine Learning Engineer",
        "Software Engineer",
        "Senior Software Engineer",
        "Hydrogen System Engineer",
        "Senior Hydrogen System Engineer",
        "Full Stack Developer",
        "Site Reliability Engineer",
        "Data Scientist",
        "DevOps Engineer",
        "Werkstudent AI Engineer",
        "Werkstudent Data Science",
        "Intern AI Engineer",
        "ML Engineer",
    ]

    print("=" * 80)
    print("HYBRID JOB MATCHER - Demo")
    print("=" * 80)

    matcher = HybridJobMatcher(
        npmi_threshold=0.30,
        min_phrase_freq=2,
    )
    matcher.fit(corpus)

    print(f"\nDiscovered {len(matcher.discovered_phrases)} compound phrases:")
    for (w1, w2), npmi in matcher.discovered_phrases.items():
        print(f"  '{w1} {w2}' -> NPMI={npmi}")

    queries = [
        "Working Student AI Engineer",
        "working studnet hydrogen system engineer",
        "Werkstudent ML",
        "Site Reliability Engineer",
    ]

    for q in queries:
        print(f"\n{'='*80}")
        print(matcher.explain(q, top_k=8))


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="job_matcher",
        description="Hybrid job title matcher with LinkedIn scraping",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # search command
    p_search = sub.add_parser("search", help="Scrape LinkedIn and rank matches")
    p_search.add_argument("keywords", nargs="+", help="Job title(s) to search")
    p_search.add_argument("--location", default="Germany")
    p_search.add_argument("--pages", type=int, default=5)
    p_search.add_argument("--threshold", type=float, default=0.20)
    p_search.add_argument("--output", default=None, help="CSV output path")
    p_search.add_argument(
        "--date-posted", choices=["24h", "week", "month"], default=None
    )
    p_search.set_defaults(func=cmd_search)

    # demo command
    p_demo = sub.add_parser("demo", help="Run demo with built-in corpus")
    p_demo.set_defaults(func=cmd_demo)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
