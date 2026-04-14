"""
CLI entry point for job_matcher.

Usage:
    python -m job_matcher search "Working Student AI Engineer" --location Germany
    python -m job_matcher search "Fuel Cell Engineer" "Hydrogen Safety" --location Germany --pages 3
    python -m job_matcher pipeline "AI Engineer" "ML Engineer" --location Germany --top 20
    python -m job_matcher demo
"""

import argparse
import csv
import os
import sys
import io
from datetime import date
from pathlib import Path
from typing import List

from job_matcher.matcher import HybridJobMatcher
from job_matcher.scraper import scrape_linkedin

# career-ops data directory (created on first use)
CAREER_OPS_DATA = Path.home() / "Desktop" / "workspace" / "learning" / "data"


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


def cmd_pipeline(args: argparse.Namespace) -> None:
    """Scrape, rank, and write top results to career-ops pipeline.md."""
    if sys.platform == "win32":
        sys.stdout = io.TextIOWrapper(
            sys.stdout.buffer, encoding="utf-8", errors="replace"
        )

    keywords: List[str] = args.keywords
    location: str = args.location
    pages: int = args.pages
    top_n: int = args.top
    threshold: float = args.threshold
    data_dir = Path(args.data_dir)

    date_map = {"24h": "r86400", "week": "r604800", "month": "r2592000"}
    filters = {}
    if args.date_posted:
        filters["f_TPR"] = date_map[args.date_posted]

    print("Loading embedding model...")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(HybridJobMatcher.DEFAULT_MODEL)
    print("Model loaded.\n")

    # Scrape all keywords, deduplicate
    all_jobs: list[dict] = []
    seen_links: set[str] = set()

    for idx, keyword in enumerate(keywords, 1):
        print(f"[{idx}/{len(keywords)}] Scraping: \"{keyword}\" in {location}")
        jobs = scrape_linkedin(keyword, location, max_pages=pages, filters=filters)
        for j in jobs:
            if j["Link"] not in seen_links:
                seen_links.add(j["Link"])
                all_jobs.append(j)

    print(f"\nTotal unique jobs: {len(all_jobs)}\n")

    if not all_jobs:
        print("No jobs found.")
        return

    # Build matcher on full corpus
    titles = [j["Title"] for j in all_jobs]
    matcher = HybridJobMatcher(
        npmi_threshold=0.25,
        min_phrase_freq=2,
        weights=HybridJobMatcher.DEFAULT_WEIGHTS,
    )
    matcher._embed_model = model
    matcher.fit(titles)

    # Score using the first keyword as the primary query
    primary_query = " ".join(keywords)
    results = matcher.search(primary_query, top_k=min(top_n, len(all_jobs)))

    # Match results back to job data
    top_jobs: list[dict] = []
    used = set()
    for r in results:
        if r.combined < threshold:
            continue
        for ji, j in enumerate(all_jobs):
            if ji not in used and j["Title"] == r.title:
                used.add(ji)
                top_jobs.append({**j, "Score": round(r.combined, 4)})
                break

    if not top_jobs:
        print("No jobs above threshold.")
        return

    # Print summary
    print(f"Top {len(top_jobs)} matches:")
    print(f"{'#':<3} {'Score':>6}  {'Title':<50} {'Company'}")
    print("-" * 90)
    for i, j in enumerate(top_jobs, 1):
        print(f"{i:<3} {j['Score']:>6.3f}  {j['Title'][:49]:<50} {j['Company'][:25]}")

    # Write to career-ops pipeline.md
    data_dir.mkdir(parents=True, exist_ok=True)
    pipeline_path = data_dir / "pipeline.md"

    # Read existing content if any
    existing = ""
    if pipeline_path.exists():
        existing = pipeline_path.read_text(encoding="utf-8")

    # Parse existing pending URLs for dedup
    existing_urls = set()
    for line in existing.splitlines():
        if "](http" in line or "| http" in line:
            # Extract URL from markdown
            for part in line.split():
                if part.startswith("http"):
                    existing_urls.add(part.split("|")[0].strip())

    # Build new entries
    new_entries = []
    for j in top_jobs:
        if j["Link"] not in existing_urls:
            new_entries.append(
                f"- [ ] {j['Link']} | {j['Company']} | {j['Title']} "
                f"-- score={j['Score']}, {j['Date Posted']}"
            )

    if not new_entries:
        print(f"\nAll {len(top_jobs)} jobs already in pipeline. Nothing to add.")
        return

    # Write pipeline.md
    today = date.today().isoformat()
    if not existing:
        content = f"# Job Pipeline\n\n## Pending\n"
        content += f"\n### Added {today} via job-matcher\n"
        content += "\n".join(new_entries) + "\n"
        content += "\n## Processed\n"
    else:
        # Insert new entries under ## Pending
        marker = "## Pending"
        if marker in existing:
            insert_pos = existing.index(marker) + len(marker)
            block = f"\n\n### Added {today} via job-matcher\n" + "\n".join(new_entries) + "\n"
            content = existing[:insert_pos] + block + existing[insert_pos:]
        else:
            content = existing + f"\n## Pending\n\n### Added {today} via job-matcher\n"
            content += "\n".join(new_entries) + "\n"

    pipeline_path.write_text(content, encoding="utf-8")

    # Also write scan history
    history_path = data_dir / "scan-history.tsv"
    write_header = not history_path.exists()
    with open(history_path, "a", encoding="utf-8", newline="") as f:
        if write_header:
            f.write("url\tfirst_seen\tportal\ttitle\tcompany\tstatus\tscore\n")
        for j in top_jobs:
            status = "added" if j["Link"] not in existing_urls else "skipped_dup"
            f.write(
                f"{j['Link']}\t{today}\tLinkedIn\t{j['Title']}\t"
                f"{j['Company']}\t{status}\t{j['Score']}\n"
            )

    print(f"\n{len(new_entries)} new jobs added to: {pipeline_path}")
    print(f"Scan history updated: {history_path}")
    print(f"\nNext: run /career-ops to evaluate the top picks.")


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

    # pipeline command — feeds top results into career-ops
    p_pipe = sub.add_parser(
        "pipeline", help="Scrape, rank, and feed top results into career-ops pipeline"
    )
    p_pipe.add_argument("keywords", nargs="+", help="Job title(s) to search")
    p_pipe.add_argument("--location", default="Germany")
    p_pipe.add_argument("--pages", type=int, default=5)
    p_pipe.add_argument("--top", type=int, default=20, help="Number of top results")
    p_pipe.add_argument("--threshold", type=float, default=0.30)
    p_pipe.add_argument(
        "--data-dir",
        default=str(CAREER_OPS_DATA),
        help="career-ops data directory",
    )
    p_pipe.add_argument(
        "--date-posted", choices=["24h", "week", "month"], default=None
    )
    p_pipe.set_defaults(func=cmd_pipeline)

    # demo command
    p_demo = sub.add_parser("demo", help="Run demo with built-in corpus")
    p_demo.set_defaults(func=cmd_demo)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
