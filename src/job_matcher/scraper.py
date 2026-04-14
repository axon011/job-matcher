"""
LinkedIn Guest API Scraper
===========================
Scrapes job listings from LinkedIn's public guest API endpoint.
No authentication required. Respects rate limits with configurable delay.
"""

import re
import time
from datetime import datetime, timedelta
from typing import Optional
from urllib.parse import quote_plus

import requests
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
    "Accept-Encoding": "gzip, deflate, br",
    "Connection": "keep-alive",
}

BASE_URL = (
    "https://www.linkedin.com/jobs-guest/jobs/api/"
    "seeMoreJobPostings/search"
)


def scrape_linkedin(
    keyword: str,
    location: str,
    max_pages: int = 10,
    filters: Optional[dict] = None,
    delay: float = 1.5,
) -> list[dict]:
    """
    Scrape LinkedIn guest job API.

    Args:
        keyword: Job title or search terms.
        location: Location string (e.g. "Germany", "Berlin").
        max_pages: Maximum pages to scrape (25 jobs per page).
        filters: Optional LinkedIn filter params (f_TPR, f_E, f_JT, f_WT).
        delay: Seconds between requests.

    Returns:
        List of dicts with keys: Title, Company, Location, Date Posted, Link.
    """
    filters = filters or {}
    all_jobs: list[dict] = []
    seen_links: set[str] = set()

    for page in range(max_pages):
        start_index = page * 25
        url = (
            f"{BASE_URL}?keywords={quote_plus(keyword)}"
            f"&location={quote_plus(location)}"
            f"&start={start_index}"
        )
        for k, v in filters.items():
            if v:
                url += f"&{k}={quote_plus(str(v))}"

        print(f"  Page {page + 1}/{max_pages} (start={start_index})...", end=" ")

        try:
            resp = requests.get(url, headers=HEADERS, timeout=15)
            if resp.status_code == 400:
                print("end of results (HTTP 400)")
                break
            resp.raise_for_status()
        except requests.RequestException as e:
            print(f"error: {e}")
            break

        soup = BeautifulSoup(resp.content, "lxml")
        cards = soup.find_all("div", class_="base-card")

        if not cards:
            print("no cards found")
            break

        count = 0
        for card in cards:
            try:
                title_el = card.find("h3", class_="base-search-card__title")
                company_el = card.find("h4", class_="base-search-card__subtitle")
                location_el = card.find("span", class_="job-search-card__location")
                link_el = card.find("a", class_="base-card__full-link")
                date_el = (
                    card.find("time", class_="job-search-card__listdate")
                    or card.find("time")
                )

                if not title_el or not link_el:
                    continue

                raw_link = link_el["href"]
                clean_link = raw_link.split("?")[0]

                if clean_link in seen_links:
                    continue
                seen_links.add(clean_link)

                all_jobs.append(
                    {
                        "Title": title_el.text.strip(),
                        "Company": company_el.text.strip() if company_el else "N/A",
                        "Location": location_el.text.strip() if location_el else "N/A",
                        "Date Posted": date_el.text.strip() if date_el else "N/A",
                        "Link": clean_link,
                    }
                )
                count += 1
            except (AttributeError, KeyError):
                continue

        print(f"{count} jobs")

        if count == 0:
            break

        time.sleep(delay)

    return all_jobs


def parse_date_posted(date_str: str) -> datetime:
    """Parse LinkedIn relative dates ('3 days ago') into datetime."""
    date_str = date_str.lower().strip()
    now = datetime.now()

    if date_str == "n/a":
        return datetime.min

    try:
        num = int(re.search(r"\d+", date_str).group())
    except (ValueError, AttributeError):
        return now

    if "hour" in date_str:
        return now - timedelta(hours=num)
    elif "day" in date_str:
        return now - timedelta(days=num)
    elif "week" in date_str:
        return now - timedelta(weeks=num)
    elif "month" in date_str:
        return now - timedelta(days=30 * num)
    return now
