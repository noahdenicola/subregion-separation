"""Wikipedia pageview frequency proxy for subregion-separation.

Fetches monthly pageview counts from the Wikimedia REST API over a fixed
10-year window (2015-07 → 2025-06, 120 months) and returns summary stats.

This is used as a proxy for how much training data exists about a location —
places with more Wikipedia attention tend to appear more in web-crawled corpora.

Usage:
    from subregion_separation.frequency import wiki_frequency
    result = wiki_frequency("Paris, France")   # city label
    result = wiki_frequency("France")          # country label
"""

from __future__ import annotations

import math
import urllib.request
import json
import time

_API_BASE = "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article"
_PROJECT = "en.wikipedia"
_ACCESS = "all-access"
_AGENT = "user"
_GRANULARITY = "monthly"

# Exact 10-year window: Wikimedia tracking starts 2015-07.
_START = "2015070100"
_END = "2025063000"


def _article_title(label: str) -> str:
    """Convert a Region label to a Wikipedia article title.

    Cities are stored as "City, Country" — strip the country suffix.
    Countries and continents are used as-is.
    Spaces become underscores for URL encoding.
    """
    if ", " in label:
        label = label.split(", ")[0]
    return label.replace(" ", "_")


def _fetch_pageviews(article: str) -> list[int]:
    """Return monthly pageview counts for the 10-year window."""
    url = f"{_API_BASE}/{_PROJECT}/{_ACCESS}/{_AGENT}/{article}/{_GRANULARITY}/{_START}/{_END}"
    req = urllib.request.Request(url, headers={"User-Agent": "subregion-separation/1.0"})
    for attempt, delay in enumerate([0, 5, 15, 30]):
        try:
            time.sleep(delay)
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read())
            return [item["views"] for item in data["items"]]
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise
            if attempt == 3:
                raise
    return []


def _fetch_article_length(article: str) -> int:
    """Return the current byte length of the Wikipedia article."""
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{article}"
    req = urllib.request.Request(url, headers={"User-Agent": "subregion-separation/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read())
        return data.get("content_urls", {}).get("desktop", {}) and data.get("description", "")
    except Exception:
        return 0


def _fetch_article_size(article: str) -> int:
    """Return article size in bytes via the MediaWiki action API."""
    url = (
        f"https://en.wikipedia.org/w/api.php?action=query&titles={article}"
        "&prop=revisions&rvprop=size&format=json"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "subregion-separation/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read())
        pages = data["query"]["pages"]
        page = next(iter(pages.values()))
        revisions = page.get("revisions", [{}])
        return revisions[0].get("size", 0)
    except Exception:
        return 0


def wiki_frequency(label: str, *, aliases: tuple[str, ...] = (), retry_delay: float = 1.0) -> dict:
    """Compute Wikipedia frequency proxy for a Region label.

    Args:
        label: Region.label string, e.g. "Paris, France" or "France".
        retry_delay: seconds to wait before a single retry on HTTP errors.

    Returns:
        {
            "label": str,
            "article": str,           # Wikipedia article title used
            "monthly_avg": float,     # mean monthly pageviews over 10-year window
            "log10_monthly_avg": float,
            "total_views": int,       # sum over all sampled months
            "months_sampled": int,    # should be 120 for a full window
            "article_size_bytes": int,
        }

    Raises:
        ValueError: if the article is not found on Wikipedia (404).
        RuntimeError: on other network failures after retry.
    """
    article = _article_title(label)

    try:
        views = _fetch_pageviews(article)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise ValueError(f"Wikipedia article not found: '{article}' (from label '{label}')") from e
        time.sleep(retry_delay)
        try:
            views = _fetch_pageviews(article)
        except urllib.error.HTTPError as e2:
            raise RuntimeError(f"Pageview fetch failed for '{article}': HTTP {e2.code}") from e2

    # Aggregate alias articles (e.g. Eswatini + Swaziland) by summing monthly views.
    # Both articles cover the same place across different time periods.
    for alias in aliases:
        try:
            alias_views = _fetch_pageviews(alias.replace(" ", "_"))
            views = [a + b for a, b in zip(views, alias_views)]
        except Exception:
            pass

    total = sum(views)
    n = len(views)
    avg = total / n if n > 0 else 0.0
    log10_avg = math.log10(avg) if avg > 0 else 0.0

    size = _fetch_article_size(article)

    return {
        "label": label,
        "article": article,
        "monthly_avg": avg,
        "log10_monthly_avg": round(log10_avg, 4),
        "total_views": total,
        "months_sampled": n,
        "article_size_bytes": size,
    }
