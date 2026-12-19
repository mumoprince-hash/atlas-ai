"""Lightweight RSS news ingest for the ATLAS Elite parity layer (Bloomberg breadth).

Dependency-free: stdlib ``urllib`` + ``xml.etree``. The pure :func:`parse_rss` is
fully unit-testable; :func:`fetch_rss` / :func:`fetch_all` are best-effort network
calls that degrade to ``[]`` on failure (never crash the API).

Network notes
-------------
``urllib`` honours the standard ``HTTP_PROXY`` / ``HTTPS_PROXY`` / ``NO_PROXY``
environment variables, so the backend only needs those set in its process env to
reach the internet through a corporate proxy.

Fetching is concurrent with a short per-feed timeout and a TTL cache so a slow or
dead feed can never block the ``/elite/news`` endpoint.
"""
from __future__ import annotations

import threading
import time
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed

# Free, public RSS feeds. None of these require a key. The list was curated by
# actually probing reachability: CoinDesk (429) and Yahoo Finance (404) were
# dropped because they no longer serve a usable feed.
DEFAULT_FEEDS: tuple[tuple[str, str], ...] = (
    ("Cointelegraph", "https://cointelegraph.com/rss"),
    ("MarketWatch", "https://feeds.a.dj.com/rss/RSSMarketsMain.xml"),
    ("Investing.com", "https://www.investing.com/rss/news.rss"),
    ("BBC Business", "https://feeds.bbci.co.uk/news/business/rss.xml"),
)

_USER_AGENT = "ATLAS-AI/1.0 (+elite parity news ingest)"

# Short timeout: a dead feed must not hold the request. Four feeds are fetched
# concurrently, so worst case is roughly this value, not 4x.
DEFAULT_TIMEOUT = 5.0
_CACHE_TTL_SECONDS = 120.0
_cache_lock = threading.Lock()
_cache: tuple[float, list[dict]] | None = None


def parse_rss(xml_text: str, source: str = "") -> list[dict]:
    """Parse an RSS 2.0 document into a list of normalized item dicts."""
    if not xml_text:
        return []
    root = ET.fromstring(xml_text)
    items: list[dict] = []
    for item in root.iter("item"):
        items.append(
            {
                "title": (item.findtext("title") or "").strip(),
                "link": (item.findtext("link") or "").strip(),
                "published": (item.findtext("pubDate") or item.findtext("published") or "").strip(),
                "summary": (item.findtext("description") or "").strip(),
                "source": source,
            }
        )
    return items


def fetch_rss(url: str, source: str = "", timeout: float = DEFAULT_TIMEOUT) -> list[dict]:
    """Fetch and parse a single RSS feed. Returns ``[]`` on any error."""
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as response:  # noqa: S310 - explicit feed URL
        data = response.read().decode("utf-8", "replace")
    return parse_rss(data, source=source or url)


def fetch_all(
    feeds: Sequence[tuple[str, str]] | None = None,
    *,
    timeout: float = DEFAULT_TIMEOUT,
    use_cache: bool = True,
) -> list[dict]:
    """Fetch every configured feed concurrently, aggregating items.

    Individual failures are skipped (fail-closed per feed). Results for the
    default feed set are cached for ``_CACHE_TTL_SECONDS`` so repeated UI polls
    are instant and never re-block on the network.
    """
    global _cache
    is_default = feeds is None
    selected = DEFAULT_FEEDS if feeds is None else tuple(feeds)

    if is_default and use_cache:
        with _cache_lock:
            if _cache is not None and (time.monotonic() - _cache[0]) < _CACHE_TTL_SECONDS:
                return list(_cache[1])

    out: list[dict] = []
    if selected:
        workers = min(8, max(1, len(selected)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(fetch_rss, url, source, timeout): (source, url)
                for source, url in selected
            }
            for fut in as_completed(futures):
                try:
                    out.extend(fut.result())
                except Exception:  # noqa: BLE001 - best-effort: never raise to the API
                    continue

    out.sort(key=lambda i: i.get("published") or "", reverse=True)

    if is_default:
        with _cache_lock:
            _cache = (time.monotonic(), list(out))
    return out


def paginate(items: Iterable[dict], page: int = 1, page_size: int = 50) -> dict:
    """Paginate a list of news items (1-based page)."""
    all_items = list(items)
    total = len(all_items)
    page = max(1, int(page))
    page_size = max(1, int(page_size))
    start = (page - 1) * page_size
    end = start + page_size
    return {
        "items": all_items[start:end],
        "page": page,
        "page_size": page_size,
        "total": total,
        "pages": (total + page_size - 1) // page_size if total else 0,
    }
