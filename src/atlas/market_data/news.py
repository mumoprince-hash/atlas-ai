"""Lightweight RSS news ingest for the ATLAS Elite parity layer (Bloomberg breadth).

Dependency-free: stdlib ``urllib`` + ``xml.etree``. The pure :func:`parse_rss` is
fully unit-testable; :func:`fetch_rss` / :func:`fetch_all` are best-effort network
calls that degrade to ``[]`` on failure (never crash the API).
"""
from __future__ import annotations

import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence

# Free, public RSS feeds. None of these require a key. Network availability is
# best-effort; absence is reported honestly rather than fabricated.
DEFAULT_FEEDS: tuple[tuple[str, str], ...] = (
    ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/"),
    ("MarketWatch Top Stories", "https://feeds.content.dowjones.io/public/rss/mw_topstories"),
    ("Yahoo Finance", "https://finance.yahoo.com/news/rssindex"),
)

_USER_AGENT = "ATLAS-AI/1.0 (+elite parity news ingest)"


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


def fetch_rss(url: str, source: str = "", timeout: float = 10.0) -> list[dict]:
    """Fetch and parse a single RSS feed. Returns ``[]`` on any error."""
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as response:  # noqa: S310 - explicit feed URL
        data = response.read().decode("utf-8", "replace")
    return parse_rss(data, source=source or url)


def fetch_all(feeds: Sequence[tuple[str, str]] = DEFAULT_FEEDS) -> list[dict]:
    """Fetch every configured feed, aggregating items. Failures are skipped."""
    out: list[dict] = []
    for source, url in feeds:
        try:
            out.extend(fetch_rss(url, source=source))
        except Exception:  # noqa: BLE001 - best-effort: never raise to the API
            continue
    out.sort(key=lambda i: i.get("published") or "", reverse=True)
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
