"""Search the web through a SearXNG instance with JSON results enabled."""
import json
import os
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen


def search(query: str) -> str:
    base = os.environ.get("HIKARILM_SEARXNG_URL", "").strip().rstrip("/")
    if not base:
        raise ValueError("Set HIKARILM_SEARXNG_URL to a SearXNG instance and restart HikariLM.")
    endpoint = urlsplit(base)
    if (endpoint.scheme not in ("http", "https") or not endpoint.hostname
            or endpoint.username is not None or endpoint.query or endpoint.fragment):
        raise ValueError("HIKARILM_SEARXNG_URL must be an HTTP or HTTPS base URL.")

    params = urlencode({"q": query, "format": "json", "categories": "general"})
    request = Request(f"{base}/search?{params}", headers={"Accept": "application/json"})
    try:
        with urlopen(request, timeout=10) as response:
            payload = json.loads(response.read(500_000))
    except HTTPError as error:
        if error.code == 403:
            raise ValueError("SearXNG denied the search. Enable JSON results and check access to the instance.") from error
        raise ValueError(f"SearXNG returned HTTP {error.code}.") from error
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("SearXNG returned an unreadable response. Check that JSON results are enabled.") from error

    items = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        raise ValueError("SearXNG did not return a list of search results.")
    results = []
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("url"), str):
            continue
        link = item["url"].strip()
        try:
            parsed = urlsplit(link)
        except ValueError:
            continue
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            continue
        title = " ".join(str(item.get("title") or "").split())
        snippet = " ".join(str(item.get("content") or "").split())
        results.append(f"{title[:250]}\n{link[:500]}\n{snippet[:350]}")
        if len(results) == 6:
            break
    if not results and payload.get("unresponsive_engines"):
        raise ValueError("SearXNG found no results and reported unavailable search engines.")
    return "\n\n".join(results) or "No results found."
