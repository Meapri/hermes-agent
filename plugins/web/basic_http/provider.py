"""Basic HTTP URL extraction provider.

This is a no-key fallback for ``web_extract``. It intentionally does not
implement search; it only fetches public HTTP(S) URLs that already passed
the tool-level SSRF check, then re-checks every redirect target before
following it.
"""

from __future__ import annotations

from html.parser import HTMLParser
import logging
from typing import Any, Dict, List
from urllib.parse import urljoin

import httpx

from agent.web_search_provider import WebSearchProvider
from tools.url_safety import is_safe_url

logger = logging.getLogger(__name__)


_USER_AGENT = (
    "Mozilla/5.0 (compatible; HermesAgent/1.0; +https://github.com/NousResearch/hermes-agent)"
)
_MAX_REDIRECTS = 5
_MAX_CONTENT_CHARS = 200_000


class _HTMLTextExtractor(HTMLParser):
    """Small stdlib HTML-to-text extractor for fallback page reads."""

    _SKIP_TAGS = {"script", "style", "noscript", "svg", "canvas"}
    _BLOCK_TAGS = {
        "address",
        "article",
        "aside",
        "blockquote",
        "br",
        "dd",
        "div",
        "dl",
        "dt",
        "figcaption",
        "figure",
        "footer",
        "form",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "hr",
        "li",
        "main",
        "nav",
        "ol",
        "p",
        "pre",
        "section",
        "table",
        "td",
        "th",
        "tr",
        "ul",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self._title_parts: list[str] = []
        self._parts: list[str] = []

    @property
    def title(self) -> str:
        return _normalize_text(" ".join(self._title_parts))

    @property
    def text(self) -> str:
        return _normalize_text(" ".join(self._parts))

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        tag = tag.lower()
        if tag in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if tag == "title":
            self._in_title = True
        if tag in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in self._SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1
            return
        if tag == "title":
            self._in_title = False
        if tag in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if self._in_title:
            self._title_parts.append(data)
            return
        self._parts.append(data)


def _normalize_text(value: str) -> str:
    lines = [" ".join(line.split()) for line in value.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def _response_title(response: httpx.Response, content: str) -> tuple[str, str]:
    content_type = response.headers.get("content-type", "").lower()
    if "html" not in content_type:
        return "", _normalize_text(content)

    parser = _HTMLTextExtractor()
    parser.feed(content)
    parser.close()
    return parser.title, parser.text


def _fetch_public_url(client: httpx.Client, url: str) -> httpx.Response:
    current_url = url
    for _ in range(_MAX_REDIRECTS + 1):
        if not is_safe_url(current_url):
            raise ValueError("Blocked: redirect targets a private or internal network address")

        response = client.get(current_url, follow_redirects=False)
        if response.status_code not in {301, 302, 303, 307, 308}:
            response.raise_for_status()
            return response

        location = response.headers.get("location")
        if not location:
            response.raise_for_status()
            return response
        current_url = urljoin(str(response.url), location)

    raise ValueError("Too many redirects")


class BasicHTTPExtractProvider(WebSearchProvider):
    """No-key HTTP(S) extraction fallback."""

    @property
    def name(self) -> str:
        return "basic-http"

    @property
    def display_name(self) -> str:
        return "Basic HTTP Extract"

    def is_available(self) -> bool:
        return True

    def supports_search(self) -> bool:
        return False

    def supports_extract(self) -> bool:
        return True

    def extract(self, urls: List[str], **kwargs: Any) -> List[Dict[str, Any]]:
        del kwargs
        results: list[dict[str, Any]] = []
        with httpx.Client(
            timeout=httpx.Timeout(20.0, connect=10.0),
            headers={"User-Agent": _USER_AGENT, "Accept": "text/html,text/plain,*/*"},
        ) as client:
            for url in urls:
                try:
                    logger.info("Basic HTTP extract: %s", url)
                    response = _fetch_public_url(client, url)
                    raw_content = response.text[:_MAX_CONTENT_CHARS]
                    title, content = _response_title(response, raw_content)
                    results.append(
                        {
                            "url": str(response.url),
                            "title": title,
                            "content": content[:_MAX_CONTENT_CHARS],
                            "raw_content": raw_content,
                            "metadata": {
                                "status_code": response.status_code,
                                "content_type": response.headers.get("content-type", ""),
                                "source_url": url,
                            },
                        }
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Basic HTTP extract failed for %s: %s", url, exc)
                    results.append(
                        {
                            "url": url,
                            "title": "",
                            "content": "",
                            "raw_content": "",
                            "error": str(exc),
                        }
                    )
        return results

    def get_setup_schema(self) -> Dict[str, Any]:
        return {
            "name": "Basic HTTP Extract",
            "badge": "built-in",
            "tag": "No API key. Extracts readable text from public HTTP(S) pages.",
            "env_vars": [],
        }
