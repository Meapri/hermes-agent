"""Citation helpers for gateway-delivered responses.

Some providers and models emit compact numeric citations such as ``[1]`` in
plain text. Most chat platforms do not turn those into interactive references,
so the gateway appends a small source list when it can map citation numbers to
URLs from this turn's web tools.
"""

from __future__ import annotations

import json
import re
from typing import Any, Iterable


_NUMERIC_CITATION_RE = re.compile(r"(?<!\[)\[(\d{1,2})\](?!\()")
_UNTRUSTED_BLOCK_RE = re.compile(
    r"<untrusted_tool_result[^>]*>\s*(?:The following content was retrieved "
    r"from an external source\.[\s\S]*?\n\n)?([\s\S]*?)\s*</untrusted_tool_result>",
    re.IGNORECASE,
)
_SOURCE_HEADING_RE = re.compile(
    r"(^|\n)\s*(?:출처|sources?|references?)\s*[:：]?\s*(\n|$)",
    re.IGNORECASE,
)


def _unwrap_tool_content(content: Any) -> str:
    text = content if isinstance(content, str) else str(content or "")
    match = _UNTRUSTED_BLOCK_RE.search(text.strip())
    return match.group(1).strip() if match else text.strip()


def _json_loads_maybe(content: Any) -> Any:
    text = _unwrap_tool_content(content)
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        return None


def _iter_web_sources(messages: Iterable[dict[str, Any]]) -> Iterable[dict[str, str]]:
    for msg in messages or []:
        if not isinstance(msg, dict) or msg.get("role") not in {"tool", "function"}:
            continue
        tool_name = str(msg.get("tool_name") or msg.get("name") or "")
        if tool_name not in {"web_search", "web_extract"}:
            continue

        data = _json_loads_maybe(msg.get("content"))
        if not isinstance(data, dict):
            continue

        if tool_name == "web_search":
            web = data.get("data", {}).get("web") if isinstance(data.get("data"), dict) else data.get("web")
            if not isinstance(web, list):
                continue
            for item in web:
                if not isinstance(item, dict):
                    continue
                url = str(item.get("url") or "").strip()
                if not url:
                    continue
                title = str(item.get("title") or url).strip()
                yield {"url": url, "title": title}
            continue

        results = data.get("results")
        if not isinstance(results, list):
            continue
        for item in results:
            if not isinstance(item, dict):
                continue
            url = str(item.get("url") or "").strip()
            if not url:
                continue
            title = str(item.get("title") or url).strip()
            yield {"url": url, "title": title}


def _source_list_from_messages(messages: Iterable[dict[str, Any]]) -> list[dict[str, str]]:
    sources: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for source in _iter_web_sources(messages):
        url = source["url"]
        if url in seen_urls:
            continue
        seen_urls.add(url)
        sources.append(source)
    return sources


def append_source_footnotes(response: str, messages: Iterable[dict[str, Any]]) -> str:
    """Append URL footnotes for numeric citations in *response* when possible."""
    if not isinstance(response, str) or not response.strip():
        return response
    if _SOURCE_HEADING_RE.search(response):
        return response

    citation_numbers = []
    for match in _NUMERIC_CITATION_RE.finditer(response):
        number = int(match.group(1))
        if number not in citation_numbers:
            citation_numbers.append(number)
    if not citation_numbers:
        return response

    sources = _source_list_from_messages(messages)
    footnotes: list[str] = []
    for number in citation_numbers:
        index = number - 1
        if index < 0 or index >= len(sources):
            continue
        source = sources[index]
        title = " ".join(source["title"].split())[:120] or source["url"]
        footnotes.append(f"[{number}] {title}\n{source['url']}")

    if not footnotes:
        return response
    return response.rstrip() + "\n\n출처:\n" + "\n".join(footnotes)
