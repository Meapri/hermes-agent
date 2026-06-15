"""Google Antigravity grounded web search provider.

Routes Hermes ``web_search`` tool calls through the existing Google
Antigravity OAuth + Cloud Code PA transport with Gemini's native
``google_search`` grounding enabled. The model is asked to return a compact
JSON list matching the WebSearchProvider search contract.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List
from urllib.parse import urlparse

from agent.web_search_provider import WebSearchProvider

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gemini-3.5-flash"
DEFAULT_TIMEOUT = 90
GOOGLE_GROUNDING_REDIRECT_HOST = "vertexaisearch.cloud.google.com"
_JSON_BLOCK_RE = re.compile(r"\{[\s\S]*\}", re.MULTILINE)
_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]{1,240})\]\((https?://[^)\s]+)\)")
_URL_RE = re.compile(r"https?://[^\s<>)\]\}\"',]+")
_JSONISH_RESULT_RE = re.compile(
    r'"title"\s*:\s*"(?P<title>[^"]{1,500})"\s*,\s*'
    r'"url"\s*:\s*"(?P<url>https?://[^"\s]+)"'
    r'(?:\s*,\s*"description"\s*:\s*"(?P<description>[\s\S]{0,1000}?)(?:"\s*[,}]))?',
    re.MULTILINE,
)
_TITLE_KEYS = {
    "title",
    "text",
    "label",
    "sourceTitle",
    "source_title",
    "webTitle",
    "web_title",
}
_URL_KEYS = {
    "url",
    "uri",
    "link",
    "sourceUrl",
    "source_url",
    "webUri",
    "web_uri",
}
_DESCRIPTION_KEYS = {
    "description",
    "snippet",
    "summary",
    "text",
    "sourceDescription",
    "source_description",
}


def _load_config() -> Dict[str, Any]:
    try:
        from hermes_cli.config import load_config

        cfg = load_config()
        web = cfg.get("web") if isinstance(cfg, dict) else None
        section = web.get("google_antigravity") if isinstance(web, dict) else None
        if not isinstance(section, dict):
            section = web.get("google-antigravity") if isinstance(web, dict) else None
        return section if isinstance(section, dict) else {}
    except Exception as exc:  # noqa: BLE001
        logger.debug("Could not load web.google_antigravity config: %s", exc)
        return {}


def _clamp_limit(limit: Any) -> int:
    try:
        value = int(limit)
    except (TypeError, ValueError):
        value = 5
    return max(1, min(value, 20))


def _extract_text(response: Any) -> str:
    try:
        choices = getattr(response, "choices", None) or []
        if not choices:
            return ""
        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", "")
        return content if isinstance(content, str) else str(content or "")
    except Exception:
        return ""


def _clean_url(url: str) -> str:
    return str(url or "").strip().strip("`'\".,;:)]}>")


def _is_google_grounding_redirect(url: str) -> bool:
    try:
        parsed = urlparse(url)
    except Exception:
        return False
    return (
        parsed.scheme == "https"
        and parsed.netloc == GOOGLE_GROUNDING_REDIRECT_HOST
        and parsed.path.startswith("/grounding-api-redirect/")
    )


def _resolve_google_grounding_redirect(url: str, *, timeout: float = 5.0) -> str:
    """Resolve Vertex AI grounding redirect URLs to their source URL.

    Google Search grounding often returns citation URLs under
    ``vertexaisearch.cloud.google.com/grounding-api-redirect``. Those links are
    valid for browsers, but they are a poor search-tool contract: extraction
    backends and chat clients see the Google redirect host instead of the
    actual source. Resolve only this known HTTPS redirect host and keep the
    original URL on any network or redirect anomaly.
    """
    cleaned = _clean_url(url)
    if not _is_google_grounding_redirect(cleaned):
        return cleaned
    try:
        import httpx

        with httpx.Client(
            timeout=timeout,
            follow_redirects=False,
            headers={"User-Agent": "Hermes/1.0"},
        ) as client:
            response = client.get(cleaned)
        location = _clean_url(response.headers.get("location") or "")
        if location.startswith(("http://", "https://")):
            return location
    except Exception as exc:  # noqa: BLE001
        logger.debug("Could not resolve Google grounding redirect %s: %s", cleaned, exc)
    return cleaned


def _resolve_result_redirects(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    resolved: List[Dict[str, Any]] = []
    seen_urls: set[str] = set()
    for item in results:
        if not isinstance(item, dict):
            continue
        next_item = dict(item)
        next_item["url"] = _resolve_google_grounding_redirect(str(next_item.get("url") or ""))
        if not next_item["url"] or next_item["url"] in seen_urls:
            continue
        seen_urls.add(next_item["url"])
        next_item["position"] = len(resolved) + 1
        resolved.append(next_item)
    return resolved


def _fallback_title_for_url(url: str) -> str:
    try:
        parsed = urlparse(url)
        host = parsed.netloc or parsed.path
        return host.strip() or url
    except Exception:
        return url


def _line_description(text: str, start: int) -> str:
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", start)
    if line_end < 0:
        line_end = len(text)
    description = re.sub(r"\s+", " ", text[line_start:line_end]).strip()
    return description[:240]


def _parse_link_results(text: str, *, limit: int) -> List[Dict[str, Any]]:
    cleaned: List[Dict[str, Any]] = []
    seen_urls: set[str] = set()

    def add_result(title: str, url: str, description: str) -> None:
        url = _clean_url(url)
        title = re.sub(r"\s+", " ", str(title or "")).strip() or _fallback_title_for_url(url)
        description = re.sub(r"\s+", " ", str(description or "")).strip()[:240]
        if not url or url in seen_urls or not url.startswith(("http://", "https://")):
            return
        seen_urls.add(url)
        cleaned.append(
            {
                "title": title[:240],
                "url": url,
                "description": description,
                "position": len(cleaned) + 1,
            }
        )

    for match in _MARKDOWN_LINK_RE.finditer(text or ""):
        add_result(match.group(1), match.group(2), _line_description(text, match.start()))
        if len(cleaned) >= limit:
            return cleaned

    for match in _URL_RE.finditer(text or ""):
        url = _clean_url(match.group(0))
        add_result(_fallback_title_for_url(url), url, _line_description(text, match.start()))
        if len(cleaned) >= limit:
            break

    return cleaned


def _parse_jsonish_results(text: str, *, limit: int) -> List[Dict[str, Any]]:
    """Parse nearly-JSON search results when strings contain invalid newlines.

    Grounding sometimes returns the requested JSON shape with unescaped
    newlines inside ``description`` strings. Strict JSON parsing rejects that,
    but the title/url pairs are still usable.
    """
    cleaned: List[Dict[str, Any]] = []
    seen_urls: set[str] = set()
    for match in _JSONISH_RESULT_RE.finditer(text or ""):
        url = _clean_url(match.group("url"))
        if not url or url in seen_urls or not url.startswith(("http://", "https://")):
            continue
        seen_urls.add(url)
        title = re.sub(r"\s+", " ", match.group("title") or "").strip()
        description = re.sub(r"\s+", " ", match.group("description") or "").strip()
        cleaned.append(
            {
                "title": title[:240] or _fallback_title_for_url(url),
                "url": url,
                "description": description[:240],
                "position": len(cleaned) + 1,
            }
        )
        if len(cleaned) >= limit:
            break
    return cleaned


def _iter_response_values(value: Any):
    """Yield nested values from SDK objects, dicts, lists, and dataclasses."""
    if value is None or isinstance(value, (str, int, float, bool)):
        yield value
        return
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _iter_response_values(child)
        return
    if isinstance(value, (list, tuple, set)):
        for child in value:
            yield from _iter_response_values(child)
        return

    try:
        data = vars(value)
    except TypeError:
        data = {}
    if isinstance(data, dict) and data:
        yield data
        for child in data.values():
            yield from _iter_response_values(child)


def _first_string(mapping: Dict[str, Any], keys: set[str]) -> str:
    for key in keys:
        value = mapping.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _parse_response_metadata_results(response: Any, *, limit: int) -> List[Dict[str, Any]]:
    """Recover search results from grounding/citation metadata on the response.

    Gemini grounded responses do not always place source URLs in message text.
    Depending on transport/model version, URLs can live in nested metadata such
    as ``groundingMetadata.groundingChunks[].web.uri`` or citation/annotation
    objects. This fallback scans structured response fields for URL-bearing
    mappings and converts them to the web_search result contract.
    """
    cleaned: List[Dict[str, Any]] = []
    seen_urls: set[str] = set()

    def add_result(url: str, title: str = "", description: str = "") -> None:
        url = _clean_url(url)
        if not url or url in seen_urls or not url.startswith(("http://", "https://")):
            return
        seen_urls.add(url)
        cleaned.append(
            {
                "title": re.sub(r"\s+", " ", title).strip()[:240] or _fallback_title_for_url(url),
                "url": url,
                "description": re.sub(r"\s+", " ", description).strip()[:240],
                "position": len(cleaned) + 1,
            }
        )

    for item in _iter_response_values(response):
        if len(cleaned) >= limit:
            break
        if not isinstance(item, dict):
            continue
        url = _first_string(item, _URL_KEYS)
        if not url:
            continue
        title = _first_string(item, _TITLE_KEYS)
        description = _first_string(item, _DESCRIPTION_KEYS)
        add_result(url, title, description)

    return cleaned[:limit]


def _decode_first_json_value(text: str) -> Any:
    """Decode the first JSON object/array embedded in model text.

    Grounded model responses sometimes include valid JSON followed by citations
    or explanatory text. ``json.loads`` rejects that with "extra data"; this
    keeps the structured payload and ignores trailing non-JSON content.
    """
    decoder = json.JSONDecoder()
    raw = text or ""
    for index, char in enumerate(raw):
        if char not in "{[":
            continue
        try:
            value, _end = decoder.raw_decode(raw[index:])
            return value
        except json.JSONDecodeError:
            continue
    raise json.JSONDecodeError("No JSON object or array found", raw, 0)


def _parse_results(text: str, *, limit: int) -> List[Dict[str, Any]]:
    raw = (text or "").strip()
    match = _JSON_BLOCK_RE.search(raw)
    if match:
        raw = match.group(0)
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        try:
            payload = _decode_first_json_value(text)
        except json.JSONDecodeError:
            logger.warning("Google Antigravity search returned non-JSON text: %s", text[:500])
            return _parse_jsonish_results(text, limit=limit) or _parse_link_results(text, limit=limit)

    results = payload.get("results") if isinstance(payload, dict) else payload
    if not isinstance(results, list):
        return []

    cleaned: List[Dict[str, Any]] = []
    seen_urls: set[str] = set()
    for item in results:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or item.get("link") or "").strip()
        title = str(item.get("title") or "").strip()
        description = str(
            item.get("description") or item.get("snippet") or item.get("summary") or ""
        ).strip()
        if not url or not title:
            continue
        if url in seen_urls:
            continue
        seen_urls.add(url)
        cleaned.append(
            {
                "title": title,
                "url": url,
                "description": description,
                "position": len(cleaned) + 1,
            }
        )
        if len(cleaned) >= limit:
            break
    if cleaned:
        return cleaned
    return _parse_jsonish_results(text, limit=limit) or _parse_link_results(text, limit=limit)


def _build_prompt(query: str, limit: int, *, compact: bool = False, links: bool = False) -> str:
    if links:
        return (
            "Use Google Search grounding to find current, relevant web results for "
            "the query below. Return markdown links only, with no prose before or after.\n\n"
            f"Return up to {min(limit, 5)} distinct results. Prefer official or primary "
            "sources when possible. Do not invent URLs.\n\n"
            "Format:\n"
            "1. [source title](https://source.example/path)\n\n"
            f"Query: {query}"
        )
    if compact:
        return (
            "Use Google Search grounding to find current, relevant web results for "
            "the query below. Return compact JSON only, with no markdown or prose.\n\n"
            "Schema:\n"
            '{"results":[{"title":"string","url":"https://..."}]}\n\n'
            f"Return up to {min(limit, 3)} distinct results. Prefer official or primary "
            "sources when possible. Do not include descriptions or snippets. "
            "Do not invent URLs. Complete every URL string.\n\n"
            f"Query: {query}"
        )
    return (
        "Use Google Search grounding to find current, relevant web results for "
        "the query below. Return JSON only, with no markdown or prose.\n\n"
        "Schema:\n"
        '{"results":[{"title":"string","url":"https://...","description":"string"}]}\n\n'
        f"Return up to {limit} distinct results. Prefer official or primary sources "
        "when the query names a product, company, public figure, event, or current fact. "
        "Do not invent URLs. Keep each description under 240 characters.\n\n"
        f"Query: {query}"
    )


def _simplify_query(query: str) -> str:
    """Remove boolean/search-operator noise for a retry query."""
    simplified = re.sub(r"\b(OR|AND|vs\.?|versus)\b", " ", query, flags=re.IGNORECASE)
    simplified = simplified.replace('"', " ")
    simplified = re.sub(r"\s+", " ", simplified).strip()
    return simplified or query


def _core_query(query: str) -> str:
    """Build a short keyword query for unstable grounded-search retries."""
    text = _simplify_query(query)
    text = re.sub(r"[^\w\s가-힣.-]", " ", text, flags=re.UNICODE)
    stopwords = {
        "the",
        "and",
        "or",
        "with",
        "about",
        "details",
        "information",
        "specifications",
        "specification",
        "release",
        "date",
        "price",
        "latest",
        "current",
        "정보",
        "알려줘",
        "최신",
        "검색",
        "확인",
        "가격",
        "출시",
        "스펙",
    }
    tokens: List[str] = []
    for token in re.split(r"\s+", text):
        cleaned = token.strip()
        if not cleaned or cleaned.lower() in stopwords:
            continue
        if cleaned.lower() not in {t.lower() for t in tokens}:
            tokens.append(cleaned)
        if len(tokens) >= 8:
            break
    return " ".join(tokens) or text or query


def _search_attempts(query: str, limit: int) -> List[tuple[str, int, bool, bool]]:
    """Return diverse grounded-search attempts before declaring no results."""
    attempts: List[tuple[str, int, bool, bool]] = []
    seen: set[tuple[str, bool, bool]] = set()

    def add(attempt_query: str, attempt_limit: int, *, compact: bool, links: bool = False) -> None:
        normalized = re.sub(r"\s+", " ", attempt_query or "").strip()
        if not normalized:
            return
        key = (normalized.lower(), compact, links)
        if key in seen:
            return
        seen.add(key)
        attempts.append((normalized, max(1, min(attempt_limit, limit)), compact, links))

    simplified = _simplify_query(query)
    core = _core_query(query)

    add(query, min(limit, 3), compact=True)
    add(simplified, min(limit, 3), compact=True)
    add(core, min(limit, 3), compact=True)
    add(query, min(limit, 5), compact=False, links=True)
    add(simplified, min(limit, 5), compact=False, links=True)
    add(core, min(limit, 5), compact=False, links=True)
    add(simplified, limit, compact=False)
    add(query, limit, compact=False)
    return attempts


class GoogleAntigravityWebSearchProvider(WebSearchProvider):
    """Search-only provider backed by Gemini Google Search grounding."""

    @property
    def name(self) -> str:
        return "google-antigravity"

    @property
    def display_name(self) -> str:
        return "Google Antigravity Grounding"

    def is_available(self) -> bool:
        try:
            from agent import google_antigravity_oauth

            return bool(google_antigravity_oauth.load_credentials())
        except Exception:
            return False

    def supports_search(self) -> bool:
        return True

    def supports_extract(self) -> bool:
        return False

    def search(self, query: str, limit: int = 5) -> Dict[str, Any]:
        query = (query or "").strip()
        if not query:
            return {"success": False, "error": "Search query is required"}

        limit = _clamp_limit(limit)
        cfg = _load_config()
        model = cfg.get("model") if isinstance(cfg.get("model"), str) else DEFAULT_MODEL
        model = model.strip() or DEFAULT_MODEL
        try:
            timeout = float(cfg.get("timeout", DEFAULT_TIMEOUT))
        except (TypeError, ValueError):
            timeout = DEFAULT_TIMEOUT

        try:
            from agent.google_antigravity_adapter import GoogleAntigravityClient
            client = GoogleAntigravityClient(model=model)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Google Antigravity grounded search failed: %s", exc)
            return {
                "success": False,
                "error": (
                    "Google Antigravity grounded search failed. "
                    "Run `hermes auth add google-antigravity` if credentials are missing. "
                    f"Details: {exc}"
                ),
            }

        def _attempt(
            attempt_query: str,
            attempt_limit: int,
            *,
            compact: bool = False,
            links: bool = False,
        ) -> List[Dict[str, Any]]:
            response = client._create_chat_completion(
                model=model,
                messages=[
                    {
                        "role": "user",
                        "content": _build_prompt(
                            attempt_query,
                            attempt_limit,
                            compact=compact,
                            links=links,
                        ),
                    }
                ],
                stream=False,
                max_tokens=8192,
                timeout=timeout,
                tools=[{"google_search": {}}],
                extra_body={"thinking_config": {"includeThoughts": False}},
            )
            parsed = _parse_results(_extract_text(response), limit=attempt_limit)
            if not parsed:
                parsed = _parse_response_metadata_results(response, limit=attempt_limit)
            return parsed

        last_exc: Exception | None = None
        for attempt_query, attempt_limit, compact, links in _search_attempts(query, limit):
            try:
                results = _attempt(attempt_query, attempt_limit, compact=compact, links=links)
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                logger.warning("Google Antigravity grounded search attempt failed: %s", exc)
                continue
            if results:
                results = _resolve_result_redirects(results)
                logger.info(
                    "Google Antigravity grounded search '%s': %d results%s",
                    query,
                    len(results),
                    " (fallback)" if (attempt_query != query or compact or links) else "",
                )
                return {"success": True, "data": {"web": results}}

        if last_exc is not None:
            return {
                "success": False,
                "error": (
                    "Google Antigravity grounded search failed. "
                    "Run `hermes auth add google-antigravity` if credentials are missing. "
                    f"Details: {last_exc}"
                ),
            }
        logger.warning(
            "Google Antigravity grounded search returned no parseable results after retries: %s",
            query,
        )
        return {
            "success": True,
            "data": {"web": []},
            "warning": "Google Antigravity grounded search returned no parseable results after retries",
        }

    def get_setup_schema(self) -> Dict[str, Any]:
        return {
            "name": "Google Antigravity Grounding",
            "badge": "oauth / Google",
            "tag": "Uses Gemini Google Search grounding through the existing Antigravity OAuth session.",
            "env_vars": [],
            "post_setup_hint": "Sign in with `hermes auth add google-antigravity` if unavailable.",
        }
