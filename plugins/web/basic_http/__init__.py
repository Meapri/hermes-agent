"""Basic HTTP extract plugin — bundled, auto-loaded."""

from __future__ import annotations

from plugins.web.basic_http.provider import BasicHTTPExtractProvider


def register(ctx) -> None:
    """Register the basic HTTP extraction provider."""
    ctx.register_web_search_provider(BasicHTTPExtractProvider())
