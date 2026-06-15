"""Google Antigravity grounded web search plugin."""

from __future__ import annotations

from plugins.web.google_antigravity.provider import GoogleAntigravityWebSearchProvider


def register(ctx) -> None:
    """Register the Google Antigravity grounded search provider."""
    ctx.register_web_search_provider(GoogleAntigravityWebSearchProvider())
