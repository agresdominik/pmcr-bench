"""Shared HTTP client with polite retries."""

from __future__ import annotations

import time

import httpx

USER_AGENT = "pmcr/0.1 (research dataset builder)"
RETRY_STATUS = {429, 500, 502, 503, 504}


def make_client(timeout: float = 60.0) -> httpx.Client:
    return httpx.Client(
        headers={"User-Agent": USER_AGENT},
        timeout=httpx.Timeout(timeout, connect=15.0),
        follow_redirects=True,
        limits=httpx.Limits(max_connections=16, max_keepalive_connections=16),
    )


def get(client: httpx.Client, url: str, params: dict | None = None, tries: int = 5) -> httpx.Response:
    """GET with exponential backoff on transport errors and 429/5xx."""
    delay = 1.0
    for attempt in range(tries):
        try:
            resp = client.get(url, params=params)
        except httpx.TransportError:
            if attempt == tries - 1:
                raise
            time.sleep(delay)
            delay *= 2
            continue
        if resp.status_code in RETRY_STATUS and attempt < tries - 1:
            retry_after = resp.headers.get("retry-after", "")
            time.sleep(float(retry_after) if retry_after.isdigit() else delay)
            delay *= 2
            continue
        return resp
    raise RuntimeError("unreachable")
