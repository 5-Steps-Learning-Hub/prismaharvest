"""Zero-dependency HTTP/JSON/XML client with exponential backoff and Retry-After handling."""
from __future__ import annotations

import datetime as dt
import email.utils
import json
import os
import ssl
import time
from typing import Dict, Tuple
import urllib.error
import urllib.request

DEFAULT_UA = "prismaharvest/1.0.0 (+https://orcid.org/0009-0002-6652-3544; PRISMA2020-PRISMAS-Toolkit)"
SSL_CTX = ssl.create_default_context()


def resolve_user_agent(polite_mailto: str = "") -> str:
    env_ua = os.environ.get("PRISMAHARVEST_USER_AGENT", "").strip()
    if env_ua:
        return env_ua
    if polite_mailto:
        return f"prismaharvest/1.0.0 (mailto:{polite_mailto})"
    return DEFAULT_UA


def _compute_retry_delay(
    err: urllib.error.HTTPError | None,
    attempt: int,
    base_delay: float = 1.5,
    max_delay: float = 60.0,
    max_retry_after: float = 600.0,
) -> float:
    """Compute exponential backoff delay, honoring server HTTP Retry-After directives up to max_retry_after."""
    exp_delay = min(max_delay, base_delay * (2 ** attempt))
    if err is not None and err.headers is not None:
        ra = err.headers.get("Retry-After")
        if ra:
            ra_str = ra.strip()
            if ra_str.isdigit():
                return min(max_retry_after, max(float(ra_str), exp_delay))
            try:
                parsed_dt = email.utils.parsedate_to_datetime(ra_str)
                if parsed_dt.tzinfo is None:
                    parsed_dt = parsed_dt.replace(tzinfo=dt.timezone.utc)
                delta = (parsed_dt - dt.datetime.now(dt.timezone.utc)).total_seconds()
                if delta > 0:
                    return min(max_retry_after, max(delta, exp_delay))
            except Exception:
                pass
    return exp_delay


def http_get_bytes_logged(
    url: str,
    timeout: int = 25,
    max_retries: int = 3,
    polite_mailto: str = "",
) -> Tuple[bytes, int, int]:
    """Fetch URL bytes with exponential backoff and Retry-After support on HTTP 429/5xx.

    Returns (payload_bytes, http_status, retries_used) on success, and attaches
    `prismaharvest_retries_used` and `prismaharvest_http_status` to any terminal exception.
    """
    ua = resolve_user_agent(polite_mailto)
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": ua})
            with urllib.request.urlopen(req, timeout=timeout, context=SSL_CTX) as resp:
                return resp.read(), int(resp.status), attempt
        except urllib.error.HTTPError as err:
            last_exc = err
            if err.code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                time.sleep(_compute_retry_delay(err, attempt))
                continue
            setattr(err, "prismaharvest_retries_used", attempt)
            setattr(err, "prismaharvest_http_status", int(err.code))
            raise
        except Exception as err:
            last_exc = err
            if attempt + 1 < max_retries:
                time.sleep(_compute_retry_delay(None, attempt))
                continue
            setattr(err, "prismaharvest_retries_used", attempt)
            setattr(err, "prismaharvest_http_status", -1)
            raise
    if last_exc:
        setattr(last_exc, "prismaharvest_retries_used", max(0, max_retries - 1))
        raise last_exc
    return b"", 0, max_retries


def http_get_json(url: str, timeout: int = 25, max_retries: int = 3, polite_mailto: str = "") -> Dict:
    raw, _, _ = http_get_bytes_logged(url, timeout=timeout, max_retries=max_retries, polite_mailto=polite_mailto)
    return json.loads(raw.decode("utf-8", errors="replace"))
