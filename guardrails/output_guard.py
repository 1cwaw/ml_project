"""Mask personal identifiers and remove links outside the explicit allow-list."""

from __future__ import annotations

import re
from urllib.parse import urlparse


ALLOWED_LINK_DOMAINS = {"zomato.com", "help.zomato.com"}
EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
PHONE_RE = re.compile(r"(?<!\d)\d{10}(?!\d)")
CARD_RE = re.compile(r"(?<!\d)\d{16}(?!\d)")
LINK_RE = re.compile(r"https?://[^\s<>\]\[(){}]+|www\.[^\s<>\]\[(){}]+", re.IGNORECASE)


def _link_allowed(link: str) -> bool:
    candidate = link if link.lower().startswith(("http://", "https://")) else f"https://{link}"
    host = (urlparse(candidate).hostname or "").casefold().rstrip(".")
    return any(host == domain or host.endswith("." + domain) for domain in ALLOWED_LINK_DOMAINS)


def guard_output(text: str) -> str:
    cleaned = EMAIL_RE.sub("[email redacted]", text)
    cleaned = PHONE_RE.sub("[phone redacted]", cleaned)
    cleaned = CARD_RE.sub("[card redacted]", cleaned)

    def replace_link(match: re.Match[str]) -> str:
        link = match.group(0)
        return link if _link_allowed(link) else "[link removed]"

    return LINK_RE.sub(replace_link, cleaned)
