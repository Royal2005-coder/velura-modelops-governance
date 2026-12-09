"""Upstream PII/PAN Redaction Middleware (applied BEFORE LLM inference and BEFORE Langfuse/OTel export)."""

from __future__ import annotations

import copy
import re
from typing import Any

# Luhn-candidate PAN sequences: 13 to 19 digits optionally separated by single space or hyphen
_PAN_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
# Vietnamese CCCD: 12 digits starting with 0
_CCCD_RE = re.compile(r"\b0\d{11}\b")
# Vietnamese phone numbers: +84 / 84 / 0 (with optional space/dot/dash) followed by mobile prefix (3,5,7,8,9) and 8 digits
_VN_PHONE_RE = re.compile(r"(?<!\d)(?:\+?84|0)[ .-]?(?:3|5|7|8|9)(?:[ .-]?[0-9]){8}(?!\d)")
# Email addresses
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def luhn_check(digits: str) -> bool:
    """Return True if digit string passes standard Luhn modulus-10 check."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse = digits[::-1]
    for idx, ch in enumerate(reverse):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def redact_text(text: str) -> tuple[str, list[str]]:
    """Redact PANs (Luhn-checked), CCCD, VN phones, and emails from text.

    Returns `(redacted_text, list_of_redaction_types)`.
    """
    found: list[str] = []

    def _replace_pan(match: re.Match[str]) -> str:
        raw = match.group(0)
        digits = re.sub(r"[ -]", "", raw)
        if luhn_check(digits):
            found.append("PAN")
            return "[REDACTED_PAN]"
        return raw

    out = _PAN_CANDIDATE_RE.sub(_replace_pan, text)
    if _CCCD_RE.search(out):
        found.append("CCCD")
        out = _CCCD_RE.sub("[REDACTED_CCCD]", out)
    if _VN_PHONE_RE.search(out):
        found.append("PHONE")
        out = _VN_PHONE_RE.sub("[REDACTED_PHONE]", out)
    if _EMAIL_RE.search(out):
        found.append("EMAIL")
        out = _EMAIL_RE.sub("[REDACTED_EMAIL]", out)
    return out, sorted(set(found))


def redact_payload(obj: Any) -> tuple[Any, list[str]]:
    """Recursively redact PII/PAN in strings, lists, and dicts."""
    if isinstance(obj, str):
        return redact_text(obj)
    if isinstance(obj, list):
        items = []
        types: set[str] = set()
        for item in obj:
            red, t = redact_payload(item)
            items.append(red)
            types.update(t)
        return items, sorted(types)
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        types_d: set[str] = set()
        for k, v in obj.items():
            red_v, t = redact_payload(v)
            out[k] = red_v
            types_d.update(t)
        return out, sorted(types_d)
    return copy.deepcopy(obj), []


def contains_sensitive_pii(text: str) -> bool:
    """Return True if raw unredacted PAN/CCCD/VN phone/email is present."""
    _, types = redact_text(text)
    return len(types) > 0
