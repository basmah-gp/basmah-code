# Track 1: detects explicit sensitive data (keys, passwords, IDs, IBANs, cards).

from __future__ import annotations

import re

from .text import normalize


def luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


def iban_ok(iban: str) -> bool:
    s = iban.replace(" ", "").upper()
    s = s[4:] + s[:4]
    num = "".join(str(int(c, 36)) for c in s)
    return int(num) % 97 == 1


def _digits(s: str) -> str:
    return re.sub(r"\D", "", s)


PATTERNS: list[tuple[str, str, re.Pattern, object]] = [
    ("api_key_openai", "BLOCK", re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"), None),
    ("api_key_aws", "BLOCK", re.compile(r"\bAKIA[0-9A-Z]{16}\b"), None),
    ("api_key_github", "BLOCK", re.compile(r"\bghp_[A-Za-z0-9]{36}\b"), None),
    ("api_key_google", "BLOCK", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b"), None),
    ("private_key", "BLOCK", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), None),
    ("password", "BLOCK",
     re.compile(r"(?i)\b(?:password|passwd|pwd|pass)\s*[:=]\s*\S+|كلمة\s+(?:المرور|السر)\s*[:=：]\s*\S+"),
     None),
    ("iban_sa", "BLOCK", re.compile(r"\bSA\d{2}(?:\s?[0-9A-Z]{4}){5}\b", re.I),
     lambda m: iban_ok(m)),
    ("card_number", "BLOCK", re.compile(r"(?<![\d\-])(?:\d[ \-]?){12,18}\d(?![\d\-])"),
     lambda m: 13 <= len(_digits(m)) <= 19 and luhn_ok(_digits(m))),
    ("national_id", "BLOCK", re.compile(r"(?<!\d)[12]\d{9}(?!\d)"),
     lambda m: luhn_ok(m)),
    ("email", "WARN", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"), None),
    ("phone_sa", "WARN", re.compile(r"(?<!\d)(?:\+9665|009665|05)\d{8}(?!\d)"), None),
]


def scan(text: str) -> list[tuple[str, str, int, int]]:
    t = normalize(text)
    hits: list[tuple[str, str, int, int]] = []
    taken: list[tuple[int, int]] = []
    for name, sev, rx, check in PATTERNS:
        for m in rx.finditer(t):
            s, e = m.span()
            if any(s < te and ts < e for ts, te in taken):
                continue
            if check is not None and not check(m.group(0)):
                continue
            hits.append((name, sev, s, e))
            taken.append((s, e))
    return sorted(hits, key=lambda h: h[2])


def action_of(hits) -> str:
    if any(h[1] == "BLOCK" for h in hits):
        return "BLOCK"
    if hits:
        return "WARN"
    return "SAFE"
