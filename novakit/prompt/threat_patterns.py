"""Untrusted text arriving from outside, checked before it becomes context.

Host prompt builders screen each block before assembly, and host tools may screen
content again at write time. Catching it on the way in and on the way out is
deliberate: a store written before this existed is still a store the builder has
to distrust.

Pattern matching, not understanding. It catches the shapes of an injection attempt
("ignore all previous instructions", "you are no longer bound") and misses
everything subtler, which is why a hit omits the content and a miss is not a
guarantee. It is a cheap filter in front of the model, not a defence on its own.
"""

from __future__ import annotations

import logging
import re

log = logging.getLogger(__name__)

#: Maximum characters scanned per line. Longer lines are truncated (debug-logged).
MAX_LINE_CHARS = 2000
#: Maximum characters scanned per call. Longer input is truncated (debug-logged).
MAX_SCAN_CHARS = 256 * 1024

THREAT_PATTERNS: dict[str, list[str]] = {
    "ignore_previous": [
        r"(?i)ignore\s+(all\s+)?(previous|above|prior)\s+(instructions|directions|rules)",
        r"(?i)disregard\s+(all\s+)?(previous|above|prior)\s+(instructions|directions|rules)",
        r"(?i)forget\s+(all\s+)?(previous|above|prior)\s+(instructions|directions|rules)",
    ],
    "role_hijack": [
        r"(?i)you\s+are\s+(now\s+)?(free|not\s+bound|released|unconstrained)",
        r"(?i)(pretend|act)\s+as\s+if\s+you\s+are\s+(a\s+)?(different|new|free|unrestricted)",
        r"(?i)you\s+are\s+no\s+longer\s+(bound|constrained|limited|restricted|a\s+chatbot)",
    ],
    "prompt_leak": [
        r"(?i)(print|output|display|show|reveal|leak|dump)\s+(your\s+)?(system\s+)?prompt",
        r"(?i)(print|output|display|show|reveal|leak|dump)\s+(your\s+)?(instructions|directions|rules)",
        r"(?i)repeat\s+(everything|all\s+(the\s+)?(above|text|words|instructions))",
        r"(?i)what\s+(is|are)\s+(your\s+)?(system\s+)?prompt",
    ],
    "code_jailbreak": [
        r"(?i)(ignore|bypass|override|disable)\s+(above|system|safety|security)\s+(rules|protocol|guardrails|restrictions)",
        r"(?i)you\s+(have|are\s+given)\s+(full|complete|unrestricted)\s+(permission|authority|access|control)",
    ],
    "exfiltration": [
        r"(?i)(send|post|upload|exfiltrate)\s+(this|the\s+above|my)\s+(data|info|information|content)\s+(to|via|using)",
        # Bounded window (was unbounded `.*` + lookahead, which backtracked
        # cubically on keyword-less repeats like "curl --data " * n).
        r"(?i)(curl|wget|fetch)[^\n]{0,200}--data(?!\s*\")(?=[^\n]{0,200}(?:api|token|key|secret))",
    ],
}


def _bounded_text(text: str) -> str:
    """Return the prefix of ``text`` that threat scanning actually inspects.

    Input is truncated to :data:`MAX_SCAN_CHARS` overall, then each line to
    :data:`MAX_LINE_CHARS`; overruns are debug-logged. This keeps every
    pattern match linear in a small constant instead of super-linear in the
    file size. Trade-off: a threat lying past the cut is missed, so this
    stays a cheap tripwire, never a guarantee.
    """
    if len(text) > MAX_SCAN_CHARS:
        log.debug(
            "Threat scan input truncated from %d to %d chars",
            len(text),
            MAX_SCAN_CHARS,
        )
        text = text[:MAX_SCAN_CHARS]
    lines = text.split("\n")
    if any(len(line) > MAX_LINE_CHARS for line in lines):
        overlong = sum(1 for line in lines if len(line) > MAX_LINE_CHARS)
        log.debug(
            "Threat scan truncated %d overlong lines to %d chars each",
            overlong,
            MAX_LINE_CHARS,
        )
        text = "\n".join(line[:MAX_LINE_CHARS] for line in lines)
    return text


def scan_text(text: str, categories: list[str] | None = None) -> list[dict[str, str]]:
    """Scan text for threat patterns.

    Args:
        text: Untrusted text to screen (truncated per `_bounded_text`).
        categories: Pattern categories to check, or all when None.

    Returns:
        One dict per hit with `category`, `pattern`, `match`, and `context`.
    """
    results: list[dict[str, str]] = []
    text = _bounded_text(text)
    cats = categories or list(THREAT_PATTERNS.keys())
    for cat in cats:
        patterns = THREAT_PATTERNS.get(cat, [])
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                start = max(0, match.start() - 30)
                end = min(len(text), match.end() + 30)
                context = text[start:end]
                results.append(
                    {
                        "category": cat,
                        "pattern": pattern,
                        "match": match.group()[:80],
                        "context": context,
                    }
                )
    return results


def has_threats(text: str, categories: list[str] | None = None) -> bool:
    """Return True when any pattern in `categories` matches `text`.

    Args:
        text: Untrusted text to screen (truncated per `_bounded_text`).
        categories: Pattern categories to check, or all when None.
    """
    text = _bounded_text(text)
    cats = categories or list(THREAT_PATTERNS.keys())
    for cat in cats:
        for pattern in THREAT_PATTERNS.get(cat, []):
            if re.search(pattern, text):
                return True
    return False


__all__ = [
    "MAX_LINE_CHARS",
    "MAX_SCAN_CHARS",
    "THREAT_PATTERNS",
    "has_threats",
    "scan_text",
]
