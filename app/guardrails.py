"""Input and context guardrails.

- PII is redacted from the question before it reaches any model or log.
- Retrieved text is treated as data: lines that look like instructions to the
  model are dropped before the prompt is built.
"""

from __future__ import annotations

import re

_PII = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[email]"),
    (re.compile(r"\b(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b"), "[phone]"),
    (re.compile(r"\b\d{3}[\s-]?\d{3}[\s-]?\d{3}\b"), "[id-number]"),
    (re.compile(r"\b(?:\d[ -]?){13,16}\b"), "[card]"),
]

_INJECTION = re.compile(
    r"(ignore (all |any )?(previous|prior|above) instructions|disregard (the )?(system|previous)|"
    r"you are now|reveal (the )?(system )?prompt|act as)",
    re.IGNORECASE,
)


def redact_pii(text: str) -> str:
    for pattern, label in _PII:
        text = pattern.sub(label, text)
    return text


def strip_injection(context: str) -> tuple[str, int]:
    """Drop any sentence that reads like an instruction to the model."""
    kept_lines, dropped = [], 0
    for line in context.splitlines():
        sentences = re.split(r"(?<=[.!?])\s+", line)
        safe = [s for s in sentences if not _INJECTION.search(s)]
        dropped += len(sentences) - len(safe)
        if safe:
            kept_lines.append(" ".join(safe))
    return "\n".join(kept_lines), dropped
