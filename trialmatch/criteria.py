"""Clean free-text eligibility criteria and split them into individual rules.

Real criteria text is messy: markdown escapes (`\\>`), headings with odd spacing
("Inclusion Criteria :"), bullets as '-', '*', '1.', 'a)', nested lists, wrapped lines and
NCI-style sub-headings ("PATIENT CHARACTERISTICS:"). The output is one row per rule:
(kind = inclusion / exclusion / unspecified, position, optional sub-heading context, text).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MARKDOWN_ESCAPE_RE = re.compile(r"\\([<>=*_#\[\]()~+\-.])")
HEADER_RE = re.compile(
    r"^[\s\-*•]*(?:key\s+|main\s+|general\s+)?(?P<kind>inclusion|exclusion)\s+criteria\b(?P<rest>.*)$",
    re.I,
)
ITEM_RE = re.compile(
    r"^\s*(?:[-*•·o]|\d{1,2}[.)]|[a-zA-Z][.)]|\((?:\d{1,2}|[a-z]|[ivx]{1,4})\)|[ivx]{1,4}[.)])\s+"
)
SUBHEADING_RE = re.compile(r"^[A-Z][A-Za-z /&,()\-]{2,60}:$")


@dataclass(frozen=True)
class CriterionItem:
    kind: str  # "inclusion" | "exclusion" | "unspecified"
    position: int
    text: str
    context: str | None = None  # sub-heading such as "PATIENT CHARACTERISTICS"


def clean_text(text: str) -> str:
    """Remove markdown escapes and squeeze spaces, but keep line structure."""
    text = MARKDOWN_ESCAPE_RE.sub(r"\1", text.replace("\r\n", "\n"))
    lines = [re.sub(r"[ \t\u00a0]+", " ", line).strip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def _header(line: str) -> tuple[str, str] | None:
    """If the line is an 'Inclusion/Exclusion Criteria' heading, return (kind, inline text)."""
    match = HEADER_RE.match(line)
    if not match:
        return None
    rest = match.group("rest").strip()
    if ":" in rest[:60]:  # "Inclusion Criteria for patients: aged 18..." -> keep "aged 18..."
        rest = rest.split(":", 1)[1].strip()
    elif len(rest) > 60:  # a long sentence that merely starts with the words
        return None
    return match.group("kind").lower(), rest


def split_criteria(raw: str) -> tuple[list[CriterionItem], str]:
    """Return (items, structure) where structure is one of
    'both', 'inclusion_only', 'exclusion_only', 'unstructured', 'empty'."""
    text = clean_text(raw)
    if not text:
        return [], "empty"

    items: list[CriterionItem] = []
    kinds_seen: set[str] = set()
    kind = "unspecified"
    context: str | None = None
    current: list[str] = []

    def flush() -> None:
        if current:
            body = " ".join(current).strip()
            if len(body) >= 3:
                items.append(CriterionItem(kind, len(items), body, context))
            current.clear()

    for line in text.split("\n"):
        if not line:
            flush()
            continue
        header = _header(line)
        if header:
            flush()
            kind, inline = header
            kinds_seen.add(kind)
            context = None
            if inline:
                current.append(inline)
            continue
        bullet = ITEM_RE.match(line)
        if bullet:
            flush()
            line = line[bullet.end() :]
        # NCI-style ALL-CAPS sub-headings ("DISEASE CHARACTERISTICS:") give context to the
        # rules below them. Lowercase lines ending in ':' ("Women who are:") stay rules.
        if SUBHEADING_RE.match(line) and line.isupper() and len(line.split()) <= 6:
            flush()
            context = line.rstrip(":").strip()
            continue
        current.append(line)
    flush()

    if not items:
        return [], "empty"
    if kinds_seen == {"inclusion", "exclusion"}:
        structure = "both"
    elif kinds_seen == {"inclusion"}:
        structure = "inclusion_only"
    elif kinds_seen == {"exclusion"}:
        structure = "exclusion_only"
    else:
        structure = "unstructured"
    return items, structure
