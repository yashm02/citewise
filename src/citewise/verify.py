"""Check every claim against its cited passage before the user sees it.

A claim survives only if:
  1. it cites a passage that was actually given to the model, and
  2. its quote really appears in that passage (ignoring case, spacing and
     typographic quote/dash differences).

The quote is also located precisely, so the citation can point to the exact
characters in the original document. Claims that fail are dropped and counted;
if none survive, the answer becomes "not found". This is the main defence
against hallucinated citations.
"""

import re
from dataclasses import dataclass

from citewise.llm import Claim
from citewise.retrieve import Hit

_TRANSLATE = str.maketrans(
    {"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", " ": " "}
)
MIN_QUOTE_WORDS = 3


@dataclass
class VerifiedClaim:
    claim: Claim
    hit: Hit
    quote_start: int  # offsets in the ORIGINAL document text
    quote_end: int


@dataclass
class Rejected:
    claim: Claim
    reason: str


def verify_claims(
    claims: list[Claim], hits: list[Hit]
) -> tuple[list[VerifiedClaim], list[Rejected]]:
    kept: list[VerifiedClaim] = []
    dropped: list[Rejected] = []
    for claim in claims:
        if not 1 <= claim.source <= len(hits):
            dropped.append(
                Rejected(claim, f"cites passage {claim.source}, which does not exist")
            )
            continue
        hit = hits[claim.source - 1]
        span = locate_quote(claim.quote, hit.text)
        if span is None:
            dropped.append(Rejected(claim, "quote not found in the cited passage"))
            continue
        kept.append(
            VerifiedClaim(
                claim, hit, hit.start_char + span[0], hit.start_char + span[1]
            )
        )
    return kept, dropped


def locate_quote(quote: str, passage: str) -> tuple[int, int] | None:
    """Character span of ``quote`` inside ``passage``, tolerant of whitespace,
    case and typographic punctuation; None if it is not there."""
    words = re.findall(r"\S+", quote.translate(_TRANSLATE).strip(" .\"'"))
    if len(words) < MIN_QUOTE_WORDS and len(quote.strip()) < 12:
        return None  # too short to prove anything
    pattern = r"\s+".join(re.escape(w) for w in words)
    m = re.search(pattern, passage.translate(_TRANSLATE), re.IGNORECASE)
    return (m.start(), m.end()) if m else None
