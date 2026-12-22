"""Character error rate with the normalization the paper specifies: Unicode NFC,
case folding, whitespace collapse, inter-word spaces kept."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_WHITESPACE_RE = re.compile(r"\s+")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.casefold()
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


@dataclass
class CerCounts:
    substitutions: int
    deletions: int
    insertions: int
    ref_len: int

    @property
    def cer(self) -> float:
        if self.ref_len == 0:
            return 0.0
        return (self.substitutions + self.deletions + self.insertions) / self.ref_len


def _edit_ops(ref: str, hyp: str) -> tuple[int, int, int]:
    """Levenshtein alignment at the character level; returns (substitutions, deletions,
    insertions) for turning ref into hyp."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,         # deletion
                dp[i][j - 1] + 1,         # insertion
                dp[i - 1][j - 1] + cost,  # substitution / match
            )

    # Backtrack to split the total edit distance into S/D/I.
    i, j = n, m
    subs = dele = ins = 0
    while i > 0 or j > 0:
        if (
            i > 0
            and j > 0
            and dp[i][j] == dp[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1)
        ):
            if ref[i - 1] != hyp[j - 1]:
                subs += 1
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            dele += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return subs, dele, ins


def character_error_rate(reference: str, hypothesis: str) -> CerCounts:
    ref = normalize(reference)
    hyp = normalize(hypothesis)
    subs, dele, ins = _edit_ops(ref, hyp)
    return CerCounts(substitutions=subs, deletions=dele, insertions=ins, ref_len=len(ref))


def corpus_cer(references: list[str], hypotheses: list[str]) -> float:
    """Pooled CER over a whole test set: sum edits / sum reference characters, matching
    the paper's Eq. (3) (not an average of per-utterance CERs)."""
    total_edits = 0
    total_ref = 0
    for ref, hyp in zip(references, hypotheses):
        c = character_error_rate(ref, hyp)
        total_edits += c.substitutions + c.deletions + c.insertions
        total_ref += c.ref_len
    return total_edits / total_ref if total_ref else 0.0
