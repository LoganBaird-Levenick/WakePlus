"""Confusable-phrase generation for hard-negative synthesis.

Strategy (LLM-Synth4KWS, Interspeech 2025; OpenWakeWord adversarial texts):
take the target phrase, apply phonetically-plausible edits (onset/rime
substitutions, dropped/added function words, shared-prefix traps), and rank
by edit/phoneme distance so the hardest near-misses get the most training
weight. Without a phonemizer installed, character-level Levenshtein on a
normalised form is the fallback ranking — good enough to order candidates,
not a phonetic model.
"""
from __future__ import annotations

import re


def normalise(text: str) -> str:
    return re.sub(r"[^a-z ]", "", text.lower()).strip()


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def phoneme_distance(a: str, b: str) -> int:
    """Phoneme Levenshtein if epitran is available, else normalised text."""
    try:
        import epitran  # optional
        epi = epitran.Epitran("eng-Latn")
        pa, pb = epi.transliterate(a), epi.transliterate(b)
        return levenshtein(pa, pb)
    except Exception:
        return levenshtein(normalise(a), normalise(b))


_ONSETS = ["hey", "okay", "hi", "hello", ""]
_WAKE_ALTS = ["wake", "make", "take", "wake up", "wakeup", "wake plus", "mega", "wake bus"]
_PLUS_ALTS = ["plus", "bus", "pluss", "blush", "pods", "claw", "call"]


def generate_confusables(phrase: str = "Hey WakePlus") -> list[dict]:
    cands: set[str] = set()
    for onset in _ONSETS:
        for wake in _WAKE_ALTS:
            for plus in _PLUS_ALTS:
                cands.add(" ".join(p for p in [onset, wake, plus] if p))
    cands.update([
        "wake up", "wake up please", "hey wake up call", "awake plus",
        "hey wake", "wake plus wake", "hey google", "hey alexa", "hey jarvis",
        "okay google", "what's the weather", "set a timer",
    ])
    cands.discard(normalise(phrase))
    ranked = sorted(cands, key=lambda t: (phoneme_distance(phrase, t), t))
    return [{"text": t, "distance": phoneme_distance(phrase, t)} for t in ranked]


def curated_confusables() -> list[dict]:
    """Hand-audited suite shipped in configs/phrases.yaml (kept in code so
    tests/benchmarks do not depend on the YAML being present)."""
    texts = [
        "Hey wake up", "Wake up", "Hey wake bus", "Hey make plus", "Hey take plus",
        "Okay wake up", "Hey wake blush", "Wake plus wake", "Hey wake claw",
        "Hey whale plus", "Hey wake pods", "Awake plus", "Hey wake-up call",
        "Wake up please", "Hey Google", "Hey Alexa", "Hey Jarvis", "Okay Google",
    ]
    return [{"text": t, "distance": phoneme_distance("Hey WakePlus", t)} for t in texts]
