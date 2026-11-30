"""Text similarity: duplicate questions, continuations, repeated transcripts."""

from __future__ import annotations

import difflib
import re

from . import state


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", " ".join(text.lower().split()))


_STOP = set("""a an the and or of to in on for with by is are was be this that these those it its
as at from into than then there their them they you your we our i me my can could would should will
what which who whom whose how why when where does do did given return write find solve problem
question code function example input output use used using each such any all one same""".split())


def code_bits(text: str) -> list[str]:
    """Numbers and operator/bracket runs, in order (what norm() throws away)."""
    return re.findall(r"\d+|[*+\-/%=<>!\[\](){}]+", text)


def keywords(text: str) -> set[str]:
    return {w for w in norm(text).split() if len(w) > 2 and w not in _STOP}


# Words that flip a question's meaning: "flip it using a loop" vs "…without a loop",
# "is it thread-safe" vs "isn't it". Near-identical wording with a different set of
# these is a different question.
_FLIPS = re.compile(r"\b(without|not|no|never|cannot|cant|dont|doesnt|isnt|arent|wont|"
                    r"wouldnt|shouldnt|couldnt|except|instead|unlike|vs|versus|before|after)\b")


def _flips(text: str) -> set[str]:
    return set(_FLIPS.findall(norm(text)))


def is_duplicate(question: str, wording_only: bool = False) -> bool:
    """True if this question (or a rewording of it) was already answered.

    Two checks: near-identical text (catches small rewordings of short
    questions), and shared key words (catches the same problem described
    differently, e.g. LeetCode's page text vs. a screenshot of it).
    Callers hold state.state_lock.
    """
    q, q_words = norm(question), keywords(question)
    q_code = code_bits(question)
    q_flips = _flips(question)
    for prev in state.answered[-50:]:
        p, p_words = norm(prev), keywords(prev)
        if q_flips != _flips(prev):
            continue  # same words, opposite meaning ("using a loop" / "without a loop")
        # Near-identical wording — but "x*2, range(3)" vs "x**2, range(5)" differ.
        if q_code == code_bits(prev) and (
                q == p or difflib.SequenceMatcher(None, q, p).ratio() >= 0.9):
            return True
        if wording_only:  # a follow-up shares its topic's words on purpose
            continue
        # Shared key words only mean "the same question" for long ones — the same
        # coding problem read from the page and from a screenshot. Short spoken
        # questions on one topic share words without being the same question.
        smaller = min(len(q_words), len(p_words))
        if smaller >= 10 and len(q_words & p_words) / smaller >= 0.6:
            return True
    return False


def contains_question(combined: str, earlier: str) -> bool:
    """A real continuation keeps most of the earlier question's words.

    "…design of a RAG application" + "that needs to work on numerical data"
    comes back as one question that includes the first; a follow-up like
    "Can you elaborate on how you evaluated it?" doesn't, so it stays a
    question of its own.
    """
    before = keywords(earlier)
    return bool(before) and len(before & keywords(combined)) / len(before) >= 0.6


def copies_earlier_speech(said: str) -> bool:
    """True if a new transcript is a copy of what was already heard."""
    new = norm(said)
    if len(new) < 12:  # "okay", "yes": short phrases really do recur
        return False
    with state.state_lock:
        earlier = [norm(t["text"]) for t in state.transcript[-12:]]
    joined = " ".join(earlier)
    return new in joined or any(
        difflib.SequenceMatcher(None, new, old).ratio() >= 0.85 for old in earlier)