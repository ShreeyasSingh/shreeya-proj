"""Per-question feedback for the student.

Given a student's answer and a reference answer, split the reference into
concepts (sentences / clauses) and report, for each one, whether the student
actually **asserted** it — not merely whether they wrote something on the
same topic.

That distinction is the whole point of this module. Cosine similarity between
Sentence-BERT embeddings measures topical relatedness, so it happily marks a
concept "covered" for an answer that shares the reference's vocabulary while
saying something wrong (or nothing at all). Coverage is therefore driven by a
BERT **cross-encoder** doing natural language inference (see
``src/entailment.py``), with cosine kept only as a weak secondary signal and
as the fallback when the NLI model is unavailable.

This is what gives a grade *meaning* in a classroom: a number alone doesn't
help a student improve, but "you covered photosynthesis being a plant process
but missed the bit about converting sunlight to chemical energy" does.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .bert_model import BertScorer
from .entailment import NliScorer, question_conditioned


# Heuristic sentence splitter — avoids the nltk punkt dependency for this path
# and is good enough for short reference answers.
_SENT_SPLIT_RE = re.compile(r"(?<=[\.\!\?])\s+|;\s+|\n+")

# Markers used to split a long sentence into separate propositions, so that a
# student who states half of a two-part reference gets roughly half credit
# instead of an all-or-nothing score. Ordered by how reliably they introduce a
# genuinely new claim. Bare relativisers (" which ", " that ") are deliberately
# excluded: splitting on them strands fragments like "Photosynthesis is the
# process by", which score meaninglessly under NLI.
_CLAUSE_MARKERS = (
    ", and ",
    ", which ",
    ", ",
    " to ",
    " and ",
    " but ",
    " because ",
    " so that ",
    " while ",
)

# Only sub-split sentences that are long enough to plausibly hold two claims,
# and only when both halves are substantial enough to stand alone.
_MIN_WORDS_TO_SUBSPLIT = 12
_MIN_CLAUSE_WORDS = 4

# SBERT cosine similarity between a short phrase and a long passage carries a
# baseline "keyword overlap" bias that has nothing to do with the answer
# actually demonstrating understanding: a single word lifted straight from a
# concept (e.g. the literal word "world" appearing in a 20-word sentence
# about the world) can score cosine ~0.55+ even though the student explained
# nothing. `length_confidence` scales down how much we trust the raw cosine
# signal when the student's text is much shorter than the text it's being
# compared against. Genuine paraphrases (naturally close in length to what
# they're explaining) are unaffected.
MIN_REFERENCE_WORDS_FOR_LENGTH_GUARD = 6
FULL_CONFIDENCE_LENGTH_RATIO = 0.4

# Cosine window used to turn a raw similarity into a [0,1] "did they address
# this concept" ramp. Deliberately much tighter than the old 0.20 floor:
# measured SBERT cosine for *unrelated* text sits near 0.0-0.15, while
# same-topic-but-wrong answers sit at 0.55-0.90, so a 0.20 floor handed most
# of the mark to anything vaguely on topic.
CONCEPT_COSINE_LOW = 0.45
CONCEPT_COSINE_HIGH = 0.85

# How much of a concept's score comes from entailment vs cosine, when the NLI
# model is available. Entailment dominates because cosine is actively
# misleading on the failure cases this module exists to catch (a negated
# answer scores cosine 0.93 against the concept it contradicts). Cosine still
# contributes a little so that near-misses degrade smoothly rather than
# snapping to zero.
CONCEPT_ENTAILMENT_WEIGHT = 0.85
CONCEPT_COSINE_WEIGHT = 0.15

# A concept is reported to the teacher as "covered" above this score. This is
# a *display* threshold — the mark itself uses the continuous score, so
# grading no longer depends on which side of a cliff an answer lands.
COVERAGE_THRESHOLD = 0.55

# Above this contradiction probability, the student's answer asserts the
# opposite of the concept, which is worse than not mentioning it: the concept
# scores 0 regardless of how similar the wording is.
CONTRADICTION_THRESHOLD = 0.5

# --- keyword-soup detection ------------------------------------------------
# An answer like "recursion function itself smaller problem same" is every
# content word of the reference with the grammar stripped out. It scores
# cosine 0.73 and, at whole-answer level, can even fool NLI into reporting
# entailment, because all the right words are present. What gives it away is
# structural: almost no function words (so no actual clause is being stated)
# combined with almost every content word lifted from the reference.
#
# A verbatim-correct answer copies just as heavily but keeps its grammar
# (function-word ratio ~0.45), so it is not penalised.
_FUNCTION_WORDS = frozenset(
    """
    a an the this that these those it its itself they them their his her our your my
    is are was were be been being am do does did doing have has had having
    can could will would shall should may might must
    of in on at to from by for with without into onto over under between among across
    and or but nor so yet because since while when where which who whom whose what how
    if then than as about against during through after before above below up down out
    not no never only also very more most such each other another same both few many
    """.split()
)
# Thresholds set from the measured distribution over tests/grading_cases.py.
# Function-word ratio for real prose (correct *and* wrong) sits at 0.38-0.71;
# keyword soup sits at 0.00-0.33. 0.35 separates them with no legitimate
# answer caught — the closest correct answer, "Mitochondria generate ATP for
# the cell through respiration", sits at 0.38 with 0.80 copied.
_MIN_TOKENS_FOR_SOUP_CHECK = 4
_SOUP_COPIED_RATIO = 0.75
_SOUP_FUNCTION_WORD_RATIO = 0.35

# Word order is what separates a *quotation* from a *bag of keywords*.
#
# The function-word ratio alone is not enough: a short factual sentence
# quoted straight from the reference ("Photosynthesis takes place in the
# chloroplasts of plant cells") has a ratio of 0.33 — below the soup gate —
# and was being scored as keyword soup and zeroed, even though it is a
# correct statement of one of the reference's claims.
#
# Measured bigram overlap with the reference is 1.00 for that quotation and
# 0.00-0.50 for every keyword-soup case, because stripping the grammar and
# reordering the words destroys adjacent word pairs. An answer above this
# threshold is reproducing the reference's phrasing, not shuffling its
# vocabulary, so the soup penalty does not apply.
_QUOTATION_BIGRAM_OVERLAP = 0.80


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _bigram_overlap(answer_tokens: list[str], reference_answer: str) -> float:
    """Fraction of the answer's adjacent word pairs that occur in the reference.

    High when the answer reproduces the reference's phrasing (a quotation),
    near zero when it reuses the same vocabulary in a different order (keyword
    soup), because reordering destroys adjacency.
    """
    if len(answer_tokens) < 2:
        return 1.0
    ref = _tokens(reference_answer)
    if len(ref) < 2:
        return 0.0
    ref_bigrams = {(ref[i], ref[i + 1]) for i in range(len(ref) - 1)}
    answer_bigrams = [
        (answer_tokens[i], answer_tokens[i + 1])
        for i in range(len(answer_tokens) - 1)
    ]
    hits = sum(1 for b in answer_bigrams if b in ref_bigrams)
    return hits / len(answer_bigrams)


def length_confidence(
    student_answer: str,
    reference_answer: str,
    min_reference_words: int = MIN_REFERENCE_WORDS_FOR_LENGTH_GUARD,
    full_confidence_ratio: float = FULL_CONFIDENCE_LENGTH_RATIO,
) -> float:
    """How much we trust the raw cosine signal, based on answer length.

    Returns 1.0 (no penalty) when either:
    - the reference itself is short (a one-word answer to a one-word
      question is legitimate, e.g. "What is H2O?" -> "water"), or
    - the student's answer is already a reasonable fraction of the
      reference's length.

    Ramps down linearly toward 0.0 as the student's answer gets much shorter
    than the reference, so a lone keyword pasted from a long reference can't
    ride cosine similarity's baseline "topic overlap" bias to a nonzero
    score.
    """
    ref_words = len(reference_answer.split())
    if ref_words < min_reference_words:
        return 1.0
    student_words = len(student_answer.split())
    ratio = student_words / ref_words
    if full_confidence_ratio <= 0:
        return 1.0
    return float(max(0.0, min(1.0, ratio / full_confidence_ratio)))


def structure_confidence(student_answer: str, reference_answer: str) -> float:
    """Detect keyword soup: reference content words with the grammar removed.

    Returns 1.0 for normal prose (including answers that legitimately reuse
    the reference's terminology, as long as they keep sentence structure) and
    ramps toward 0.0 for bag-of-keywords answers.

    The two signals combined are what make this specific: copying alone is
    fine (a verbatim-correct answer copies 100% of the content words but has
    a normal function-word ratio), and terse phrasing alone is fine (a short
    original answer copies little). Only *both together* indicate that the
    student pasted the reference's keywords without asserting anything.
    """
    toks = _tokens(student_answer)
    if len(toks) < _MIN_TOKENS_FOR_SOUP_CHECK:
        # Too short to judge structurally; `length_confidence` covers this.
        return 1.0

    ref_content = {t for t in _tokens(reference_answer) if t not in _FUNCTION_WORDS}
    if not ref_content:
        return 1.0

    content = [t for t in toks if t not in _FUNCTION_WORDS]
    if not content:
        return 1.0

    function_word_ratio = 1.0 - (len(content) / len(toks))
    copied_ratio = sum(1 for t in content if t in ref_content) / len(content)

    if copied_ratio < _SOUP_COPIED_RATIO:
        return 1.0
    if function_word_ratio >= _SOUP_FUNCTION_WORD_RATIO:
        return 1.0
    if _bigram_overlap(toks, reference_answer) >= _QUOTATION_BIGRAM_OVERLAP:
        # Reproduces the reference's word order: a quotation, not soup.
        return 1.0

    # Past both gates this is keyword regurgitation. Scale the penalty by how
    # *complete* the copying is: copying every content word while producing
    # no grammar means nothing was actually asserted, so the confidence goes
    # to zero. Scaling (rather than a flat veto) keeps the boundary smooth
    # for answers that only partly fit the pattern.
    excess = (copied_ratio - _SOUP_COPIED_RATIO) / (1.0 - _SOUP_COPIED_RATIO)
    return float(max(0.0, min(1.0, 1.0 - excess)))


def cosine_ramp(
    similarity: float,
    lo: float = CONCEPT_COSINE_LOW,
    hi: float = CONCEPT_COSINE_HIGH,
) -> float:
    """Map a raw cosine into [0, 1] over the informative part of its range."""
    if hi <= lo:
        raise ValueError("hi must be greater than lo")
    s = float(similarity)
    if s <= lo:
        return 0.0
    if s >= hi:
        return 1.0
    return (s - lo) / (hi - lo)


@dataclass
class ConceptFeedback:
    """One reference concept and how well the student addressed it.

    ``score`` is the continuous [0,1] measure the *mark* is computed from.
    ``covered`` is the boolean shown to the teacher, derived from ``score``.
    """

    concept: str
    similarity: float
    raw_similarity: float
    covered: bool
    score: float = 0.0
    entailment: float = 0.0
    contradiction: float = 0.0

    @property
    def contradicted(self) -> bool:
        """The student asserted the opposite of this concept."""
        return self.contradiction >= CONTRADICTION_THRESHOLD


# The definition's subject, read off the reference's first sentence:
# "Recursion is when..." -> "Recursion". Used to turn pronoun-led and
# subjectless concepts back into complete sentences (see `_complete_concept`).
_SUBJECT_RE = re.compile(
    r"^\s*(.+?)\s+(?:is|are|was|were|stands for|refers to|means|describes)\b",
    re.IGNORECASE,
)
_MAX_SUBJECT_WORDS = 6
_LEADING_PRONOUN_RE = re.compile(r"^(it|this|they|these|that)\b", re.IGNORECASE)
_LEADING_POSSESSIVE_RE = re.compile(r"^its\b", re.IGNORECASE)
# "a reliable, connection-oriented protocol": a comma between two adjectives
# of one noun phrase, not a boundary between two claims.
# Only right after a copula + article ("is a reliable,"), so "the powerhouse
# of the cell, producing ATP..." still splits into two claims.
_ADJECTIVE_LIST_COMMA_RE = re.compile(
    r"\b(?:is|are|was|were)\s+(?:a|an|the)\s+[\w-]+$", re.IGNORECASE
)


_QUESTION_TOPIC_RES = (
    re.compile(r"^\s*what\s+(?:does|do)\s+(.+?)\s+(?:stand for|mean|do)\s*\??\s*$", re.I),
    re.compile(r"^\s*(?:what|who)\s+(?:is|are|was|were)\s+(?:an?\s+|the\s+)?(.+?)\s*\??\s*$", re.I),
    re.compile(r"^\s*(?:define|explain|describe)\s+(?:an?\s+|the\s+)?(.+?)\s*[.?]?\s*$", re.I),
)


# "the function of the mitochondria" -> "the mitochondria"
_TOPIC_LEADIN_RE = re.compile(
    r"^(?:the\s+)?(?:main\s+)?(?:function|role|purpose|meaning|definition|"
    r"process|concept|use)\s+of\s+",
    re.I,
)


def _question_topic(question: str) -> str | None:
    """The thing a question asks about: "What does TCP stand for?" -> "TCP".

    Preferred over the reference's own subject. For "What does TCP stand
    for?" the reference begins "Transmission Control Protocol is...", so its
    subject is the *answer*; writing that into every concept let the NLI
    model, seeing the question in the premise, treat a vague "It is used in
    computers" as entailing them (0.95 vs 0.001 with "TCP").
    """
    for rx in _QUESTION_TOPIC_RES:
        m = rx.match(question or "")
        if m:
            topic = _TOPIC_LEADIN_RE.sub("", m.group(1)).strip(" ,")
            if 0 < len(topic.split()) <= _MAX_SUBJECT_WORDS:
                return topic
    return None


def _reference_subject(text: str) -> str | None:
    """The thing a reference answer defines, or None if it can't be read off."""
    first = _SENT_SPLIT_RE.split(text.strip(), maxsplit=1)[0]
    m = _SUBJECT_RE.match(first)
    if not m:
        return None
    subject = m.group(1).strip(" ,")
    words = subject.split()
    if not words or len(words) > _MAX_SUBJECT_WORDS:
        return None
    if _LEADING_PRONOUN_RE.match(subject) or _LEADING_POSSESSIVE_RE.match(subject):
        return None
    return subject


def _complete_concept(concept: str, subject: str | None) -> str:
    """Replace a leading pronoun with the reference's subject.

    Once a reference is split up, "It requires a base case to stop" has lost
    the sentence that said what "It" is, and the NLI model can no longer
    judge it: a student who wrote "...until it reaches a base case where it
    stops" scored 0.03 entailment against it, but 0.96 against "Recursion
    requires a base case to stop".
    """
    if not subject:
        return concept
    if _LEADING_POSSESSIVE_RE.match(concept):
        return _LEADING_POSSESSIVE_RE.sub(f"{subject}'s", concept, count=1)
    if _LEADING_PRONOUN_RE.match(concept):
        return _LEADING_PRONOUN_RE.sub(subject, concept, count=1)
    return concept


def _sub_split_clauses(sentence: str, subject: str | None = None) -> list[str]:
    """Split one long sentence into at most two propositions.

    With ``subject`` given, each half is kept a complete sentence the NLI
    model can judge on its own: a purpose clause cut at " to " gets the
    subject back ("solve a smaller instance..." becomes "Recursion is used to
    solve a smaller instance..."), and a comma inside an adjective list is
    not treated as a clause boundary.
    """
    if len(sentence.split()) < _MIN_WORDS_TO_SUBSPLIT:
        return [sentence]
    lowered = sentence.lower()
    for marker in _CLAUSE_MARKERS:
        idx = lowered.find(marker)
        if idx == -1:
            continue
        left = sentence[:idx].strip(" .;,")
        right = sentence[idx + len(marker) :].strip(" .;,")
        if subject and marker == ", " and _ADJECTIVE_LIST_COMMA_RE.search(left):
            continue
        if (
            len(left.split()) >= _MIN_CLAUSE_WORDS
            and len(right.split()) >= _MIN_CLAUSE_WORDS
        ):
            if subject:
                if marker == " to ":
                    right = f"{subject} is used to {right}"
                elif re.match(r"[a-z]+ing\b", right):
                    # "..., producing ATP" -> "The mitochondria is producing ATP"
                    right = f"{subject} is {right}"
                else:
                    right = _complete_concept(right, subject)
            return [left, right]
    return [sentence]


def split_into_concepts(
    text: str,
    min_words: int = 3,
    complete_sentences: bool = False,
    question: str = "",
) -> list[str]:
    """Split a reference answer into 'concepts' (sentences / clauses).

    Fragments shorter than ``min_words`` are merged *forward* into the next
    fragment rather than dropped outright. This matters for reference answers
    pasted from a word processor / PDF, where a stray line break can split a
    sentence's lead-in word onto its own line (e.g. "Recursion\\nis when a
    function calls itself.") — naively dropping the too-short "Recursion"
    fragment would silently remove it from concept-coverage feedback, so a
    student who explicitly said "recursion" would never get credit for it.

    A short *trailing* fragment with nothing left to merge into (e.g. "OK."
    tacked on the end of a reference) is still dropped as filler, since it
    carries no gradable content of its own.

    Long sentences are then sub-split into separate propositions so that a
    student who states half of a two-part reference receives roughly half
    credit rather than an all-or-nothing score.

    ``complete_sentences=True`` (used for reference answers) makes every
    concept a standalone sentence: leading pronouns are replaced with the
    subject the reference defines, and clauses split off a longer sentence
    keep that subject. Without it, NLI is asked to judge fragments like "It
    requires a base case to stop" or "solve a smaller instance of the same
    problem", and under-credits students who stated them correctly. Student
    answers are split with the default so their text is never rewritten.
    The subject is the question's topic when ``question`` names one, else
    the subject of the reference's first sentence.
    """
    if not text:
        return []
    raw_parts = [p.strip(" .;,\n\r\t") for p in _SENT_SPLIT_RE.split(text.strip())]
    raw_parts = [p for p in raw_parts if p]
    if not raw_parts:
        return []

    sentences: list[str] = []
    pending = ""
    for part in raw_parts:
        combined = f"{pending} {part}".strip() if pending else part
        if len(combined.split()) >= min_words:
            sentences.append(combined)
            pending = ""
        else:
            pending = combined

    if not sentences and text.strip():
        sentences = [text.strip()]

    subject = None
    if complete_sentences:
        subject = _question_topic(question) or _reference_subject(text)
    out: list[str] = []
    for sentence in sentences:
        sentence = _complete_concept(sentence, subject)
        out.extend(_sub_split_clauses(sentence, subject))
    return [c[0].upper() + c[1:] for c in out] if subject else out


def concept_feedback(
    student_answer: str,
    reference_answer: str,
    bert: BertScorer,
    nli: NliScorer | None = None,
    question: str = "",
    coverage_threshold: float = COVERAGE_THRESHOLD,
) -> list[ConceptFeedback]:
    """For each concept in the reference, report how well the student covered it.

    Scoring per concept, in order of authority:

    1. **Contradiction** — if the answer asserts the opposite of the concept,
       the concept scores 0. This is the signal cosine cannot produce: a
       negated answer sits at cosine ~0.93 against the very claim it denies.
    2. **Entailment** — does the answer actually assert this concept? The
       question is prepended to the answer so the model can resolve the
       pronouns short answers rely on ("It is when a function calls itself").
    3. **Cosine** — a small contribution for smooth partial credit, and the
       sole signal when the NLI model is unavailable.

    ``similarity`` on the returned objects remains the length-discounted
    cosine (unchanged meaning), while ``score`` carries the blended value the
    mark is actually computed from.
    """
    concepts = split_into_concepts(
        reference_answer, complete_sentences=True, question=question
    )
    if not concepts or not student_answer.strip():
        return []

    student_emb = bert.encode([student_answer])  # (1, d)
    concept_embs = bert.encode(concepts)         # (n, d)
    sims = (concept_embs * student_emb).sum(axis=1)  # both rows are L2-normalised

    use_nli = nli is not None and nli.available
    if use_nli:
        # Each concept is checked against two premises and the better reading
        # is kept:
        #
        #   1. the whole answer, and
        #   2. each individual sentence of the answer.
        #
        # A multi-sentence premise is out of distribution for a cross-encoder
        # trained on single-sentence pairs, and it collapses: on a 7-claim
        # reference, "Chlorophyll absorbs light from the sun" scored 0.110
        # entailment when embedded in a 3-sentence answer, but 0.962 when
        # that sentence was the premise on its own. The whole-answer reading
        # is still kept because some claims are only entailed by combining
        # several sentences.
        whole_premise = question_conditioned(question, student_answer)
        sentences = split_into_concepts(student_answer) or [student_answer]
        premises = [whole_premise]
        if len(sentences) > 1:
            premises += [question_conditioned(question, s) for s in sentences]

        pairs = [(p, c) for c in concepts for p in premises]
        flat = nli.predict(pairs)
        probs = [flat[i * len(premises) : (i + 1) * len(premises)] for i in range(len(concepts))]
    else:
        probs = None

    out = []
    for i, (concept, sim) in enumerate(zip(concepts, sims)):
        raw = float(np.clip(sim, 0.0, 1.0))
        confidence = length_confidence(student_answer, concept)
        adjusted = raw * confidence
        ramp = cosine_ramp(adjusted)

        if probs is not None:
            readings = probs[i]
            entail = max(p.entailment for p in readings)
            # Contradiction is reported against the whole answer only. A
            # single sentence that merely doesn't mention the concept is
            # routinely scored as "contradiction" rather than "neutral", so
            # taking the max across sentences would brand almost every
            # partial answer as contradictory.
            contra = readings[0].contradiction
            score = (
                CONCEPT_ENTAILMENT_WEIGHT * entail + CONCEPT_COSINE_WEIGHT * ramp
            )
            if contra >= CONTRADICTION_THRESHOLD:
                score = 0.0
        else:
            entail, contra = 0.0, 0.0
            score = ramp

        score = float(max(0.0, min(1.0, score)))
        out.append(
            ConceptFeedback(
                concept=concept,
                similarity=adjusted,
                raw_similarity=raw,
                covered=score >= coverage_threshold,
                score=score,
                entailment=float(entail),
                contradiction=float(contra),
            )
        )
    return out


def feedback_summary(feedback: list[ConceptFeedback]) -> str:
    """One-line teacher-facing summary."""
    if not feedback:
        return "No concepts to evaluate."
    covered = [f for f in feedback if f.covered]
    missed = [f for f in feedback if not f.covered]
    contradicted = [f for f in feedback if f.contradicted]
    summary = (
        f"Covered {len(covered)} of {len(feedback)} concepts. "
        f"Missed: {len(missed)}."
    )
    if contradicted:
        summary += f" Contradicted: {len(contradicted)}."
    return summary
