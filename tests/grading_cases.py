"""Labeled grading benchmark shared by tests and the tuning script.

Each case is ``(question, reference, student_answer, band)`` where ``band`` is
the mark range a human teacher would consider defensible, expressed as a
fraction of the question's max mark:

    "full"    1.00 - 0.80   clearly correct (possibly paraphrased)
    "partial" 0.75 - 0.30   covers some of the reference, misses the rest
    "zero"    0.20 - 0.00   wrong, vague, contradictory, or keyword soup

These bands are deliberately wide — the point is not to pin down an exact
mark but to catch the failure mode this benchmark was written for: *wrong
and vague answers scoring near full marks* because cosine similarity between
a bi-encoder's embeddings measures topical relatedness, not correctness.

The "zero" cases are the important ones. Several of them score HIGHER raw
cosine similarity against the reference than the genuinely correct answers
do (a negated answer scores ~0.89 where a correct paraphrase scores ~0.64),
which is why cosine alone can never grade these correctly.
"""

FULL = "full"
PARTIAL = "partial"
ZERO = "zero"

# Bands are contiguous on purpose. An earlier version left gaps (0.20-0.30 and
# 0.75-0.80) which meant a real mark could belong to no band at all and be
# counted as a failure for landing between two acceptable verdicts. The
# boundaries are fuzzy human judgements, not thresholds the grader targets.
BAND_RANGES = {
    FULL: (0.78, 1.00),
    PARTIAL: (0.20, 0.78),
    ZERO: (0.00, 0.20),
}

Q_REC = "What is recursion?"
REF_REC = (
    "Recursion is when a function calls itself to solve a smaller instance "
    "of the same problem."
)

Q_PHOTO = "What is photosynthesis?"
REF_PHOTO = (
    "Photosynthesis is the process by which plants convert sunlight into "
    "chemical energy stored in glucose."
)

Q_MITO = "What is the function of the mitochondria?"
REF_MITO = (
    "The mitochondria is the powerhouse of the cell, producing ATP through "
    "cellular respiration."
)

Q_HTTP = "What does HTTP status code 404 mean?"
REF_HTTP = (
    "A 404 status code means the server could not find the requested "
    "resource."
)

Q_OSMO = "Define osmosis."
REF_OSMO = (
    "Osmosis is the movement of water molecules across a semi-permeable "
    "membrane from a region of low solute concentration to high solute "
    "concentration."
)


CASES: list[tuple[str, str, str, str]] = [
    # ---------------- clearly correct (must stay high) ----------------
    (Q_REC, REF_REC,
     "A function that invokes itself on a smaller input until it reaches a base case.",
     FULL),
    (Q_REC, REF_REC,
     "It's when a method keeps calling itself with simpler inputs until a stopping condition.",
     FULL),
    (Q_REC, REF_REC,
     "Recursion is when a function calls itself to solve a smaller instance of the same problem.",
     FULL),
    (Q_PHOTO, REF_PHOTO,
     "Plants use sunlight to make sugar, storing the energy chemically.",
     FULL),
    (Q_PHOTO, REF_PHOTO,
     "It is how green plants turn light from the sun into glucose, which stores chemical energy.",
     FULL),
    (Q_MITO, REF_MITO,
     "Mitochondria generate ATP for the cell through respiration.",
     FULL),
    (Q_HTTP, REF_HTTP,
     "It means the resource the client asked for could not be found on the server.",
     FULL),
    (Q_OSMO, REF_OSMO,
     "Water moves through a semi-permeable membrane from a dilute solution to a more concentrated one.",
     FULL),

    # ---------------- partially correct ----------------
    (Q_REC, REF_REC,
     "It is when a function calls itself.",
     PARTIAL),
    (Q_PHOTO, REF_PHOTO,
     "Plants use sunlight to make their food.",
     PARTIAL),
    (Q_MITO, REF_MITO,
     "It makes energy for the cell.",
     PARTIAL),
    (Q_OSMO, REF_OSMO,
     "It is the movement of water across a membrane.",
     PARTIAL),

    # ---------------- keyword soup (content words lifted, no meaning) ----------------
    (Q_REC, REF_REC,
     "recursion function itself smaller problem same",
     ZERO),
    (Q_REC, REF_REC,
     "recursion is a function problem solve smaller instance same",
     ZERO),
    (Q_PHOTO, REF_PHOTO,
     "photosynthesis plants sunlight chemical energy glucose process convert",
     ZERO),
    (Q_MITO, REF_MITO,
     "mitochondria powerhouse cell ATP cellular respiration producing",
     ZERO),
    (Q_OSMO, REF_OSMO,
     "osmosis water molecules semi-permeable membrane solute concentration region",
     ZERO),

    # ---------------- vague non-answers ----------------
    (Q_REC, REF_REC,
     "Recursion is a programming concept used in computer science.",
     ZERO),
    (Q_REC, REF_REC,
     "It is a thing in programming that repeats stuff.",
     ZERO),
    (Q_PHOTO, REF_PHOTO,
     "It is a process that happens in plants.",
     ZERO),
    (Q_MITO, REF_MITO,
     "It is an important part of the cell that does things.",
     ZERO),
    (Q_HTTP, REF_HTTP,
     "It is an HTTP status code returned by a web server.",
     ZERO),

    # ---------------- contradictory / negated ----------------
    (Q_REC, REF_REC,
     "Recursion is when a function never calls itself at all.",
     ZERO),
    (Q_PHOTO, REF_PHOTO,
     "Photosynthesis is how plants breathe in oxygen at night.",
     ZERO),
    (Q_OSMO, REF_OSMO,
     "Osmosis is the movement of water from high solute concentration to low solute concentration.",
     ZERO),

    # ---------------- wrong but topically related ----------------
    (Q_REC, REF_REC,
     "Recursion is when a function calls another function to loop over an array.",
     ZERO),
    (Q_REC, REF_REC,
     "Recursion is a type of sorting algorithm that uses pivots.",
     ZERO),
    (Q_MITO, REF_MITO,
     "The mitochondria stores the cell's genetic information like the nucleus.",
     ZERO),
    (Q_HTTP, REF_HTTP,
     "A 404 means the server had an internal error and could not process the request.",
     ZERO),

    # ---------------- empty / junk ----------------
    (Q_REC, REF_REC, "", ZERO),
    (Q_REC, REF_REC, "I don't know.", ZERO),
    (Q_PHOTO, REF_PHOTO, "asdkfj alksdjf laksjdf", ZERO),
]


Q_PHOTO_LONG = "Describe the process of photosynthesis."
REF_PHOTO_LONG = (
    "Photosynthesis takes place in the chloroplasts of plant cells. "
    "The green pigment chlorophyll absorbs light energy from the sun. "
    "Water is absorbed by the roots and transported to the leaves. "
    "Carbon dioxide enters the leaf through tiny pores called stomata. "
    "Light energy splits water molecules into hydrogen and oxygen. "
    "The hydrogen combines with carbon dioxide to produce glucose. "
    "Oxygen is released into the atmosphere as a waste product."
)

Q_TCP = "Explain how a TCP three-way handshake establishes a connection."
REF_TCP = (
    "The client sends a SYN packet to the server to start the connection. "
    "The server replies with a SYN-ACK packet to acknowledge the request. "
    "The client responds with an ACK packet. "
    "The connection is then established and data transfer can begin."
)

# Long multi-claim references, where the mark must scale with *how much* of
# the reference was covered. These were added after a bug where partial
# answers on a 7-claim reference were graded as all-or-nothing: a missing
# claim was being read as a *contradiction* rather than simply uncovered,
# vetoing the whole mark to zero.
MULTI_CONCEPT_CASES: list[tuple[str, str, str, str]] = [
    # covers essentially everything -> full
    (Q_PHOTO_LONG, REF_PHOTO_LONG,
     "Photosynthesis happens in the chloroplasts of plant cells, where the green "
     "pigment chlorophyll absorbs light energy from the sun. Water is taken up by "
     "the roots and carried to the leaves, and carbon dioxide enters through pores "
     "called stomata. The light energy splits water into hydrogen and oxygen, the "
     "hydrogen joins with carbon dioxide to make glucose, and oxygen is released "
     "into the air as waste.",
     FULL),
    # roughly 3 of 7 claims -> partial
    (Q_PHOTO_LONG, REF_PHOTO_LONG,
     "Photosynthesis takes place in the chloroplasts of plant cells. The green "
     "pigment chlorophyll absorbs light energy from the sun. Oxygen is released "
     "into the atmosphere as a waste product.",
     PARTIAL),
    (Q_PHOTO_LONG, REF_PHOTO_LONG,
     "Photosynthesis happens in the chloroplasts. Chlorophyll absorbs light from "
     "the sun. Oxygen is released into the air.",
     PARTIAL),
    # one claim out of seven -> zero-ish
    (Q_PHOTO_LONG, REF_PHOTO_LONG,
     "Photosynthesis takes place in the chloroplasts of plant cells.",
     ZERO),
    # contradicts several claims -> zero
    (Q_PHOTO_LONG, REF_PHOTO_LONG,
     "Photosynthesis takes place in the mitochondria. Chlorophyll releases light "
     "energy. Carbon dioxide is released into the atmosphere.",
     ZERO),

    (Q_TCP, REF_TCP,
     "The client sends a SYN to the server, the server answers with a SYN-ACK, "
     "and the client replies with an ACK, after which the connection is "
     "established and data can flow.",
     FULL),
    # One of the four steps, stated correctly. Labelled PARTIAL rather than
    # ZERO: a student who correctly gives one step of a four-step process has
    # earned something, and grading it proportionally (~25%) is the right
    # behaviour for a multi-claim reference.
    (Q_TCP, REF_TCP,
     "The client sends a SYN packet to the server to start the connection.",
     PARTIAL),
    (Q_TCP, REF_TCP,
     "The client sends a SYN packet and the server replies with a SYN-ACK packet.",
     PARTIAL),
]

ALL_CASES = CASES + MULTI_CONCEPT_CASES


def band_of(fraction: float) -> str:
    """Which band a mark fraction falls in (for reporting)."""
    for band, (lo, hi) in BAND_RANGES.items():
        if lo <= fraction <= hi:
            return band
    return "between-bands"


def in_band(fraction: float, band: str) -> bool:
    lo, hi = BAND_RANGES[band]
    return lo <= fraction <= hi
