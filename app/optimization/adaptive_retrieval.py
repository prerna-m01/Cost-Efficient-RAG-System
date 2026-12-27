import re

SIMPLE_K = 2
MEDIUM_K = 4
COMPLEX_K = 6

# Words that usually mean the answer is spread over several passages.
COMPLEX_CUES = re.compile(
    r"\b(compare|comparison|contrast|differ|difference|differences|versus|vs"
    r"|pros|cons|trade-?offs?|relationship|steps|summari[sz]e|overview)\b",
    re.IGNORECASE,
)

EXPLAIN_CUES = re.compile(
    r"\b(how does|how do|how is|how are|why|explain|describe|list|which)\b",
    re.IGNORECASE,
)


def choose_k(question: str) -> int:
    """
    Picks how many chunks to retrieve from the wording of the question.
    A rule, not a model call: choosing k must not cost tokens.
    """

    words = len(question.split())

    if COMPLEX_CUES.search(question) or words > 20:
        return COMPLEX_K

    if EXPLAIN_CUES.search(question) or words > 10:
        return MEDIUM_K

    return SIMPLE_K
