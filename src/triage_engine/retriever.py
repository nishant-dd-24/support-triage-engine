"""Deterministic TF-IDF retrieval over the SOP knowledge base."""

import json
import math
import re
from collections import Counter
from pathlib import Path

from pydantic import TypeAdapter

from triage_engine.schemas import SopDocument, SopMatch

MIN_RELEVANCE = 0.15
TOP_K = 2
MIN_PASSAGE_TERMS = 2

# Titles and curated keywords say more about a policy's topic than its body text does.
KEYWORD_WEIGHT = 3

STOPWORDS = frozenset(
    """a about after all also am an and any are as at back be been before but by can could did do
    does don for from get give go good got had has have hello help here hey hi how i if in into is
    it its just know let like ll m may me more my need no not now of on once one or our out please
    question re regards s say should so some t tell than thank thanks that the their them then
    there these they this to today up us ve want was we were what when where which who why will
    with would yes you your""".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase, drop stopwords and strip common English suffixes."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [stem(word) for word in words if word not in STOPWORDS]


def stem(word: str) -> str:
    if word.isdigit() or len(word) <= 4:
        return word.removesuffix("s") if len(word) == 4 and not word.endswith("ss") else word
    for suffix in ("ations", "ation", "ments", "ment", "ings", "ing", "ies", "ied", "es", "ed"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            word = word.removesuffix(suffix)
            break
    else:
        if word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
    if len(word) > 4 and word[-1] == word[-2] and word[-1] not in "aeious":
        word = word[:-1]
    return word.rstrip("ey") if len(word) > 4 else word


def load_sops(path: Path) -> list[SopDocument]:
    return TypeAdapter(list[SopDocument]).validate_python(
        json.loads(path.read_text(encoding="utf-8"))
    )


class SopRetriever:
    def __init__(self, documents: list[SopDocument]) -> None:
        self._documents = documents
        term_counts = [self._count_terms(document) for document in documents]
        document_frequency = Counter(term for counts in term_counts for term in counts)
        self._idf = {
            term: self._smoothed_idf(frequency) for term, frequency in document_frequency.items()
        }
        self._unknown_idf = self._smoothed_idf(0)
        self._vectors = [self._weigh(counts) for counts in term_counts]

    def retrieve(self, query: str) -> list[SopMatch]:
        """Return the best two SOPs, or nothing when even the best one is a weak match.

        Each sentence is scored as well as the whole text, so a question buried in a long
        email is not drowned out by the small talk around it.
        """
        passages = [query, *_sentences(query)]
        vectors = [self._weigh(Counter(tokenize(passage))) for passage in passages]
        matches = [
            SopMatch(
                document=document,
                score=round(max(_cosine(vector, sop_vector) for vector in vectors), 4),
            )
            for document, sop_vector in zip(self._documents, self._vectors, strict=True)
        ]
        matches.sort(key=lambda match: (-match.score, match.document.doc_id))
        if not matches or matches[0].score < MIN_RELEVANCE:
            return []
        return [match for match in matches[:TOP_K] if match.score > 0]

    def everything(self) -> list[SopMatch]:
        """Every SOP, unscored, for a reader that can judge relevance itself."""
        return [SopMatch(document=document, score=0.0) for document in self._documents]

    @staticmethod
    def _count_terms(document: SopDocument) -> Counter[str]:
        counts = Counter(tokenize(document.text))
        for term in tokenize(f"{document.title} {' '.join(document.keywords)}"):
            counts[term] += KEYWORD_WEIGHT
        return counts

    def _smoothed_idf(self, frequency: int) -> float:
        return math.log((1 + len(self._documents)) / (1 + frequency)) + 1

    def _weigh(self, counts: Counter[str]) -> dict[str, float]:
        """Unknown terms keep their weight, so off-topic text lowers the score."""
        weights = {
            term: (1 + math.log(count)) * self._idf.get(term, self._unknown_idf)
            for term, count in counts.items()
        }
        norm = math.sqrt(sum(weight**2 for weight in weights.values()))
        return {term: weight / norm for term, weight in weights.items()} if norm else {}


def _sentences(text: str) -> list[str]:
    """Split on punctuation and blank lines, skipping fragments with a single content word."""
    parts = re.split(r"[.!?]+\s+|\n\s*\n", text)
    return [part for part in parts if len(set(tokenize(part))) >= MIN_PASSAGE_TERMS]


def _cosine(left: dict[str, float], right: dict[str, float]) -> float:
    return min(1.0, sum(weight * right.get(term, 0.0) for term, weight in left.items()))
