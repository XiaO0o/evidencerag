"""BM25 keyword scoring, written out so that every term of the formula is visible.

For a query term t and a document d:

    idf(t)      = ln(1 + (N - n_t + 0.5) / (n_t + 0.5))
    score(t, d) = idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avg_len))

    N        number of documents          n_t      documents containing t
    tf       occurrences of t in d        avg_len  mean document length in tokens

A document's score is the sum over the distinct terms of the query.

- tf / (tf + ...) grows with tf but levels off: repeats count, with a ceiling set by k1.
- idf is large for terms found in few documents and close to zero for terms found in
  almost all. This form is never negative, so a term cannot lower a score.
- len(d) / avg_len penalises long documents; b sets how strongly.
"""

import math
import re
from collections import Counter

TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lower-case the text and keep runs of ASCII letters and digits."""
    return TOKEN.findall(text.lower())


class BM25:
    def __init__(self, documents: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.term_counts = [Counter(doc) for doc in documents]
        self.lengths = [len(doc) for doc in documents]
        n_docs = len(documents)
        self.average_length = sum(self.lengths) / n_docs if n_docs else 0.0

        containing = Counter(term for counts in self.term_counts for term in counts)
        self.idf = {
            term: math.log(1 + (n_docs - n + 0.5) / (n + 0.5))
            for term, n in containing.items()
        }

    def scores(self, query: list[str]) -> list[float]:
        """One score per document, in the order the documents were given."""
        terms = [t for t in dict.fromkeys(query) if t in self.idf]
        result = []
        for counts, length in zip(self.term_counts, self.lengths, strict=True):
            relative_length = (
                length / self.average_length if self.average_length else 0.0
            )
            norm = self.k1 * (1 - self.b + self.b * relative_length)
            score = 0.0
            for term in terms:
                tf = counts.get(term, 0)
                if tf:
                    score += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
            result.append(score)
        return result
