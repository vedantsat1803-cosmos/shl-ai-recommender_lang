"""
catalog.py
----------
Loads the scraped SHL catalog (data/catalog.json) and exposes a grounded
retrieval function. Retrieval is TF-IDF + cosine similarity over a text
blob built from each item's name, description, test-type labels and job
levels. This is deliberately NOT an LLM-based re-ranker: TF-IDF is
deterministic, has zero hallucination risk, needs no API key/embedding
budget, and is easy to unit test - all of which matter more here than a
few points of ranking quality, since every recommendation must be
traceable to a real catalog row.
"""
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

TEST_TYPE_MAP = {
    "A": "Ability & Aptitude",
    "B": "Biodata & Situational Judgement",
    "C": "Competencies",
    "D": "Development & 360",
    "E": "Assessment Exercises",
    "K": "Knowledge & Skills",
    "P": "Personality & Behavior",
    "S": "Simulations",
}


@dataclass
class CatalogItem:
    id: str
    name: str
    url: str
    description: str = ""
    test_type: List[str] = field(default_factory=list)
    job_levels: List[str] = field(default_factory=list)
    languages: List[str] = field(default_factory=list)
    remote_testing: bool = False
    adaptive_irt: bool = False
    duration_minutes: Optional[int] = None

    def text_blob(self) -> str:
        type_words = " ".join(TEST_TYPE_MAP.get(t, t) for t in self.test_type)
        return " ".join([
            self.name, self.name,  # weight the name a bit higher
            self.description,
            type_words,
            " ".join(self.job_levels),
        ])

    def primary_type(self) -> str:
        return self.test_type[0] if self.test_type else "K"


class Catalog:
    def __init__(self, items: List[CatalogItem]):
        self.items = items
        self._by_name_lower = {it.name.lower(): it for it in items}
        corpus = [it.text_blob() for it in items]
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
        self.matrix = self.vectorizer.fit_transform(corpus) if corpus else None

    @classmethod
    def load(cls, path: str) -> "Catalog":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        items = [CatalogItem(**row) for row in data]
        return cls(items)

    def search(self, query: str, top_k: int = 10, type_filter: Optional[List[str]] = None) -> List[CatalogItem]:
        if not query.strip() or self.matrix is None:
            return []
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.matrix)[0]
        ranked_idx = sims.argsort()[::-1]

        results = []
        for idx in ranked_idx:
            if sims[idx] <= 0:
                break
            item = self.items[idx]
            if type_filter and not (set(item.test_type) & set(type_filter)):
                continue
            results.append(item)
            if len(results) >= top_k:
                break
        return results

    def find_by_name(self, name: str) -> Optional[CatalogItem]:
        """Fuzzy lookup used for the /compare flow, e.g. 'OPQ' -> 'OPQ32r'."""
        name_l = name.lower().strip()
        if name_l in self._by_name_lower:
            return self._by_name_lower[name_l]
        # substring / token match fallback
        best, best_score = None, 0
        tokens = set(re.findall(r"[a-z0-9]+", name_l))
        for it in self.items:
            it_l = it.name.lower()
            if name_l in it_l or it_l in name_l:
                return it
            it_tokens = set(re.findall(r"[a-z0-9]+", it_l))
            overlap = len(tokens & it_tokens)
            if overlap > best_score:
                best, best_score = it, overlap
        return best if best_score > 0 else None
