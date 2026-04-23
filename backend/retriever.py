"""
retriever.py - Loads the saved FAISS index and performs similarity search.

If OpenAI embeddings are temporarily unavailable, we fall back to a simple
local keyword search over scraped_content.json so the app still works.
"""

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

FAISS_PATH = ROOT / "data" / "faiss_index"
DATA_PATH = ROOT / "data" / "scraped_content.json"

_vectorstore: FAISS | None = None
_fallback_documents: list[dict] | None = None

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "what",
    "when",
    "where",
    "which",
    "with",
}

TOPIC_ALIASES = [
    ("acoustic emission", "ae"),
    ("ground penetrating radar", "gpr"),
    ("infrared thermography", "irt", "thermography"),
    ("half-cell potential", "hcp"),
    ("dye penetrant", "dpt"),
    ("electrical conductivity array", "eca"),
]
QUERY_FIXES = (
    (r"\bemmition\b", "emission"),
    (r"\bacoustic emmition\b", "acoustic emission"),
    (r"\bphisics\b", "physics"),
)
PRINCIPLE_TRIGGERS = (
    "physics",
    "physical principle",
    "working principle",
    "operating principle",
    "how it works",
)


def _load_vectorstore() -> FAISS:
    global _vectorstore
    if _vectorstore is None:
        if not FAISS_PATH.exists():
            raise RuntimeError(
                "FAISS index not found. Run this first:\n"
                "    python backend/ingest.py"
            )
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        _vectorstore = FAISS.load_local(
            str(FAISS_PATH),
            embeddings,
            allow_dangerous_deserialization=True,
        )
    return _vectorstore


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _normalize_query(query: str) -> str:
    normalized = query.lower()
    for pattern, replacement in QUERY_FIXES:
        normalized = re.sub(pattern, replacement, normalized)

    additions: list[str] = []
    asks_principle = any(trigger in normalized for trigger in PRINCIPLE_TRIGGERS)
    if asks_principle:
        additions.extend(["physical principle", "how it works"])

    if "acoustic emission" in normalized or re.search(r"\bae\b", normalized):
        additions.append("acoustic emission")
        if asks_principle:
            additions.extend(["stress waves", "crack growth", "sensor"])
    if "ground penetrating radar" in normalized or "gpr" in normalized:
        additions.append("ground penetrating radar")
        if asks_principle:
            additions.extend(["electromagnetic waves", "dielectric contrast"])
    if "infrared thermography" in normalized or "thermography" in normalized or "irt" in normalized:
        additions.append("infrared thermography")
        if asks_principle:
            additions.extend(["thermal contrast", "heating", "surface temperature"])
    if "half-cell potential" in normalized or "hcp" in normalized:
        additions.append("half-cell potential")
        if asks_principle:
            additions.extend(["electrical potential", "corrosion"])
    if "dye penetrant" in normalized or "dpt" in normalized:
        additions.append("dye penetrant")
        if asks_principle:
            additions.extend(["capillary action", "surface-breaking cracks"])
    if "electrical conductivity array" in normalized or "eca" in normalized:
        additions.append("electrical conductivity array")
        if asks_principle:
            additions.extend(["electromagnetic induction", "conductivity"])

    if additions:
        seen: list[str] = []
        for token in f"{normalized} {' '.join(additions)}".split():
            if token not in seen:
                seen.append(token)
        return " ".join(seen)
    return normalized


def _load_fallback_documents() -> list[dict]:
    global _fallback_documents
    if _fallback_documents is None:
        if not DATA_PATH.exists():
            raise RuntimeError(
                "Knowledge base not found. Expected data/scraped_content.json."
            )

        with open(DATA_PATH, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        docs: list[dict] = []
        for source, entries in raw_data.items():
            for idx, entry in enumerate(entries):
                if isinstance(entry, str):
                    content = " ".join(
                        part.strip() for part in entry.splitlines() if part.strip()
                    )
                    if content:
                        docs.append(
                            {"content": content, "source": source, "image": None}
                        )
                        if (
                            content.lower() == "physical principle"
                            and idx + 1 < len(entries)
                            and isinstance(entries[idx + 1], str)
                        ):
                            next_content = " ".join(
                                part.strip()
                                for part in entries[idx + 1].splitlines()
                                if part.strip()
                            )
                            if next_content:
                                docs.append(
                                    {
                                        "content": f"Physical Principle. {next_content}",
                                        "source": source,
                                        "image": None,
                                    }
                                )
                elif isinstance(entry, dict):
                    caption = str(entry.get("caption", "")).strip()
                    if caption:
                        images = entry.get("images") or [None]
                        docs.append(
                            {
                                "content": caption,
                                "source": source,
                                "image": images[0],
                            }
                        )

        _fallback_documents = docs

    return _fallback_documents


def _score_document(
    query_terms: Counter,
    query_tokens: list[str],
    content: str,
    asks_principle: bool = False,
) -> float:
    lowered = content.lower()
    tokens = [token for token in _tokenize(content) if token not in STOPWORDS]
    if not tokens:
        tokens = _tokenize(content)
    if not tokens:
        return 0.0

    token_counts = Counter(tokens)
    overlap = sum(query_terms[token] * min(token_counts.get(token, 0), 3) for token in query_terms)
    if overlap == 0:
        return 0.0

    unique_overlap = sum(1 for token in query_terms if token in token_counts)
    phrase_bonus = 0.0
    for idx in range(len(query_tokens) - 1):
        phrase = f"{query_tokens[idx]} {query_tokens[idx + 1]}"
        if phrase in lowered:
            phrase_bonus += 3.0
    phrase_bonus += sum(
        1.0 for token in query_terms if len(token) > 4 and token in lowered
    )
    if asks_principle:
        if "physical principle" in lowered:
            phrase_bonus += 5.0
        if "works on" in lowered or "principle" in lowered:
            phrase_bonus += 2.0
    length_bonus = min(len(content), 500) / 500
    score = (overlap * 2.0) + (unique_overlap * 1.5) + phrase_bonus + length_bonus

    if len(content) < 50:
        score *= 0.35
    if lowered.startswith("references for"):
        score *= 0.15
    if "available online" in lowered:
        score *= 0.35
    if lowered.startswith("source:"):
        score *= 0.5
    if re.search(r"\(\d{4}\)", content):
        score *= 0.3
    if content.count(",") >= 5 and sum(ch.isdigit() for ch in content) >= 4:
        score *= 0.4

    return score


def _fallback_search(query: str, k: int) -> list[dict]:
    normalized_query = _normalize_query(query)
    lowered_query = normalized_query.lower()
    asks_principle = any(trigger in lowered_query for trigger in PRINCIPLE_TRIGGERS)
    query_tokens = [token for token in _tokenize(normalized_query) if token not in STOPWORDS]
    if not query_tokens:
        query_tokens = _tokenize(normalized_query)

    query_terms = Counter(query_tokens)
    docs = _load_fallback_documents()
    matched_aliases = {
        alias
        for alias_group in TOPIC_ALIASES
        if any(alias in lowered_query for alias in alias_group)
        for alias in alias_group
    }
    if matched_aliases:
        topic_docs = [
            doc
            for doc in docs
            if any(alias in doc["content"].lower() for alias in matched_aliases)
        ]
        if topic_docs:
            docs = topic_docs

    scored: list[tuple[float, int, dict]] = []

    for idx, doc in enumerate(docs):
        score = _score_document(
            query_terms,
            query_tokens,
            doc["content"],
            asks_principle=asks_principle,
        )
        if score > 0:
            scored.append((score, idx, doc))

    if not scored:
        return docs[:k]

    scored.sort(key=lambda item: (-item[0], item[1]))
    return [doc for _, _, doc in scored[:k]]


def search(query: str, k: int = 5) -> list[dict]:
    """
    Search the knowledge base for the top-k most relevant chunks.

    Returns a list of dicts with keys:
        content  - the chunk text
        source   - which section it came from
        image    - image URL if available (else None)
    """
    normalized_query = _normalize_query(query)
    try:
        vs = _load_vectorstore()
        docs = vs.similarity_search(normalized_query, k=k)
        results = []
        for doc in docs:
            results.append(
                {
                    "content": doc.page_content,
                    "source": doc.metadata.get("source", ""),
                    "image": doc.metadata.get("image"),
                }
            )
        return results
    except Exception as exc:
        print(f"Retriever fallback in use: {exc}")
        return _fallback_search(normalized_query, k)


def search_text_only(query: str, k: int = 5) -> list[str]:
    """Convenience function - returns only the text content of top-k chunks."""
    return [r["content"] for r in search(query, k=k)]
