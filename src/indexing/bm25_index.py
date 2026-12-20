"""BM25 Lexical Index for sparse keyword search with SQLite FTS5 acceleration and BM25Plus fallback."""

from __future__ import annotations

import contextlib
import pickle
import re
import sqlite3
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Plus

# pyrefly: ignore [missing-import]
from src.ingestion.models import DocumentChunk

# Word extraction tokenizer for BM25 lexical analysis
_WORD_REGEX = re.compile(r"\w+")
_VOWELS = frozenset("aeiou")


def _porter_is_consonant(word: str, i: int) -> bool:
    ch = word[i]
    if ch in _VOWELS:
        return False
    if ch == "y":
        return i == 0 or not _porter_is_consonant(word, i - 1)
    return True


def _porter_measure(stem: str) -> int:
    """Count VC sequences (m) in a stem per the Porter stemming algorithm."""
    m = 0
    in_vowel = False
    for i in range(len(stem)):
        if _porter_is_consonant(stem, i):
            if in_vowel:
                m += 1
                in_vowel = False
        else:
            in_vowel = True
    return m


def _porter_has_vowel(stem: str) -> bool:
    return any(not _porter_is_consonant(stem, i) for i in range(len(stem)))


def _porter_ends_double_consonant(word: str) -> bool:
    return len(word) >= 2 and word[-1] == word[-2] and _porter_is_consonant(word, len(word) - 1)


def _porter_cvc(word: str) -> bool:
    if len(word) < 3:
        return False
    return (
        _porter_is_consonant(word, -3 % len(word))
        and not _porter_is_consonant(word, -2 % len(word))
        and _porter_is_consonant(word, -1 % len(word))
        and word[-1] not in ("w", "x", "y")
    )


_STEP2_SUFFIXES = (
    ("ational", "ate"), ("tional", "tion"), ("enci", "ence"), ("anci", "ance"),
    ("izer", "ize"), ("bli", "ble"), ("alli", "al"), ("entli", "ent"),
    ("eli", "e"), ("ousli", "ous"), ("ization", "ize"), ("ation", "ate"),
    ("ator", "ate"), ("alism", "al"), ("iveness", "ive"), ("fulness", "ful"),
    ("ousness", "ous"), ("aliti", "al"), ("iviti", "ive"), ("biliti", "ble"),
    ("logi", "log"),
)

_STEP3_SUFFIXES = (
    ("icate", "ic"), ("ative", ""), ("alize", "al"), ("iciti", "ic"),
    ("ical", "ic"), ("ful", ""), ("ness", ""),
)

_STEP4_SUFFIXES = (
    "al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement",
    "ment", "ent", "ion", "ou", "ism", "ate", "iti", "ous", "ive", "ize",
)


def porter_stem(word: str) -> str:
    """Lightweight dependency-free Porter stemmer aligned with SQLite FTS5 porter tokenizer."""
    if len(word) <= 2 or not word.isalpha():
        return word

    w = word.lower()

    # Step 1a
    if w.endswith("sses"):
        w = w[:-2]
    elif w.endswith("ies"):
        w = w[:-2]
    elif not w.endswith("ss") and w.endswith("s"):
        w = w[:-1]

    # Step 1b
    step1b_extra = False
    if w.endswith("eed"):
        stem = w[:-3]
        if _porter_measure(stem) > 0:
            w = stem + "ee"
    elif w.endswith("ed"):
        stem = w[:-2]
        if _porter_has_vowel(stem):
            w = stem
            step1b_extra = True
    elif w.endswith("ing"):
        stem = w[:-3]
        if _porter_has_vowel(stem):
            w = stem
            step1b_extra = True

    if step1b_extra:
        if w.endswith(("at", "bl", "iz")):
            w += "e"
        elif _porter_ends_double_consonant(w) and w[-1] not in ("l", "s", "z"):
            w = w[:-1]
        elif _porter_measure(w) == 1 and _porter_cvc(w):
            w += "e"

    # Step 1c
    if w.endswith("y") and _porter_has_vowel(w[:-1]):
        w = w[:-1] + "i"

    # Step 2
    for suf, rep in _STEP2_SUFFIXES:
        if w.endswith(suf):
            stem = w[: -len(suf)]
            if _porter_measure(stem) > 0:
                w = stem + rep
            break

    # Step 3
    for suf, rep in _STEP3_SUFFIXES:
        if w.endswith(suf):
            stem = w[: -len(suf)]
            if _porter_measure(stem) > 0:
                w = stem + rep
            break

    # Step 4
    for suf in _STEP4_SUFFIXES:
        if w.endswith(suf):
            stem = w[: -len(suf)]
            if _porter_measure(stem) > 1:
                if suf != "ion" or (stem and stem[-1] in ("s", "t")):
                    w = stem
            break

    # Step 5a
    if w.endswith("e"):
        stem = w[:-1]
        m = _porter_measure(stem)
        if m > 1 or (m == 1 and not _porter_cvc(stem)):
            w = stem

    # Step 5b
    if _porter_measure(w) > 1 and _porter_ends_double_consonant(w) and w[-1] == "l":
        w = w[:-1]

    return w


def bm25_tokenize(text: str, stem: bool = False) -> list[str]:
    """Tokenize text into lowercase lexical terms for BM25 indexing.

    Args:
        text: Input string.
        stem: When True, apply Porter stemming to align with SQLite FTS5.
    """
    if not text:
        return []
    tokens = [w.lower() for w in _WORD_REGEX.findall(text)]
    if stem:
        return [porter_stem(t) for t in tokens]
    return tokens


def _extract_chunk_title_text(chunk: DocumentChunk) -> str:
    """Collect document title, section headings, and section_titles metadata for BM25 boosting."""
    parts: list[str] = []
    if chunk.section_titles:
        parts.extend(str(t) for t in chunk.section_titles if t)
    meta = chunk.metadata or {}
    for key in ("title", "section", "heading", "section_title"):
        val = meta.get(key)
        if val and str(val) not in parts:
            parts.append(str(val))
    return " ".join(parts).strip()


class SQLiteFTS5Index:
    """C-native SQLite FTS5 full-text search index with built-in BM25 scoring and instant pre-filtering."""

    def __init__(self, storage_dir: Path | None = None) -> None:
        self.storage_dir = Path(storage_dir) if storage_dir else Path("data/indexes")
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.storage_dir / "fts5_bm25.db"
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_db(self) -> None:
        try:
            with contextlib.closing(self._get_connection()) as conn:
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                        chunk_id UNINDEXED,
                        doc_id UNINDEXED,
                        content,
                        tokenize='porter unicode61'
                    );
                    """
                )
                conn.commit()
        except Exception as exc:
            print(f"Warning: Failed to init SQLite FTS5 table: {exc}")

    def add_chunks(self, chunks: list[DocumentChunk]) -> None:
        if not chunks:
            return
        rows = []
        for chunk in chunks:
            chunk_id = (
                chunk.metadata.get("chunk_id", chunk.id) if chunk.metadata else chunk.id
            )
            title_text = _extract_chunk_title_text(chunk)
            indexed_content = (
                f"{title_text} {chunk.content}" if title_text and title_text not in chunk.content else chunk.content
            )
            rows.append((chunk_id, str(chunk.document_id), indexed_content))
        try:
            with contextlib.closing(self._get_connection()) as conn:
                conn.executemany(
                    "INSERT INTO chunks_fts(chunk_id, doc_id, content) VALUES (?, ?, ?);",
                    rows,
                )
                conn.commit()
        except Exception:
            pass

    def search(
        self, query: str, top_k: int = 5, doc_id: str | None = None
    ) -> list[tuple[str, float]]:
        cleaned_words = [re.sub(r"[^\w]", "", w) for w in query.split()]
        valid_words = [w for w in cleaned_words if len(w) >= 2]
        if not valid_words:
            return []
        fts_query = " OR ".join(f'"{w}"' for w in valid_words)
        try:
            with contextlib.closing(self._get_connection()) as conn:
                if doc_id:
                    cursor = conn.execute(
                        """
                        SELECT chunk_id, -bm25(chunks_fts) as score
                        FROM chunks_fts
                        WHERE chunks_fts MATCH ? AND doc_id = ?
                        ORDER BY score DESC LIMIT ?;
                        """,
                        (fts_query, str(doc_id), top_k),
                    )
                else:
                    cursor = conn.execute(
                        """
                        SELECT chunk_id, -bm25(chunks_fts) as score
                        FROM chunks_fts
                        WHERE chunks_fts MATCH ?
                        ORDER BY score DESC LIMIT ?;
                        """,
                        (fts_query, top_k),
                    )
                return [(row[0], float(max(0.001, row[1]))) for row in cursor.fetchall()]
        except Exception:
            return []

    def remove_document(self, doc_id: str) -> None:
        try:
            with contextlib.closing(self._get_connection()) as conn:
                conn.execute("DELETE FROM chunks_fts WHERE doc_id = ?;", (str(doc_id),))
                conn.commit()
        except Exception:
            pass

    def clear(self) -> None:
        try:
            with contextlib.closing(self._get_connection()) as conn:
                conn.execute("DELETE FROM chunks_fts;")
                conn.commit()
        except Exception:
            pass


class BM25Index:
    """BM25 sparse lexical retrieval index for keyword-based ranking.

    Combines Python BM25Plus for precise ranking with C-native SQLite FTS5
    for sub-millisecond keyword search and metadata pre-filtering.
    """

    def __init__(self, storage_dir: Path | None = None) -> None:
        self.storage_dir = Path(storage_dir) if storage_dir else Path("data/indexes")
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.storage_dir / "bm25_index.pkl"

        self._chunk_ids: list[str] = []
        self._doc_to_chunks: dict[str, list[str]] = {}
        self._tokenized_corpus: list[list[str]] = []
        self._bm25: BM25Plus | None = None
        self.fts5: SQLiteFTS5Index = SQLiteFTS5Index(storage_dir=self.storage_dir)

        self.load()

    @property
    def total_documents(self) -> int:
        """Return the number of documents/chunks in the BM25 index."""
        return len(self._chunk_ids)

    def add_chunks(self, chunks: list[DocumentChunk], title_weight: int = 2) -> None:
        """Add new chunks to the BM25 corpus (Porter-stemmed with optional title boost) and re-fit."""
        if not chunks:
            return

        for chunk in chunks:
            chunk_id = (
                chunk.metadata.get("chunk_id", chunk.id) if chunk.metadata else chunk.id
            )
            doc_id = chunk.document_id

            tokens = bm25_tokenize(chunk.content, stem=True)
            title_text = _extract_chunk_title_text(chunk)
            if title_text and title_weight > 0:
                title_tokens = bm25_tokenize(title_text, stem=True)
                tokens = title_tokens * title_weight + tokens

            self._chunk_ids.append(chunk_id)
            self._tokenized_corpus.append(tokens)
            doc_chunks = self._doc_to_chunks.setdefault(doc_id, [])
            if chunk_id not in doc_chunks:
                doc_chunks.append(chunk_id)

        # Re-fit BM25 on updated corpus
        if self._tokenized_corpus:
            self._bm25 = BM25Plus(self._tokenized_corpus)

        # Sync with C-native SQLite FTS5
        self.fts5.add_chunks(chunks)
        self.save()

    def search(
        self, query: str, top_k: int = 5, doc_id: str | None = None
    ) -> list[tuple[str, float]]:
        """Search the BM25 index for the most relevant chunks matching the query.

        Returns:
            List of (chunk_id, bm25_score) sorted descending by relevance.
        """
        allowed_chunks: set[str] | None = None
        if doc_id:
            fts_results = self.fts5.search(query, top_k=top_k, doc_id=doc_id)
            if fts_results:
                return fts_results
            allowed_chunks = set(self._doc_to_chunks.get(doc_id, []))
            if not allowed_chunks:
                return []

        if not self._bm25 or not self._chunk_ids or not query.strip():
            return []

        query_tokens = bm25_tokenize(query, stem=True)
        if not query_tokens:
            return []

        raw_scores = self._bm25.get_scores(query_tokens)
        scores = np.asarray(raw_scores, dtype=np.float32)
        if allowed_chunks is not None:
            nonzero_idx = np.array(
                [
                    i
                    for i, cid in enumerate(self._chunk_ids)
                    if cid in allowed_chunks and scores[i] > 0
                ],
                dtype=np.int64,
            )
        else:
            nonzero_idx = np.flatnonzero(scores > 0)
        if len(nonzero_idx) == 0:
            return []

        # Sort only nonzero scores descending using numpy partial sort for efficiency
        top_k_bound = min(top_k * 8, len(nonzero_idx))
        if len(nonzero_idx) > top_k_bound:
            partitioned = np.argpartition(scores[nonzero_idx], -top_k_bound)[-top_k_bound:]
            candidate_indices = nonzero_idx[partitioned]
            sorted_order = np.argsort(scores[candidate_indices])[::-1]
            top_indices = candidate_indices[sorted_order]
        else:
            sorted_order = np.argsort(scores[nonzero_idx])[::-1]
            top_indices = nonzero_idx[sorted_order]

        query_set = set(query_tokens)
        results: list[tuple[str, float]] = []
        for idx in top_indices:
            # Ensure the document actually contains matching terms
            doc_tokens = set(self._tokenized_corpus[idx])
            if query_set.intersection(doc_tokens):
                results.append((self._chunk_ids[idx], float(scores[idx])))
                if len(results) >= top_k:
                    break

        return results

    def remove_document(self, doc_id: str) -> None:
        """Remove all chunks associated with a document and re-fit the BM25 model."""
        if doc_id not in self._doc_to_chunks:
            return

        chunks_to_remove = set(self._doc_to_chunks.pop(doc_id, []))

        new_chunk_ids: list[str] = []
        new_tokenized_corpus: list[list[str]] = []

        for cid, tokens in zip(self._chunk_ids, self._tokenized_corpus, strict=True):
            if cid not in chunks_to_remove:
                new_chunk_ids.append(cid)
                new_tokenized_corpus.append(tokens)

        self._chunk_ids = new_chunk_ids
        self._tokenized_corpus = new_tokenized_corpus

        if self._tokenized_corpus:
            self._bm25 = BM25Plus(self._tokenized_corpus)
        else:
            self._bm25 = None

        self.fts5.remove_document(doc_id)
        self.save()

    def save(self) -> None:
        """Persist the BM25 state to disk."""
        try:
            state = {
                "chunk_ids": self._chunk_ids,
                "doc_to_chunks": self._doc_to_chunks,
                "tokenized_corpus": self._tokenized_corpus,
                "stemmed": True,
            }
            with open(self.index_path, "wb") as f:
                pickle.dump(state, f)
        except Exception as exc:
            print(f"Warning: Failed to persist BM25 index: {exc}")

    def load(self) -> None:
        """Load persisted BM25 state from disk, upgrading legacy unstemmed tokens if needed."""
        if self.index_path.is_file():
            try:
                with open(self.index_path, "rb") as f:
                    state = pickle.load(f)
                    self._chunk_ids = state.get("chunk_ids", [])
                    self._doc_to_chunks = state.get("doc_to_chunks", {})
                    raw_corpus = state.get("tokenized_corpus", [])
                    if not state.get("stemmed", False) and raw_corpus:
                        self._tokenized_corpus = [
                            [porter_stem(t) for t in doc_tokens]
                            for doc_tokens in raw_corpus
                        ]
                    else:
                        self._tokenized_corpus = raw_corpus
                    if self._tokenized_corpus:
                        self._bm25 = BM25Plus(self._tokenized_corpus)
            except Exception as exc:
                print(f"Warning: Failed to load BM25 index from disk: {exc}")
                self._chunk_ids = []
                self._doc_to_chunks = {}
                self._tokenized_corpus = []
                self._bm25 = None

    def clear(self) -> None:
        """Clear the in-memory BM25 index and remove persisted file."""
        self._chunk_ids = []
        self._doc_to_chunks = {}
        self._tokenized_corpus = []
        self._bm25 = None
        self.fts5.clear()
        if self.index_path.is_file():
            self.index_path.unlink()
