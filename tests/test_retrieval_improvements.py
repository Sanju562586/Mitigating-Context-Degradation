"""Regression tests for retrieval, reranking, indexing, filter, and BM25 improvements."""

from __future__ import annotations

import pickle
from pathlib import Path

import faiss
import numpy as np
import pytest

from src.api.context_routes import FullContextPipelineRequest
from src.api.generation_routes import FullQAPipelineRequest
from src.api.rerank_routes import HybridAndRerankRequest
from src.indexing.bm25_index import BM25Index, bm25_tokenize, porter_stem
from src.indexing.manager import IndexManager
from src.indexing.vector_index import (
    AUTO_HNSW_THRESHOLD,
    DEFAULT_HNSW_EF_SEARCH,
    FaissVectorIndex,
)
from src.ingestion.models import Document, DocumentChunk, DocumentElement, DocumentType
from src.query_processing.filter_extractor import FilterExtractor
from src.reranking.models import RerankingRequest
from src.reranking.reranker import CrossEncoderReranker
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.models import RetrievedCandidate
from src.retrieval.rrf import RRFEngine


class _FixedCrossEncoder:
    model_name = "fixed-ce"

    def __init__(self, logits: list[float]) -> None:
        self._logits = np.array(logits, dtype=np.float32)

    def predict(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        return self._logits[: len(pairs)]


class TestRerankerDefaultsAndBlending:
    def test_defaults_decoupled_from_generation_pruning(self):
        reranker = CrossEncoderReranker(engine=_FixedCrossEncoder([]))
        assert reranker.default_threshold == 0.0
        assert reranker.max_cross_encoder_candidates == 40
        assert reranker.default_blend_with_initial is True
        assert reranker.default_blend_alpha == 0.65

        # Retrieval API defaults to no hard cutoff; generation/context packing keeps 0.15
        assert RerankingRequest(query="q", candidates=[]).threshold == 0.0
        assert HybridAndRerankRequest(query="q").threshold == 0.0
        assert FullContextPipelineRequest(query="q").rerank_threshold == 0.15
        assert FullQAPipelineRequest(query="q").rerank_threshold == 0.15

    def test_default_threshold_retains_low_logit_candidates(self):
        candidates = [
            RetrievedCandidate(
                chunk_id=f"c{i}",
                content=f"Passage {i}",
                document_id="d1",
                chunk_index=i,
                rrf_score=0.03 - i * 0.002,
            )
            for i in range(12)
        ]
        reranker = CrossEncoderReranker(engine=_FixedCrossEncoder([-6.0] * 12))
        ranked = reranker.rerank(query="scientific claim", candidates=candidates, top_n=10)
        assert len(ranked.chunks) == 10
        assert ranked.threshold_applied == 0.0

    def test_blending_enabled_by_default_and_overridable(self):
        c_top_rrf = RetrievedCandidate(
            chunk_id="c_rrf",
            content="Strong consensus",
            document_id="d1",
            chunk_index=0,
            rrf_score=1.0,
        )
        c_low_rrf = RetrievedCandidate(
            chunk_id="c_ce",
            content="Slightly higher CE",
            document_id="d1",
            chunk_index=1,
            rrf_score=0.1,
        )
        # sigmoid(0.0) = 0.50, sigmoid(0.4) = 0.5987
        # Blended: c_rrf = 0.65*0.50 + 0.35*1.0 = 0.675 > c_ce = 0.65*0.5987 + 0.35*0.1 = 0.424
        reranker = CrossEncoderReranker(engine=_FixedCrossEncoder([0.0, 0.4]))

        blended = reranker.rerank(query="q", candidates=[c_top_rrf, c_low_rrf])
        assert blended.chunks[0].chunk_id == "c_rrf"

        unblended = reranker.rerank(
            query="q",
            candidates=[c_top_rrf, c_low_rrf],
            blend_with_initial=False,
        )
        assert unblended.chunks[0].chunk_id == "c_ce"


class TestBalancedRRFDefaults:
    def test_informational_queries_use_balanced_rrf(self, tmp_path: Path):
        captured: dict[str, object] = {}

        class _SpyRRF(RRFEngine):
            def fuse(self, *args, **kwargs):
                captured.update(kwargs)
                return super().fuse(*args, **kwargs)

        manager = IndexManager(storage_dir=tmp_path)
        doc = Document.create(
            source_name="science.txt",
            file_type=DocumentType.TXT,
            elements=[
                DocumentElement(
                    id="e1",
                    element_type="paragraph",
                    content="Vitamin D deficiency is associated with impaired immune response.",
                )
            ],
        )
        manager.index_document(doc)
        retriever = HybridRetriever(index_manager=manager, rrf_engine=_SpyRRF())

        retriever.retrieve(
            query="Does vitamin D deficiency impair immune response?",
            use_cache=False,
        )
        assert captured["dense_weight"] == 1.0
        assert captured["sparse_weight"] == 1.0
        assert captured["rrf_k"] == 60

        captured.clear()
        retriever.retrieve(
            query="What happened with CVE-2024-1234?",
            use_cache=False,
        )
        assert captured["sparse_weight"] == pytest.approx(1.35)
        assert captured["dense_weight"] == pytest.approx(0.85)
        assert captured["rrf_k"] == 60


class TestVectorIndexDefaults:
    def test_auto_uses_flat_ip_and_upgrades_to_hnsw(self, tmp_path: Path):
        assert DEFAULT_HNSW_EF_SEARCH == 128
        assert AUTO_HNSW_THRESHOLD == 50_000

        index = FaissVectorIndex(
            dimension=4,
            storage_dir=tmp_path,
            hnsw_switch_threshold=5,
        )
        assert index.index_type == "auto"
        assert isinstance(index._index, faiss.IndexFlatIP)

        rng = np.random.default_rng(0)
        batch1 = [DocumentChunk(id=f"c{i}", document_id="d1", content=f"t{i}") for i in range(3)]
        vecs1 = rng.standard_normal((3, 4)).astype(np.float32)
        vecs1 /= np.linalg.norm(vecs1, axis=1, keepdims=True)
        index.add_chunks(batch1, vecs1)
        assert isinstance(index._index, faiss.IndexFlatIP)

        batch2 = [DocumentChunk(id=f"c{i}", document_id="d1", content=f"t{i}") for i in range(3, 6)]
        vecs2 = rng.standard_normal((3, 4)).astype(np.float32)
        vecs2 /= np.linalg.norm(vecs2, axis=1, keepdims=True)
        index.add_chunks(batch2, vecs2)
        assert isinstance(index._index, faiss.IndexHNSWFlat)
        assert index._index.hnsw.efSearch == DEFAULT_HNSW_EF_SEARCH
        assert index.total_vectors == 6


class TestFilterExtractorYearGuards:
    @pytest.fixture
    def extractor(self) -> FilterExtractor:
        return FilterExtractor()

    @pytest.mark.parametrize(
        "query",
        [
            "1/2000 in UK have abnormal PrP positivity.",
            "Take 2000 mg of vitamin C daily.",
            "Refer to CVE-2024-1234 for details.",
            "Error code 2048 occurred during startup.",
        ],
    )
    def test_rejects_non_temporal_numbers(self, extractor: FilterExtractor, query: str):
        _, filters = extractor.extract(query)
        assert "year" not in filters

    @pytest.mark.parametrize(
        ("query", "expected_year"),
        [
            ("Incidence of heart failure decreased by 10% in women since 1979.", 1979),
            ("Revenue grew sharply in 2023.", 2023),
            ("What was the 2025 leave policy?", 2025),
            ("What did the 2024 engineering policy say about remote work?", 2024),
            ("Show me the FY2024 budget summary.", 2024),
        ],
    )
    def test_extracts_temporal_years(
        self, extractor: FilterExtractor, query: str, expected_year: int
    ):
        _, filters = extractor.extract(query)
        assert filters["year"] == expected_year


class TestBM25StemmingAndTitleWeighting:
    def test_tokenizer_backwards_compatible_and_stemming(self):
        raw = bm25_tokenize("Context-Degradation in LLMs (Module 1)")
        assert "degradation" in raw
        assert "llms" in raw

        stemmed = bm25_tokenize("inhibiting policies degradation", stem=True)
        assert porter_stem("inhibits") == porter_stem("inhibiting")
        assert porter_stem("policies") == porter_stem("policy")
        assert stemmed == [porter_stem("inhibiting"), porter_stem("policies"), porter_stem("degradation")]

    def test_stemming_matches_inflected_terms(self, tmp_path: Path):
        idx = BM25Index(storage_dir=tmp_path)
        idx.add_chunks(
            [
                DocumentChunk(
                    id="c1",
                    document_id="d1",
                    content="Metformin inhibits hepatic gluconeogenesis during fasting.",
                ),
                DocumentChunk(
                    id="c2",
                    document_id="d2",
                    content="Solar panels convert photons into electricity.",
                ),
            ]
        )
        results = idx.search("inhibition of gluconeogenesis", top_k=2)
        assert results
        assert results[0][0] == "c1"

    def test_title_weighting_boosts_heading_match(self, tmp_path: Path):
        idx = BM25Index(storage_dir=tmp_path)
        idx.add_chunks(
            [
                DocumentChunk(
                    id="c_body",
                    document_id="d1",
                    content="General notes mentioning apoptosis once near the end of a long paragraph about cells.",
                    section_titles=["Overview"],
                ),
                DocumentChunk(
                    id="c_title",
                    document_id="d2",
                    content="General notes mentioning apoptosis once near the end of a long paragraph about cells.",
                    section_titles=["Apoptosis Pathway"],
                ),
            ]
        )
        results = idx.search("apoptosis", top_k=2)
        assert results[0][0] == "c_title"

    def test_legacy_unstemmed_index_upgrades_on_load(self, tmp_path: Path):
        legacy_path = tmp_path / "bm25_index.pkl"
        with open(legacy_path, "wb") as f:
            pickle.dump(
                {
                    "chunk_ids": ["legacy_1"],
                    "doc_to_chunks": {"d1": ["legacy_1"]},
                    "tokenized_corpus": [["inhibiting", "tumor", "cells"]],
                },
                f,
            )

        idx = BM25Index(storage_dir=tmp_path)
        results = idx.search("inhibits tumors", top_k=1)
        assert results
        assert results[0][0] == "legacy_1"
