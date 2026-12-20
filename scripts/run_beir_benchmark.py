"""Reproducible BEIR retrieval benchmark runner for the repository pipeline (B1-B4).

Evaluates the actual repository classes:
  B1: Sparse BM25 (SparseRetriever / Porter-stemmed BM25Plus + title weighting)
  B2: Dense FAISS (DenseRetriever / repo default index_type='auto')
  B3: Hybrid BM25 + Dense RRF (HybridRetriever, repo default balanced RRF)
  B4: Hybrid + Cross-Encoder Reranking (CrossEncoderReranker, repo defaults)

Expected directory layout under ``--data-dir`` (e.g. ``data/beir``):
  <data-dir>/<dataset>/corpus.jsonl
  <data-dir>/<dataset>/queries.jsonl
  <data-dir>/<dataset>/qrels/test.tsv

Usage:
  python scripts/run_beir_benchmark.py --data-dir data/beir --datasets scifact nfcorpus
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.indexing.manager import IndexManager  # noqa: E402
from src.ingestion.models import DocumentChunk  # noqa: E402
from src.reranking.engine import CrossEncoderEngine  # noqa: E402
from src.reranking.reranker import (  # noqa: E402
    CrossEncoderReranker,
    clean_query_for_reranking,
)
from src.retrieval.dense import DenseRetriever  # noqa: E402
from src.retrieval.hybrid import HybridRetriever  # noqa: E402
from src.retrieval.sparse import SparseRetriever  # noqa: E402


class PrecomputedCrossEncoderEngine(CrossEncoderEngine):
    """Serves exact CrossEncoder logits from a precomputed batch-scored lookup table."""

    def __init__(self, logits_map: dict[tuple[str, str], float]) -> None:
        super().__init__()
        self._logits_map = logits_map

    def predict(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        return np.array([self._logits_map[p] for p in pairs], dtype=np.float32)


def load_beir_dataset(
    dataset_dir: Path,
) -> tuple[list[DocumentChunk], dict[str, str], dict[str, dict[str, int]]]:
    """Load a BEIR dataset split into DocumentChunk objects, queries, and positive qrels."""
    chunks: list[DocumentChunk] = []
    with (dataset_dir / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_id = str(row["_id"])
            title = (row.get("title") or "").strip()
            text = (row.get("text") or "").strip()
            content = f"{title}\n{text}".strip() if title else text
            meta: dict[str, Any] = {"chunk_id": doc_id}
            if title:
                meta["title"] = title
            chunks.append(
                DocumentChunk(
                    id=doc_id,
                    document_id=doc_id,
                    chunk_index=0,
                    content=content,
                    section_titles=[title] if title else [],
                    metadata=meta,
                )
            )

    queries: dict[str, str] = {}
    with (dataset_dir / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            queries[str(row["_id"])] = row["text"].strip()

    qrels: dict[str, dict[str, int]] = {}
    with (dataset_dir / "qrels" / "test.tsv").open("r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader, None)
        for row in reader:
            if len(row) < 3:
                continue
            qid, did, score = str(row[0]), str(row[1]), int(float(row[2]))
            if score > 0:
                qrels.setdefault(qid, {})[did] = score

    qids = [qid for qid in qrels if qid in queries]
    return chunks, {q: queries[q] for q in qids}, {q: qrels[q] for q in qids}


def compute_metrics(ranked: list[str], rel_map: dict[str, int]) -> dict[str, float]:
    """Compute Recall@{5,10,20}, Precision@10, MRR@10, and graded nDCG@10."""
    relevant = set(rel_map.keys())
    n_rel = len(relevant)
    top5, top10, top20 = ranked[:5], ranked[:10], ranked[:20]

    dcg = sum(rel_map.get(did, 0) / math.log2(i + 1) for i, did in enumerate(top10, start=1))
    ideal_rels = sorted(rel_map.values(), reverse=True)[:10]
    idcg = sum(r / math.log2(i + 1) for i, r in enumerate(ideal_rels, start=1))

    mrr10 = 0.0
    for i, did in enumerate(top10, start=1):
        if did in relevant:
            mrr10 = 1.0 / i
            break

    return {
        "Recall@5": len(set(top5) & relevant) / n_rel,
        "Recall@10": len(set(top10) & relevant) / n_rel,
        "Recall@20": len(set(top20) & relevant) / n_rel,
        "Precision@10": len(set(top10) & relevant) / 10.0,
        "MRR@10": mrr10,
        "nDCG@10": (dcg / idcg) if idcg > 0 else 0.0,
    }


def aggregate(per_query: list[dict[str, float]]) -> dict[str, float]:
    keys = ["Recall@5", "Recall@10", "Recall@20", "Precision@10", "MRR@10", "nDCG@10"]
    return {k: round(float(np.mean([m[k] for m in per_query])), 4) for k in keys}


def embed_corpus_cached(
    name: str, mgr: IndexManager, chunks: list[DocumentChunk], cache_dir: Path | None
) -> np.ndarray:
    emb_path = (cache_dir / f"{name}_doc_embs.npy") if cache_dir else None
    if emb_path and emb_path.exists():
        arr = np.load(str(emb_path))
        if arr.shape[0] == len(chunks):
            print(f"  Loaded cached embeddings from {emb_path}", flush=True)
            return arr

    print(f"  Embedding {len(chunks)} docs (length-sorted, batch=128)...", flush=True)
    t_emb = time.perf_counter()
    order = sorted(range(len(chunks)), key=lambda i: len(chunks[i].content))
    sorted_texts = [chunks[i].content for i in order]
    sorted_embs = mgr.embedding_engine.embed_texts(sorted_texts, batch_size=128)
    print(f"  Embedded {len(chunks)} docs in {time.perf_counter() - t_emb:.1f}s", flush=True)
    embs = np.empty_like(sorted_embs)
    for pos, orig_idx in enumerate(order):
        embs[orig_idx] = sorted_embs[pos]
    if emb_path:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(str(emb_path), embs)
    return embs


def batch_score_pairs(
    ce_engine: CrossEncoderEngine, pairs: list[tuple[str, str]], batch_size: int = 64
) -> dict[tuple[str, str], float]:
    unique_pairs = list(dict.fromkeys(pairs))
    if not unique_pairs:
        return {}
    order = sorted(range(len(unique_pairs)), key=lambda i: len(unique_pairs[i][0]) + len(unique_pairs[i][1]))
    sorted_pairs = [unique_pairs[i] for i in order]
    scores: list[float] = []
    t0 = time.perf_counter()
    for start in range(0, len(sorted_pairs), batch_size):
        batch = sorted_pairs[start : start + batch_size]
        scores.extend(float(s) for s in ce_engine.predict(batch))
        done = len(scores)
        if done % 1024 == 0 or done == len(sorted_pairs):
            rate = done / max(time.perf_counter() - t0, 1e-6)
            eta = (len(sorted_pairs) - done) / max(rate, 1e-6)
            print(f"    CE progress: {done}/{len(sorted_pairs)} ({rate:.1f} pairs/s, ETA {eta:.0f}s)", flush=True)
    return {sorted_pairs[i]: scores[i] for i in range(len(sorted_pairs))}


def evaluate_dataset(
    name: str,
    dataset_dir: Path,
    cache_dir: Path | None = None,
    max_queries: int | None = None,
) -> dict[str, Any]:
    chunks, queries, qrels = load_beir_dataset(dataset_dir)
    qids = list(queries.keys())
    if max_queries is not None:
        qids = qids[:max_queries]

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"beir_{name}_"))
    try:
        mgr = IndexManager(storage_dir=tmp_dir)
        embs = embed_corpus_cached(name, mgr, chunks, cache_dir)
        mgr.vector_index.add_chunks(chunks, embs)
        mgr.bm25_index.add_chunks(chunks)
        mgr.metadata_store.add_chunks(chunks)

        sparse = SparseRetriever(
            bm25_index=mgr.bm25_index,
            metadata_store=mgr.metadata_store,
        )
        dense = DenseRetriever(
            vector_index=mgr.vector_index,
            metadata_store=mgr.metadata_store,
            embedding_engine=mgr.embedding_engine,
        )
        hybrid = HybridRetriever(
            index_manager=mgr,
            dense_retriever=dense,
            sparse_retriever=sparse,
        )

        # Warm-up query embeddings and run B1-B3
        b1_m, b2_m, b3_m = [], [], []
        b3_responses: dict[str, Any] = {}
        ce_pairs: list[tuple[str, str]] = []
        default_max_ce = CrossEncoderReranker().max_cross_encoder_candidates
        lat: dict[str, list[float]] = {"B1": [], "B2": [], "B3": []}

        print(
            f"  Running B1-B3 on {len(qids)} queries ({len(chunks)} docs, {type(mgr.vector_index._index).__name__})...",
            flush=True,
        )
        for qid in qids:
            query = queries[qid]
            rel_map = qrels[qid]

            t0 = time.perf_counter()
            r1 = sparse.retrieve(query=query, top_k=50)
            lat["B1"].append((time.perf_counter() - t0) * 1000.0)
            b1_m.append(compute_metrics([c[0] for c in r1], rel_map))

            t0 = time.perf_counter()
            r2 = dense.retrieve(query=query, top_k=50)
            lat["B2"].append((time.perf_counter() - t0) * 1000.0)
            b2_m.append(compute_metrics([c[0] for c in r2], rel_map))

            t0 = time.perf_counter()
            r3 = hybrid.retrieve(query=query, top_k_fused=50, use_cache=False)
            lat["B3"].append((time.perf_counter() - t0) * 1000.0)
            b3_responses[qid] = r3
            b3_m.append(compute_metrics([c.chunk_id for c in r3.candidates], rel_map))

            attn_q = clean_query_for_reranking(query)
            for c in r3.candidates[:default_max_ce]:
                ce_pairs.append((attn_q, c.content))

        print(
            f"  Interim B1-B3: "
            f"B1={aggregate(b1_m)['nDCG@10']:.4f}, B2={aggregate(b2_m)['nDCG@10']:.4f}, "
            f"B3={aggregate(b3_m)['nDCG@10']:.4f} | CE pairs={len(set(ce_pairs))}",
            flush=True,
        )
        # Batch score unique CE pairs and evaluate B4 with repo defaults
        ce_engine = CrossEncoderEngine()
        logits_map = batch_score_pairs(ce_engine, ce_pairs)
        reranker = CrossEncoderReranker(engine=PrecomputedCrossEncoderEngine(logits_map))

        b4_m = []
        for qid in qids:
            r3 = b3_responses[qid]
            ranked = reranker.rerank(query=queries[qid], candidates=r3.candidates, top_n=20)
            b4_m.append(compute_metrics([c.chunk_id for c in ranked.chunks], qrels[qid]))

        return {
            "dataset": name,
            "num_docs": len(chunks),
            "num_queries": len(qids),
            "index_class": type(mgr.vector_index._index).__name__,
            "reranker_defaults": {
                "threshold": reranker.default_threshold,
                "max_cross_encoder_candidates": reranker.max_cross_encoder_candidates,
                "blend_with_initial": reranker.default_blend_with_initial,
                "blend_alpha": reranker.default_blend_alpha,
            },
            "metrics": {
                "B1": aggregate(b1_m),
                "B2": aggregate(b2_m),
                "B3": aggregate(b3_m),
                "B4": aggregate(b4_m),
            },
            "latency_ms": {
                k: {
                    "median_ms": round(float(np.median(v)), 2),
                    "p95_ms": round(float(np.percentile(v, 95)), 2),
                }
                for k, v in lat.items()
            },
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate repo retrieval pipeline on BEIR datasets.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory containing BEIR dataset folders.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["scifact", "nfcorpus"],
        help="Dataset folder names under --data-dir.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional directory for caching document embedding .npy arrays.",
    )
    parser.add_argument(
        "--max-queries",
        type=int,
        default=None,
        help="Optional cap on number of queries per dataset for fast smoke checks.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "results" / "beir_eval.json",
        help="Path to write JSON evaluation summary.",
    )
    args = parser.parse_args()

    if os.environ.get("HF_HUB_OFFLINE") is None:
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    results: dict[str, Any] = {}
    for ds in args.datasets:
        ds_dir = args.data_dir / ds
        if not ds_dir.is_dir():
            raise FileNotFoundError(f"BEIR dataset directory not found: {ds_dir}")
        print(f"\n=== Evaluating {ds} ===", flush=True)
        res = evaluate_dataset(ds, ds_dir, cache_dir=args.cache_dir, max_queries=args.max_queries)
        results[ds] = res
        for label in ("B1", "B2", "B3", "B4"):
            m = res["metrics"][label]
            print(
                f"  {label}: nDCG@10={m['nDCG@10']:.4f}  MRR@10={m['MRR@10']:.4f}  "
                f"Recall@10={m['Recall@10']:.4f}  Recall@20={m['Recall@20']:.4f}",
                flush=True,
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved BEIR evaluation results to {args.output}", flush=True)


if __name__ == "__main__":
    main()
