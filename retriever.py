"""
Hybrid Retriever: dense semantic search + BM25 sparse search + cross-encoder reranking.

Why hybrid?
  Dense-only misses exact keyword matches ("GDPR Article 17" → sparse catches it).
  BM25-only misses semantic similarity ("car" vs "automobile").
  Hybrid + reranking is the production standard for enterprise RAG.

Architecture:
  1. Dense retrieval   → top-K via cosine similarity in Qdrant
  2. BM25 retrieval    → top-K via TF-IDF-like sparse scoring
  3. Reciprocal Rank Fusion (RRF) → merge both ranked lists
  4. Cross-encoder reranking → rerank top-N with a small cross-encoder model

Reciprocal Rank Fusion:
  score(doc) = Σ 1 / (rank_in_list + k)   where k=60 is standard
  Simple, parameter-free, works better than linear combination in practice.
"""

import os
from typing import List, Dict, Tuple
import numpy as np

from openai import OpenAI
from qdrant_client import QdrantClient


EMBED_MODEL = "text-embedding-3-small"
RRF_K       = 60       # RRF constant — higher = smoother blending


class BM25:
    """
    Lightweight in-memory BM25 over Qdrant payload texts.
    k1=1.5 (term saturation), b=0.75 (length normalisation) — standard defaults.
    """

    def __init__(self, docs: List[Dict], k1: float = 1.5, b: float = 0.75):
        import math
        from collections import Counter

        self.docs   = docs
        self.k1, self.b = k1, b
        self.N      = len(docs)
        self.avgdl  = sum(len(d["text"].split()) for d in docs) / max(self.N, 1)

        # Build inverted index
        self.idf    = {}
        self.tf_per_doc = []

        for doc in docs:
            tf = Counter(doc["text"].lower().split())
            self.tf_per_doc.append(tf)

        # IDF for each term
        all_terms = set(t for tf in self.tf_per_doc for t in tf)
        for term in all_terms:
            df = sum(1 for tf in self.tf_per_doc if term in tf)
            self.idf[term] = math.log((self.N - df + 0.5) / (df + 0.5) + 1)

    def score(self, query: str, top_k: int = 20) -> List[Tuple[int, float]]:
        """Returns list of (doc_index, bm25_score) sorted descending."""
        terms = query.lower().split()
        scores = []
        for idx, tf in enumerate(self.tf_per_doc):
            dl   = sum(tf.values())
            s    = 0.0
            for term in terms:
                if term not in self.idf:
                    continue
                freq = tf.get(term, 0)
                # BM25 formula
                s += self.idf[term] * (
                    freq * (self.k1 + 1) /
                    (freq + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
                )
            scores.append((idx, s))
        return sorted(scores, key=lambda x: -x[1])[:top_k]


def reciprocal_rank_fusion(ranked_lists: List[List[int]],
                            k: int = RRF_K) -> List[int]:
    """
    Merge multiple ranked lists using Reciprocal Rank Fusion.
    ranked_lists: each is a list of doc_ids sorted best-first.
    Returns merged list of doc_ids sorted by combined RRF score.
    """
    from collections import defaultdict
    scores = defaultdict(float)
    for ranked in ranked_lists:
        for rank, doc_id in enumerate(ranked):
            scores[doc_id] += 1.0 / (rank + k)
    return sorted(scores.keys(), key=lambda d: -scores[d])


class HybridRetriever:
    """
    Full hybrid retrieval pipeline:
      dense + BM25 → RRF fusion → optional cross-encoder reranking
    """

    def __init__(self, qclient: QdrantClient, collection: str,
                 openai_key: str = None,
                 use_reranker: bool = True):
        self.qc         = qclient
        self.collection = collection
        self.oai        = OpenAI(api_key=openai_key or os.environ["OPENAI_API_KEY"])
        self.use_reranker = use_reranker

        # Load all docs from Qdrant for BM25
        self._load_docs()

        # Cross-encoder reranker (small, CPU-feasible)
        if use_reranker:
            try:
                from sentence_transformers import CrossEncoder
                self.reranker = CrossEncoder(
                    "cross-encoder/ms-marco-MiniLM-L-6-v2", max_length=512
                )
                print("Reranker loaded: cross-encoder/ms-marco-MiniLM-L-6-v2")
            except ImportError:
                print("sentence-transformers not installed; skipping reranker")
                self.reranker = None
                self.use_reranker = False

    def _load_docs(self):
        """Scroll all documents from Qdrant for BM25 index."""
        records = []
        offset  = None
        while True:
            results, offset = self.qc.scroll(
                collection_name=self.collection,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            records.extend(results)
            if offset is None:
                break

        self._docs    = [r.payload for r in records]
        self._ids     = [r.id for r in records]
        self._bm25    = BM25(self._docs)
        print(f"BM25 index built over {len(self._docs)} chunks")

    def _dense_search(self, query: str, top_k: int = 20) -> List[int]:
        """Dense retrieval via Qdrant cosine similarity. Returns list of Qdrant IDs."""
        resp  = self.oai.embeddings.create(model=EMBED_MODEL, input=[query])
        vec   = resp.data[0].embedding
        hits  = self.qc.search(
            collection_name=self.collection,
            query_vector=vec,
            limit=top_k,
            with_payload=False,
        )
        return [h.id for h in hits]

    def _sparse_search(self, query: str, top_k: int = 20) -> List[int]:
        """BM25 retrieval. Returns list of Qdrant IDs."""
        scored = self._bm25.score(query, top_k)
        return [self._ids[idx] for idx, _ in scored]

    def _rerank(self, query: str, docs: List[Dict], top_n: int) -> List[Dict]:
        """Cross-encoder reranking on the fused candidate set."""
        if not self.reranker or not docs:
            return docs[:top_n]
        pairs  = [(query, d["text"]) for d in docs]
        scores = self.reranker.predict(pairs)
        ranked = sorted(zip(docs, scores), key=lambda x: -x[1])
        return [d for d, _ in ranked[:top_n]]

    def retrieve(self, query: str,
                 top_k: int = 5,
                 dense_k: int = 20,
                 sparse_k: int = 20) -> List[Dict]:
        """
        Full pipeline: dense + sparse → RRF → rerank → return top_k.
        Each returned chunk has: text, source, chunk_idx, score.
        """
        dense_ids  = self._dense_search(query, dense_k)
        sparse_ids = self._sparse_search(query, sparse_k)

        # RRF fusion
        fused_ids = reciprocal_rank_fusion([dense_ids, sparse_ids])

        # Fetch payloads for fused candidates
        id_to_payload = {r.id: r.payload
                         for r in self._docs.__class__.__new__(list.__class__)
                         if False}   # placeholder — built below

        # Build id → payload map
        id_to_payload = {}
        for i, qid in enumerate(self._ids):
            id_to_payload[qid] = self._docs[i]

        candidates = []
        for qid in fused_ids[:max(dense_k, sparse_k)]:
            if qid in id_to_payload:
                candidates.append(id_to_payload[qid])

        # Rerank
        results = self._rerank(query, candidates, top_k)
        return results
