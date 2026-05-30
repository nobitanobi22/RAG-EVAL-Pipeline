# Production RAG Pipeline with Evaluation

A production-grade Retrieval-Augmented Generation system with **hybrid search** (dense + BM25), **cross-encoder reranking**, and a **RAGAS-inspired evaluation harness** — measuring faithfulness, answer relevance, and context precision.

## Why this goes beyond tutorial RAG

| Capability | Basic RAG | This project |
|---|---|---|
| Search | Dense only | **Hybrid: Dense + BM25 + RRF fusion** |
| Ranking | Similarity score | **Cross-encoder reranking** |
| Evaluation | None | **3 RAGAS-style metrics** |
| API | Notebook | **FastAPI production endpoint** |
| Citations | None | **Per-claim source attribution** |

## Architecture

```
Documents → Chunk → Embed → Qdrant
                                ↓
Query → Dense Search ──→ RRF Fusion → Cross-encoder Rerank → LLM → Answer + Citations
      → BM25 Search  ──↗                                          ↓
                                                             RAGAS Eval
                                                      (faithfulness / relevance / precision)
```

## Setup

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...
```

## Quick start

```bash
# Demo with built-in sample docs
python run.py

# Your own docs
python run.py --docs ./my_docs --questions "What is X?" "How does Y work?"

# With evaluation
python run.py --eval
```

## API server

```bash
python api.py
# → http://localhost:8000/docs
```

```bash
# Ingest
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"docs_dir": "./docs", "collection": "my_kb"}'

# Query
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is RAG?", "top_k": 5}'
```

## Evaluation Metrics

**Faithfulness** — are answers grounded in retrieved context? LLM decomposes answer into claims, verifies each against context. Score = supported_claims / total_factual_claims.

**Answer Relevance** — does the answer address the question? Generates hypothetical questions from the answer, measures cosine similarity to original. Score ∈ [0, 1].

**Context Precision** — are retrieved chunks actually useful? LLM judges each chunk for utility. Score = useful_chunks / total_chunks.

## Files

```
rag-eval-pipeline/
├── ingest.py     # chunk → embed → Qdrant
├── retriever.py  # hybrid search (dense + BM25 + RRF) + reranker
├── generator.py  # context assembly → LLM → citations
├── evaluate.py   # faithfulness + relevance + precision
├── api.py        # FastAPI endpoint
├── run.py        # CLI demo
└── requirements.txt
```

## Roadmap (v2)
- [ ] Semantic chunking (group by embedding similarity)
- [ ] Multi-query retrieval (generate query variants to improve recall)
- [ ] Streaming answers via SSE
- [ ] Persistent Qdrant (Docker) + evaluation regression tracking
