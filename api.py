"""
FastAPI endpoint for Production RAG pipeline.

Endpoints:
  POST /ingest   — ingest documents from a directory
  POST /query    — query the RAG pipeline
  POST /evaluate — run evaluation on a test set
  GET  /health   — health check
"""

import os
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from ingest import ingest
from retriever import HybridRetriever
from generator import generate
from evaluate import evaluate_dataset

app = FastAPI(title="Production RAG Pipeline", version="1.0.0")

# Global state — in production use a proper registry / dependency injection
_retriever = None
_qclient   = None
_collection = "my_kb"


# ── Request/Response models ────────────────────────────────────────────────

class IngestRequest(BaseModel):
    docs_dir:    str = "./docs"
    collection:  str = "my_kb"
    qdrant_url:  Optional[str] = None

class QueryRequest(BaseModel):
    question:    str
    top_k:       int = 5
    model:       str = "gpt-3.5-turbo"
    collection:  str = "my_kb"

class QueryResponse(BaseModel):
    answer:       str
    citations:    List[str]
    chunks_used:  int
    tokens:       dict

class EvalRequest(BaseModel):
    questions:   List[str]
    collection:  str = "my_kb"
    output_csv:  str = "eval_results.csv"


# ── Endpoints ──────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "retriever_loaded": _retriever is not None}


@app.post("/ingest")
def ingest_docs(req: IngestRequest):
    global _retriever, _qclient, _collection
    if not os.path.exists(req.docs_dir):
        raise HTTPException(400, f"docs_dir not found: {req.docs_dir}")
    _qclient    = ingest(req.docs_dir, req.collection, req.qdrant_url)
    _collection = req.collection
    _retriever  = HybridRetriever(_qclient, _collection)
    return {"status": "ingested", "collection": req.collection}


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if _retriever is None:
        raise HTTPException(400, "No documents ingested. Call /ingest first.")
    chunks = _retriever.retrieve(req.question, top_k=req.top_k)
    result = generate(req.question, chunks, model=req.model)
    return QueryResponse(
        answer=result["answer"],
        citations=result["citations"],
        chunks_used=result["context_used"],
        tokens=result["tokens"],
    )


@app.post("/evaluate")
def evaluate(req: EvalRequest):
    if _retriever is None:
        raise HTTPException(400, "No documents ingested. Call /ingest first.")
    qa_pairs = [{"question": q} for q in req.questions]

    def gen_fn(question, chunks):
        return generate(question, chunks)

    agg = evaluate_dataset(
        qa_pairs, _retriever, gen_fn,
        output_csv=req.output_csv
    )
    return {
        "avg_faithfulness":      agg["avg_faithfulness"],
        "avg_answer_relevance":  agg["avg_answer_relevance"],
        "avg_context_precision": agg["avg_context_precision"],
        "n_questions":           agg["n_questions"],
        "csv":                   req.output_csv,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
