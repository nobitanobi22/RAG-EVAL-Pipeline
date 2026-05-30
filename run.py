"""
CLI demo — run the full pipeline end to end with sample docs.

Usage:
    # Quick demo with built-in sample documents
    python run.py

    # With your own docs
    python run.py --docs ./my_docs --questions "What is X?" "How does Y work?"

    # Run evaluation suite
    python run.py --eval
"""

import os
import argparse
from pathlib import Path

from ingest import ingest
from retriever import HybridRetriever
from generator import generate
from evaluate import evaluate_dataset


SAMPLE_DOCS = {
    "ai_overview.txt": """
Artificial Intelligence (AI) refers to the simulation of human intelligence processes 
by computer systems. These processes include learning (acquiring information and rules), 
reasoning (using rules to reach conclusions), and self-correction.

Machine Learning (ML) is a subset of AI that enables systems to learn from data without 
being explicitly programmed. Deep learning is a further subset using neural networks with 
many layers, enabling breakthroughs in image recognition, natural language processing, 
and game playing.

Large Language Models (LLMs) like GPT-4, Claude, and Gemini are trained on vast text 
corpora using transformer architectures. They excel at text generation, summarisation, 
translation, and question answering.
""",
    "rag_explained.txt": """
Retrieval-Augmented Generation (RAG) is a technique that combines information retrieval 
with text generation to produce grounded, factual responses.

RAG Pipeline:
1. Ingestion: Documents are chunked, embedded, and stored in a vector database.
2. Retrieval: Given a query, the system finds the most relevant chunks using semantic search.
3. Generation: Retrieved chunks are provided as context to an LLM, which generates an answer.

Advantages of RAG over fine-tuning:
- No retraining required when knowledge updates
- Answers are grounded in source documents (reduces hallucinations)
- Sources can be cited for transparency

Hybrid search combines dense vector similarity (semantic) with BM25 sparse retrieval 
(keyword matching). This catches both semantic matches and exact terminology.

Evaluation metrics for RAG systems:
- Faithfulness: are answers grounded in retrieved context?
- Answer relevance: does the answer address the question?
- Context precision: how many retrieved chunks are actually useful?
""",
    "vector_databases.txt": """
Vector databases store and index high-dimensional embedding vectors, enabling fast 
approximate nearest neighbour (ANN) search.

Popular vector databases in 2025:
- Qdrant: open-source, supports filtering, hybrid search. Can run in-memory or as a service.
- Pinecone: managed cloud service, easy scaling, serverless option.
- Weaviate: open-source, native hybrid search, GraphQL API.
- ChromaDB: lightweight, good for prototyping and small-scale applications.

Key concepts:
- HNSW (Hierarchical Navigable Small World): graph-based ANN algorithm used by most vector DBs.
- IVF (Inverted File Index): cluster-based ANN, faster for very large collections.
- Cosine similarity: measures angle between vectors, standard for text embeddings.
- Dot product: equivalent to cosine when vectors are normalised.

Chunking strategies affect retrieval quality significantly:
- Fixed-size chunking: simple, predictable, may break semantic units.
- Recursive character splitting: respects paragraph/sentence boundaries.
- Semantic chunking: groups sentences by embedding similarity (best but slowest).
"""
}

SAMPLE_QUESTIONS = [
    "What is the difference between AI and machine learning?",
    "How does RAG reduce hallucinations?",
    "What are the advantages of hybrid search over pure vector search?",
    "Which vector database is best for prototyping?",
    "What evaluation metrics should I use for a RAG system?",
]


def create_sample_docs(docs_dir: str):
    """Write sample documents to disk for the demo."""
    Path(docs_dir).mkdir(exist_ok=True)
    for fname, content in SAMPLE_DOCS.items():
        (Path(docs_dir) / fname).write_text(content.strip())
    print(f"Created {len(SAMPLE_DOCS)} sample documents in {docs_dir}/")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs",       default="./demo_docs")
    parser.add_argument("--collection", default="demo_kb")
    parser.add_argument("--questions",  nargs="+", default=SAMPLE_QUESTIONS[:3])
    parser.add_argument("--eval",       action="store_true",
                        help="Run full evaluation suite")
    parser.add_argument("--top_k",      type=int, default=3)
    args = parser.parse_args()

    # Step 1: Create sample docs if needed
    if not Path(args.docs).exists() or not list(Path(args.docs).iterdir()):
        print("No docs found, creating sample documents...")
        create_sample_docs(args.docs)

    # Step 2: Ingest
    print(f"\n{'='*55}")
    print("STEP 1: INGESTION")
    print('='*55)
    qclient = ingest(args.docs, args.collection)

    # Step 3: Build retriever
    print(f"\n{'='*55}")
    print("STEP 2: BUILDING RETRIEVER (Hybrid: Dense + BM25)")
    print('='*55)
    retriever = HybridRetriever(qclient, args.collection, use_reranker=False)

    # Step 4: Query loop
    print(f"\n{'='*55}")
    print("STEP 3: QUERY PIPELINE")
    print('='*55)

    for question in args.questions:
        print(f"\nQ: {question}")
        chunks = retriever.retrieve(question, top_k=args.top_k)
        result = generate(question, chunks)
        print(f"A: {result['answer']}")
        print(f"   Sources: {result['citations']}")
        print(f"   Tokens:  {result['tokens']['total']}")

    # Step 5: Evaluation (optional)
    if args.eval:
        print(f"\n{'='*55}")
        print("STEP 4: EVALUATION (RAGAS-style metrics)")
        print('='*55)
        qa_pairs = [{"question": q} for q in SAMPLE_QUESTIONS]

        def gen_fn(question, chunks):
            return generate(question, chunks)

        agg = evaluate_dataset(qa_pairs, retriever, gen_fn, "eval_results.csv")
        print(f"\nEvaluation complete. Results in eval_results.csv")


if __name__ == "__main__":
    main()
