"""
RAG Evaluation Pipeline — RAGAS-inspired metrics.

Three core metrics that matter in production:

1. ANSWER FAITHFULNESS
   Does the answer contain ONLY information from the retrieved context?
   Hallucinations = low faithfulness.
   Method: LLM-as-judge — decompose answer into claims, verify each claim
   is supported by context.

2. ANSWER RELEVANCE
   Does the answer actually address the question?
   A perfectly faithful but off-topic answer = low relevance.
   Method: embed both question and answer, measure cosine similarity.
   Also: generate hypothetical questions from the answer, compare to original.

3. CONTEXT PRECISION
   Are the retrieved chunks actually useful for answering the question?
   Retrieving 20 irrelevant chunks = low precision.
   Method: LLM-as-judge — for each chunk, decide if it contributed to the answer.

Output: per-query metrics + aggregate scores + CSV report.
"""

import os
import csv
import json
from typing import List, Dict
import numpy as np
from openai import OpenAI


JUDGE_MODEL  = "gpt-3.5-turbo"   # cheap judge — gpt-4o for production
EMBED_MODEL  = "text-embedding-3-small"


# ── Faithfulness ─────────────────────────────────────────────────────────────

FAITHFULNESS_PROMPT = """You are evaluating whether an answer is faithful to a given context.

Context:
{context}

Answer:
{answer}

Task: List each factual claim in the answer. For each claim, judge whether it is:
- SUPPORTED: directly stated or clearly implied by the context
- UNSUPPORTED: not found in the context (possible hallucination)
- IRRELEVANT: not a factual claim (e.g. "I cannot find...")

Respond in JSON:
{{"claims": [{{"claim": "...", "verdict": "SUPPORTED|UNSUPPORTED|IRRELEVANT"}}]}}"""


def compute_faithfulness(answer: str, chunks: List[Dict],
                          client: OpenAI) -> Dict:
    """
    Faithfulness = supported_claims / (supported + unsupported claims).
    Returns score in [0, 1] and the claim breakdown.
    """
    context = "\n\n".join(c["text"] for c in chunks)
    prompt  = FAITHFULNESS_PROMPT.format(context=context[:3000], answer=answer)

    resp = client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        response_format={"type": "json_object"},
    )

    try:
        data   = json.loads(resp.choices[0].message.content)
        claims = data.get("claims", [])
    except Exception:
        return {"score": None, "claims": [], "error": "parse_failed"}

    supported   = sum(1 for c in claims if c.get("verdict") == "SUPPORTED")
    unsupported = sum(1 for c in claims if c.get("verdict") == "UNSUPPORTED")
    total_factual = supported + unsupported

    score = supported / total_factual if total_factual > 0 else 1.0
    return {
        "score":       round(score, 4),
        "supported":   supported,
        "unsupported": unsupported,
        "claims":      claims,
        "tokens":      resp.usage.total_tokens,
    }


# ── Answer Relevance ─────────────────────────────────────────────────────────

def compute_answer_relevance(question: str, answer: str,
                              client: OpenAI, n_hypothetical: int = 3) -> Dict:
    """
    Answer relevance via reverse question generation:
    1. Generate N hypothetical questions that the answer could be answering.
    2. Embed original question + hypothetical questions.
    3. Score = mean cosine similarity between original and hypotheticals.

    Intuition: a relevant answer should re-generate questions similar to the original.
    """
    # Step 1: generate hypothetical questions
    gen_prompt = f"""Given the following answer, generate {n_hypothetical} questions 
that this answer could be responding to. Output as JSON: {{"questions": ["q1","q2","q3"]}}

Answer: {answer}"""

    resp = client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[{"role": "user", "content": gen_prompt}],
        temperature=0.3,
        response_format={"type": "json_object"},
    )
    try:
        data  = json.loads(resp.choices[0].message.content)
        hyps  = data.get("questions", [])[:n_hypothetical]
    except Exception:
        return {"score": None, "error": "parse_failed"}

    if not hyps:
        return {"score": None, "error": "no_hypothetical_questions"}

    # Step 2: embed
    all_texts  = [question] + hyps
    embed_resp = client.embeddings.create(model=EMBED_MODEL, input=all_texts)
    vecs       = np.array([e.embedding for e in embed_resp.data])

    orig_vec   = vecs[0]
    hyp_vecs   = vecs[1:]

    # Cosine similarities
    def cosine(a, b):
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))

    sims  = [cosine(orig_vec, h) for h in hyp_vecs]
    score = float(np.mean(sims))

    return {
        "score":              round(score, 4),
        "hypothetical_qs":    hyps,
        "similarities":       [round(s, 4) for s in sims],
        "tokens":             resp.usage.total_tokens + embed_resp.usage.total_tokens,
    }


# ── Context Precision ─────────────────────────────────────────────────────────

CONTEXT_PRECISION_PROMPT = """You are evaluating whether a context chunk is useful 
for answering a question.

Question: {question}

Context chunk:
{chunk}

Answer: YES if this chunk contains information useful for answering the question.
Answer: NO if it is irrelevant.

Respond in JSON: {{"useful": true|false, "reason": "brief explanation"}}"""


def compute_context_precision(question: str, chunks: List[Dict],
                               answer: str, client: OpenAI) -> Dict:
    """
    Context precision = (useful chunks) / (total retrieved chunks).
    A system retrieving many irrelevant chunks has low precision.
    """
    verdicts = []
    total_tokens = 0

    for i, chunk in enumerate(chunks):
        prompt = CONTEXT_PRECISION_PROMPT.format(
            question=question,
            chunk=chunk["text"][:800]
        )
        resp = client.chat.completions.create(
            model=JUDGE_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            response_format={"type": "json_object"},
        )
        total_tokens += resp.usage.total_tokens
        try:
            data = json.loads(resp.choices[0].message.content)
            verdicts.append({
                "chunk_idx": i,
                "source":    chunk.get("source", ""),
                "useful":    data.get("useful", False),
                "reason":    data.get("reason", ""),
            })
        except Exception:
            verdicts.append({"chunk_idx": i, "useful": False, "reason": "parse_failed"})

    useful = sum(1 for v in verdicts if v["useful"])
    score  = useful / len(chunks) if chunks else 0.0

    return {
        "score":         round(score, 4),
        "useful_chunks": useful,
        "total_chunks":  len(chunks),
        "verdicts":      verdicts,
        "tokens":        total_tokens,
    }


# ── Full Evaluation ───────────────────────────────────────────────────────────

def evaluate_single(question: str, answer: str, chunks: List[Dict],
                     client: OpenAI) -> Dict:
    """Run all three metrics on a single Q/A/context triple."""
    print(f"  Evaluating faithfulness...")
    faith = compute_faithfulness(answer, chunks, client)

    print(f"  Evaluating answer relevance...")
    rel   = compute_answer_relevance(question, answer, client)

    print(f"  Evaluating context precision...")
    prec  = compute_context_precision(question, chunks, answer, client)

    return {
        "faithfulness":      faith["score"],
        "answer_relevance":  rel["score"],
        "context_precision": prec["score"],
        "faithfulness_detail":  faith,
        "relevance_detail":     rel,
        "precision_detail":     prec,
    }


def evaluate_dataset(qa_pairs: List[Dict], retriever, generator_fn,
                      output_csv: str = "eval_results.csv",
                      openai_key: str = None) -> Dict:
    """
    Evaluate over a dataset of {question, ground_truth} pairs.

    qa_pairs: list of {"question": str, "ground_truth": str (optional)}
    retriever: HybridRetriever instance
    generator_fn: callable(question, chunks) → {answer, ...}

    Returns aggregate metrics and saves per-query CSV.
    """
    client  = OpenAI(api_key=openai_key or os.environ["OPENAI_API_KEY"])
    results = []

    for i, qa in enumerate(qa_pairs):
        question = qa["question"]
        print(f"\n[{i+1}/{len(qa_pairs)}] {question[:60]}...")

        # Retrieve
        chunks = retriever.retrieve(question, top_k=5)

        # Generate
        gen = generator_fn(question, chunks)
        answer = gen["answer"]

        # Evaluate
        metrics = evaluate_single(question, answer, chunks, client)
        metrics.update({
            "question":      question,
            "answer":        answer[:200],
            "ground_truth":  qa.get("ground_truth", ""),
            "n_chunks":      len(chunks),
        })
        results.append(metrics)

        # Print per-query scores
        print(f"  Faithfulness:      {metrics['faithfulness']}")
        print(f"  Answer relevance:  {metrics['answer_relevance']}")
        print(f"  Context precision: {metrics['context_precision']}")

    # Write CSV
    if results:
        fieldnames = ["question", "answer", "faithfulness",
                      "answer_relevance", "context_precision",
                      "n_chunks", "ground_truth"]
        with open(output_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(results)
        print(f"\nResults saved to {output_csv}")

    # Aggregate
    valid_f = [r["faithfulness"]      for r in results if r["faithfulness"]      is not None]
    valid_r = [r["answer_relevance"]  for r in results if r["answer_relevance"]  is not None]
    valid_p = [r["context_precision"] for r in results if r["context_precision"] is not None]

    agg = {
        "n_questions":       len(results),
        "avg_faithfulness":      round(float(np.mean(valid_f)),  4) if valid_f else None,
        "avg_answer_relevance":  round(float(np.mean(valid_r)),  4) if valid_r else None,
        "avg_context_precision": round(float(np.mean(valid_p)),  4) if valid_p else None,
        "per_query":             results,
    }
    print("\n── Aggregate Scores ─────────────────────────────────────")
    print(f"  Avg Faithfulness:      {agg['avg_faithfulness']}")
    print(f"  Avg Answer Relevance:  {agg['avg_answer_relevance']}")
    print(f"  Avg Context Precision: {agg['avg_context_precision']}")
    return agg
