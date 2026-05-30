"""
Generator: assemble context from retrieved chunks → call LLM → return answer + citations.

Design choices:
  - System prompt enforces groundedness: "answer ONLY from context"
  - Each chunk is numbered so the model can cite [1], [2], etc.
  - Returns structured output: answer string + list of cited source names
  - Temperature=0 for deterministic, grounded answers (RAG default)
"""

import os
from typing import List, Dict, Tuple
from openai import OpenAI


SYSTEM_PROMPT = """You are a precise research assistant. Answer the user's question 
using ONLY the information provided in the numbered context chunks below.

Rules:
1. Cite your sources as [1], [2], etc. corresponding to the context numbers.
2. If the answer is not in the context, say "I cannot find this in the provided documents."
3. Do not use any prior knowledge outside the context.
4. Be concise and factual."""


def build_context_block(chunks: List[Dict]) -> str:
    """Format retrieved chunks into a numbered context block."""
    lines = []
    for i, chunk in enumerate(chunks, 1):
        source = chunk.get("source", "unknown")
        lines.append(f"[{i}] (Source: {source})\n{chunk['text']}")
    return "\n\n".join(lines)


def extract_citations(answer: str, chunks: List[Dict]) -> List[str]:
    """
    Parse [1], [2], etc. from the answer and return cited source names.
    """
    import re
    cited_indices = set(int(m) - 1 for m in re.findall(r'\[(\d+)\]', answer))
    sources = []
    for idx in sorted(cited_indices):
        if 0 <= idx < len(chunks):
            sources.append(chunks[idx].get("source", f"chunk_{idx}"))
    return list(dict.fromkeys(sources))   # deduplicate preserving order


def generate(query: str,
             chunks: List[Dict],
             model: str = "gpt-3.5-turbo",
             temperature: float = 0.0,
             max_tokens: int = 512,
             openai_key: str = None) -> Dict:
    """
    Generate an answer given a query and retrieved context chunks.

    Returns:
        {
            "answer":   str,
            "citations": list of source names cited,
            "context_used": int (number of chunks passed),
            "model":    str,
            "tokens":   {"prompt": int, "completion": int, "total": int}
        }
    """
    oai     = OpenAI(api_key=openai_key or os.environ["OPENAI_API_KEY"])
    context = build_context_block(chunks)

    user_message = f"""Context:
{context}

Question: {query}

Answer (cite sources as [1], [2], etc.):"""

    resp = oai.chat.completions.create(
        model=model,
        messages=[
            {"role": "system",  "content": SYSTEM_PROMPT},
            {"role": "user",    "content": user_message},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )

    answer    = resp.choices[0].message.content.strip()
    citations = extract_citations(answer, chunks)

    return {
        "answer":        answer,
        "citations":     citations,
        "context_used":  len(chunks),
        "model":         model,
        "tokens": {
            "prompt":     resp.usage.prompt_tokens,
            "completion": resp.usage.completion_tokens,
            "total":      resp.usage.total_tokens,
        }
    }
