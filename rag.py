# rag.py
from typing import List, Tuple
import chromadb
from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL, TOP_K, SYSTEM_PROMPT, N_CTX, MAX_NEW_TOKENS
from local_llm import generate, count_tokens

EMB = SentenceTransformer(EMBEDDING_MODEL)
DB  = chromadb.PersistentClient(path=".chroma").get_or_create_collection("ir_docs")

def retrieve(query: str, k: int = TOP_K) -> List[Tuple[str, dict]]:
    if DB.count() == 0:
        return []
    qemb = EMB.encode(query).tolist()
    res = DB.query(query_embeddings=[qemb], n_results=k)
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    return [(d, m) for d, m in zip(docs, metas) if isinstance(d, str) and d.strip()]

def build_context(pairs: List[Tuple[str, dict]]) -> Tuple[str, List[str]]:
    ctx_parts, cites = [], []
    for doc, meta in pairs:
        ctx_parts.append(doc)
        cites.append(meta.get("source", "unknown"))
    # dedupe citations, preserve order
    seen, uniq = set(), []
    for c in cites:
        if c not in seen:
            uniq.append(c); seen.add(c)
    return "\n\n---\n\n".join(ctx_parts), uniq

def make_prompt(system_prompt: str, context: str, user_query: str) -> str:
    ctx = context if context.strip() else "[no relevant context retrieved]"
    return f"{system_prompt}\n\nContext:\n{ctx}\n\nUser: {user_query}\nAssistant:"

def fit_to_context(prompt_prefix: str, chunks: List[str], max_new: int, budget: int) -> Tuple[str, int, List[str]]:
    """
    Iteratively drop tail chunks until (tokens(prompt) + max_new + margin) <= budget.
    Returns (final_prompt, final_max_new, used_chunks)
    """
    MARGIN = 32  # safety
    used = []
    prompt = prompt_prefix + ""  # start with no context, we’ll add below

    # Greedy build: add chunks until it would overflow
    for ch in chunks:
        trial = f"{prompt_prefix}\n\nContext:\n" + ("\n\n---\n\n".join(used + [ch])) + "\n\nUser:"
        if count_tokens(trial) + max_new + MARGIN <= budget:
            used.append(ch)
        else:
            break

    # If even the prefix is too big, cut max_new or fall back hard
    final_prompt = f"{prompt_prefix}\n\nContext:\n" + ("\n\n---\n\n".join(used) if used else "[no relevant context retrieved]") + "\n\nUser:"
    # Re-check and shrink max_new if necessary
    while count_tokens(final_prompt) + max_new + MARGIN > budget and max_new > 64:
        max_new = max(64, max_new // 2)

    return final_prompt, max_new, used

def answer(query: str, temperature: float = 0.1, max_tokens: int = None):
    max_new = max_tokens or MAX_NEW_TOKENS
    hits = retrieve(query)
    context, cites = build_context(hits)
    prompt_prefix = f"{SYSTEM_PROMPT}"

    # Construct a budgeted prompt
    # We’ll re-compose with a "User:" appended inside fit_to_context
    base = f"{prompt_prefix}"
    # Prepare candidate chunks (strings)
    chunk_texts = [d for d, _ in hits]

    # Build a temporary prefix that includes query, so token count is accurate
    prefix_with_query = f"{SYSTEM_PROMPT}\n\n" + f"User: {query}\n"
    # But the real prompt needs context before the query; fit_to_context handles that order.

    # Fit within N_CTX
    final_prompt, final_max, used_chunks = fit_to_context(
        prompt_prefix=f"{SYSTEM_PROMPT}",
        chunks=chunk_texts,
        max_new=max_new,
        budget=N_CTX
    )
    # Now append the query and "Assistant:" to the budgeted prompt
    final_prompt = final_prompt + f" {query}\nAssistant:"

    # If we ended up with no chunks, encourage hedging
    if not used_chunks:
        final_prompt += ("\n\n[Note: No supporting context found in the library. "
                         "If unsure, say so and suggest adding relevant infrared documents.]")

    out_text = generate(final_prompt, temperature=temperature, max_tokens=final_max)
    # Return only citations that correspond to used chunks
    used_cites = []
    for d, m in hits:
        if d in used_chunks and m.get("source") not in used_cites:
            used_cites.append(m.get("source"))
    return out_text, used_cites, hits
