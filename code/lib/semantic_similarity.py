"""Embedding-based semantic similarity for reasoning evaluation.

Compares model reasoning against the per-question gold rationale by *meaning*
(multilingual sentence embeddings + cosine) rather than lexical overlap, which
paraphrase- and Chinese-tokenization issues make unreliable. Complements the
lexical CoT-similarity metric in reasoning_quality.py.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

# Symmetric multilingual STS model (Chinese + English), small and CPU-friendly.
DEFAULT_EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def _load_sentence_transformer(model_name: str):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    # Default max_seq_length for MiniLM is 128, which truncates longer (e.g. English
    # few-shot) reasoning chains and unfairly deflates their similarity. Raise it.
    model.max_seq_length = 256
    return ("st", model)


def _load_hf(model_name: str):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    return ("hf", (tokenizer, model, torch))


@lru_cache(maxsize=2)
def load_embedder(model_name: str = DEFAULT_EMBED_MODEL):
    """Load a sentence embedder, preferring sentence-transformers with a HF fallback."""
    try:
        return _load_sentence_transformer(model_name)
    except Exception:
        return _load_hf(model_name)


def _mean_pool(last_hidden, attention_mask, torch):
    mask = attention_mask.unsqueeze(-1).float()
    summed = (last_hidden * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


def embed(texts: list[str], *, embedder: Any = None, batch_size: int = 64):
    """Return L2-normalized embeddings (numpy array) for a list of texts."""
    import numpy as np

    kind, obj = embedder or load_embedder()
    if kind == "st":
        return obj.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    tokenizer, model, torch = obj
    chunks = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        enc = tokenizer(
            batch, padding=True, truncation=True, max_length=256, return_tensors="pt"
        )
        with torch.inference_mode():
            out = model(**enc)
        emb = _mean_pool(out.last_hidden_state, enc["attention_mask"], torch)
        emb = torch.nn.functional.normalize(emb, p=2, dim=1)
        chunks.append(emb.cpu().numpy())
    return np.concatenate(chunks, axis=0)


def cosine_rows(a_emb, b_emb):
    """Row-wise cosine similarity for two aligned, normalized embedding matrices."""
    return (a_emb * b_emb).sum(axis=1)


def semantic_similarities(
    pairs: list[tuple[str, str]],
    *,
    model_name: str = DEFAULT_EMBED_MODEL,
    batch_size: int = 64,
) -> list[float]:
    """Cosine similarity for each (text_a, text_b) pair. Empty pairs score 0.0."""
    if not pairs:
        return []
    embedder = load_embedder(model_name)
    a_texts = [a for a, _ in pairs]
    b_texts = [b for _, b in pairs]
    a_emb = embed(a_texts, embedder=embedder, batch_size=batch_size)
    b_emb = embed(b_texts, embedder=embedder, batch_size=batch_size)
    return [float(x) for x in cosine_rows(a_emb, b_emb)]
