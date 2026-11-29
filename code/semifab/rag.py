"""Air-gapped hybrid semantic/lexical RAG engine backed by Qwen2.5-7B-Instruct."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import RagConfig

logger = logging.getLogger(__name__)

_STOPWORDS = frozenset({
    "what", "the", "and", "are", "for", "with", "from", "that",
    "this", "in", "of", "to", "or", "is", "on", "reported",
})


@dataclass
class RagAnswer:
    query: str
    citations: list[tuple[str, float]]
    response: str


class LocalRagEngine:
    """Encodes internal PDF chunks and runs deterministic greedy generation with exact page citations."""

    def __init__(self, chunks: list[dict], cfg: RagConfig, device: torch.device) -> None:
        self.chunks = chunks
        self.cfg = cfg
        self.device = device

        texts = [c["text"] for c in chunks]
        self._chunk_tokens = [self._tokenize(t) for t in texts]

        logger.info("Encoding %d document chunks with %s", len(chunks), cfg.embedder_id)
        self._embedder = SentenceTransformer(cfg.embedder_id, device=str(device))
        self._chunk_embs = self._embedder.encode(
            texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False
        )
        # Keep embedder on CPU so full VRAM remains available for 7B BF16 weights
        self._embedder = self._embedder.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        logger.info("Loading %s in BF16", cfg.llm_id)
        self._tokenizer = AutoTokenizer.from_pretrained(cfg.llm_id)
        self._model = AutoModelForCausalLM.from_pretrained(
            cfg.llm_id, torch_dtype=torch.bfloat16, device_map="auto"
        )
        self.vram_allocated_gb = (
            torch.cuda.memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
        )
        logger.info("Loaded %s (%.2f GB VRAM allocated)", cfg.llm_id, self.vram_allocated_gb)

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        return {
            tok for tok in re.findall(r"[a-z0-9\-]+", text.lower())
            if len(tok) > 2 and tok not in _STOPWORDS
        }

    def query(self, question: str) -> RagAnswer:
        q_emb = self._embedder.encode([question], normalize_embeddings=True)[0]
        dense = self._chunk_embs @ q_emb
        q_toks = self._tokenize(question)
        lexical = np.array(
            [len(q_toks & ct) / max(1, len(q_toks)) for ct in self._chunk_tokens],
            dtype=np.float32,
        )
        scores = self.cfg.dense_weight * dense + self.cfg.lexical_weight * lexical
        top_indices = np.argsort(scores)[::-1][: self.cfg.top_k]

        context_blocks: list[str] = []
        citations: list[tuple[str, float]] = []
        for idx in top_indices:
            chunk = self.chunks[int(idx)]
            tag = f"[{chunk['source']}, p. {chunk['page']}]"
            citations.append((tag, float(scores[int(idx)])))
            context_blocks.append(f"{tag}\n{chunk['text']}")

        system_prompt = (
            "You are an on-premise semiconductor sustainability assistant (SEMI E187 air-gapped). "
            "Answer strictly using only the provided excerpts from TSMC's 2025 Sustainability Report. "
            "Append an exact bracket citation [2025-TSMC-Sustainability-Report-e.pdf, p. XX] at the end "
            "of every bullet point. Do not extrapolate or fabricate figures absent from the context."
        )
        user_prompt = (
            "Retrieved document excerpts:\n"
            + "\n\n".join(context_blocks)
            + f"\n\nQuestion:\n{question}"
        )
        prompt = self._tokenizer.apply_chat_template(
            [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            output = self._model.generate(
                **inputs,
                max_new_tokens=self.cfg.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        answer = self._tokenizer.decode(
            output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
        ).strip()
        return RagAnswer(query=question, citations=citations, response=answer)
