"""Optional local cross-encoder reranker (FastEmbed/ONNX, no API cost)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from functools import lru_cache


class RerankerError(RuntimeError):
    """The local reranker failed to load or score passages."""


class Reranker(ABC):
    @abstractmethod
    def rerank(self, query: str, passages: list[str]) -> list[float]:
        """Return one relevance score per passage (higher is better)."""


class FastEmbedReranker(Reranker):
    def __init__(self, model_name: str) -> None:
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._encoder = TextCrossEncoder(model_name=model_name)
        except Exception as exc:  # model download or onnxruntime import failures
            raise RerankerError(f"Could not load reranker {model_name!r}: {exc}") from exc

    def rerank(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        try:
            scores = [float(score) for score in self._encoder.rerank(query, passages)]
        except Exception as exc:
            raise RerankerError(f"Reranker failed: {exc}") from exc
        if len(scores) != len(passages):
            raise RerankerError(
                f"Reranker returned {len(scores)} scores for {len(passages)} passages."
            )
        return scores


@lru_cache(maxsize=4)
def get_reranker(model_name: str) -> Reranker:
    return FastEmbedReranker(model_name)
