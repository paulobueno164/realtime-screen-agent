"""
Buffer temporal de embeddings + pooling (média ou ponderado por recência).
Refinado: peso por recência, limite de tamanho do buffer.
Conforme Fase 2 - PROPOSTA_PIPELINE_TELA_TEMPO_REAL.md (2.1, 2.2).
"""
from __future__ import annotations

from collections import deque
from typing import Literal, Optional, Tuple

import numpy as np


class TemporalAggregator:
    """
    Mantém buffer (timestamp, embedding) dos últimos window_seconds.
    Vetor consolidado: média (uniforme) ou ponderada por recência (mais recente = mais peso).
    Opcional: max_embeddings para limitar tamanho do buffer.
    """

    def __init__(
        self,
        window_seconds: float = 5.0,
        min_embeddings: int = 2,
        embedding_dim: Optional[int] = None,
        max_embeddings: Optional[int] = None,
        weight_by_recency: Optional[Literal["linear", "exponential"]] = None,
        decay_half_life_seconds: float = 1.0,
    ):
        self.window_seconds = window_seconds
        self.min_embeddings = min_embeddings
        self.max_embeddings = max_embeddings
        self.weight_by_recency = weight_by_recency
        self.decay_half_life_seconds = decay_half_life_seconds
        self._buffer: deque[Tuple[float, np.ndarray]] = deque() if max_embeddings is None else deque(maxlen=max_embeddings)
        self._embedding_dim = embedding_dim

    def add(self, timestamp: float, embedding: np.ndarray) -> None:
        """Adiciona (timestamp, embedding); remove entradas fora da janela; respeita max_embeddings."""
        if self._embedding_dim is None:
            self._embedding_dim = embedding.shape[0]
        self._buffer.append((timestamp, embedding))
        cutoff = timestamp - self.window_seconds
        while self._buffer and self._buffer[0][0] < cutoff:
            self._buffer.popleft()

    def get_pooled_vector(self, now: float) -> Optional[np.ndarray]:
        """
        Retorna vetor consolidado (média ou média ponderada por recência), L2-normalizado.
        Pesos: exponential = exp(- (now - t) / half_life); linear = (now - t) mais recente = maior peso.
        """
        cutoff = now - self.window_seconds
        valid = [(t, e) for t, e in self._buffer if t >= cutoff]
        if len(valid) < self.min_embeddings:
            return None
        timestamps = np.array([t for t, _ in valid], dtype=np.float64)
        embeddings = np.array([e for _, e in valid], dtype=np.float32)
        if self.weight_by_recency == "exponential":
            age = now - timestamps
            half = self.decay_half_life_seconds
            weights = np.exp(-age * (np.log(2) / half))
        elif self.weight_by_recency == "linear":
            age = now - timestamps
            weights = np.maximum(0, 1.0 - age / self.window_seconds)
        else:
            weights = np.ones(len(valid), dtype=np.float64)
        weights /= weights.sum()
        pooled = np.average(embeddings, axis=0, weights=weights)
        norm = np.linalg.norm(pooled)
        if norm > 0:
            pooled = pooled / norm
        return pooled.astype(np.float32)

    def clear(self) -> None:
        self._buffer.clear()

    @property
    def count(self) -> int:
        return len(self._buffer)
