"""
Classificador de estado: embedding consolidado -> state_id + confiança (+ margem).
k-NN vetorizado; desempate por similaridade; deduplicação opcional; versão em save/load.
Conforme Fase 2 - PROPOSTA_PIPELINE_TELA_TEMPO_REAL.md (2.3–2.7).
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

SAVE_VERSION = 1


def _normalize(emb: np.ndarray) -> np.ndarray:
    emb = np.asarray(emb, dtype=np.float32).ravel()
    norm = np.linalg.norm(emb)
    if norm > 0:
        emb = emb / norm
    return emb


class StateClassifier:
    """
    k-NN vetorizado: predição por similaridade de cosseno em uma matriz (escala a muitos exemplos).
    Desempate: entre estados com mesmo número de votos, escolhe o de maior similaridade média.
    Confiança: média das similaridades dos k vizinhos; margem = diferença para o segundo estado.
    """

    def __init__(
        self,
        state_ids: Optional[List[str]] = None,
        k: int = 3,
        dedup_min_similarity: Optional[float] = None,
    ):
        self.state_ids = list(state_ids or ["unknown"])
        self.k = max(1, k)
        self.dedup_min_similarity = dedup_min_similarity  # não adicionar se sim >= este com mesmo estado
        self._embeddings: List[np.ndarray] = []
        self._labels: List[str] = []

    def add_example(self, embedding: np.ndarray, state_id: str) -> bool:
        """
        Registra um exemplo. Retorna True se foi adicionado, False se ignorado por dedup.
        Se dedup_min_similarity for setado e existir exemplo do mesmo estado com sim >= esse valor, não adiciona.
        """
        if state_id not in self.state_ids:
            self.state_ids.append(state_id)
        emb = _normalize(np.asarray(embedding, dtype=np.float32))
        if self.dedup_min_similarity is not None and self._embeddings:
            same_mask = np.array([l == state_id for l in self._labels])
            if np.any(same_mask):
                same_embs = np.stack([self._embeddings[i] for i in range(len(self._labels)) if self._labels[i] == state_id])
                sims = np.dot(same_embs, emb)
                if np.max(sims) >= self.dedup_min_similarity:
                    return False
        self._embeddings.append(emb)
        self._labels.append(state_id)
        return True

    def predict(self, embedding: np.ndarray) -> Tuple[str, float, float]:
        """
        Retorna (state_id, confidence, margin).
        confidence = média das similaridades dos k vizinhos (0 a 1).
        margin = média_sim_vencedor - média_sim_segundo_estado (gap para segundo classificado).
        Sem exemplos -> ("unknown", 0.0, 0.0).
        """
        emb = _normalize(embedding)
        if len(self._embeddings) == 0:
            return (self.state_ids[0] if self.state_ids else "unknown", 0.0, 0.0)
        # Vetorizado: (1, dim) @ (dim, n) = (1, n)
        all_emb = np.stack(self._embeddings, axis=0)
        sims = np.dot(emb, all_emb.T).ravel()
        idx = np.argsort(sims)[::-1][: self.k]
        votes = [self._labels[i] for i in idx]
        vote_counts = Counter(votes)
        best_count = max(vote_counts.values())
        candidates = [s for s, c in vote_counts.items() if c == best_count]
        if len(candidates) == 1:
            state_id = candidates[0]
        else:
            best_mean = -1.0
            state_id = candidates[0]
            for s in candidates:
                mask = np.array([self._labels[i] == s for i in idx])
                m = float(np.mean(sims[idx][mask]))
                if m > best_mean:
                    best_mean = m
                    state_id = s
        confidence = float(np.mean(sims[idx]))
        # Margem: média dos vizinhos do vencedor - média dos vizinhos do segundo estado
        second_states = [s for s, c in vote_counts.items() if s != state_id]
        if not second_states:
            margin = 1.0
        else:
            winner_mask = np.array([self._labels[i] == state_id for i in idx])
            mean_winner = float(np.mean(sims[idx][winner_mask]))
            second_means = []
            for s in second_states:
                mask = np.array([self._labels[i] == s for i in idx])
                if np.any(mask):
                    second_means.append(float(np.mean(sims[idx][mask])))
            mean_second = max(second_means) if second_means else 0.0
            margin = mean_winner - mean_second
        return (state_id, confidence, margin)

    def save(self, path: str | Path) -> None:
        """Salva com version para compatibilidade futura."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        with open(path / "states.json", "w", encoding="utf-8") as f:
            json.dump({
                "state_ids": self.state_ids,
                "k": self.k,
                "version": SAVE_VERSION,
                "dedup_min_similarity": self.dedup_min_similarity,
            }, f, indent=2)
        if self._embeddings:
            np.save(path / "embeddings.npy", np.stack(self._embeddings))
            with open(path / "labels.json", "w", encoding="utf-8") as f:
                json.dump(self._labels, f, ensure_ascii=False)

    def load(self, path: str | Path) -> None:
        """Carrega; ignora campos novos de versões futuras."""
        path = Path(path)
        with open(path / "states.json", "r", encoding="utf-8") as f:
            data = json.load(f)
        self.state_ids = data.get("state_ids", ["unknown"])
        self.k = data.get("k", self.k)
        self.dedup_min_similarity = data.get("dedup_min_similarity")
        emb_path = path / "embeddings.npy"
        if emb_path.exists():
            self._embeddings = list(np.load(emb_path))
            with open(path / "labels.json", "r", encoding="utf-8") as f:
                self._labels = json.load(f)
        else:
            self._embeddings = []
            self._labels = []

    def counts_by_state(self) -> dict:
        """Retorna contagem de exemplos por state_id (para balanceamento)."""
        c = Counter(self._labels)
        return dict(c)

    def remove_last_example(self) -> bool:
        """Remove o último exemplo adicionado. Retorna True se removeu."""
        if not self._embeddings:
            return False
        self._embeddings.pop()
        self._labels.pop()
        return True

    @property
    def num_examples(self) -> int:
        return len(self._embeddings)
