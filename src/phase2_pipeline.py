"""
Pipeline Fase 2: agregação temporal + classificador de estado + histerese.
Refinado: pooling ponderado, k-NN vetorizado, margem, histerese (N consecutivos / tempo mínimo).
Conforme PROPOSTA_PIPELINE_TELA_TEMPO_REAL.md (Fase 2).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .state_classifier import StateClassifier
from .temporal_aggregator import TemporalAggregator


@dataclass
class Phase2Output:
    """Saída do estágio estado: state_id, confiança, margem (e vetor consolidado se útil)."""
    state_id: str
    confidence: float
    margin: float = 0.0
    pooled_embedding: Optional[np.ndarray] = None


class Phase2Pipeline:
    """
    Adiciona embedding ao buffer; opcionalmente classifica (run_classifier).
    Histerese: só emite mudança de estado após N predições consecutivas iguais ou tempo mínimo no estado.
    """

    def __init__(
        self,
        aggregator: TemporalAggregator,
        classifier: StateClassifier,
        unknown_threshold: float = 0.5,
        margin_threshold: Optional[float] = None,
        min_consecutive_predictions: int = 1,
        min_seconds_in_state: float = 0.0,
    ):
        self.aggregator = aggregator
        self.classifier = classifier
        self.unknown_threshold = unknown_threshold
        self.margin_threshold = margin_threshold  # se setado e margin < este, força unknown
        self.min_consecutive_predictions = min_consecutive_predictions
        self.min_seconds_in_state = min_seconds_in_state
        self._emitted_state_id: Optional[str] = None
        self._current_state_id: Optional[str] = None
        self._consecutive_count: int = 0
        self._first_seen_at: float = 0.0

    def process(
        self,
        timestamp: float,
        embedding: np.ndarray,
        run_classifier: bool = True,
    ) -> Optional[Phase2Output]:
        """
        Sempre adiciona embedding ao buffer.
        Se run_classifier=False, retorna None (só atualiza buffer).
        Se run_classifier=True e houver vetor consolidado, classifica e aplica histerese:
        só retorna state_id diferente do último emitido quando consecutive >= min_consecutive
        ou tempo no estado >= min_seconds_in_state.
        """
        self.aggregator.add(timestamp, embedding)
        if not run_classifier:
            return None
        pooled = self.aggregator.get_pooled_vector(timestamp)
        if pooled is None:
            return None
        state_id, confidence, margin = self.classifier.predict(pooled)
        if confidence < self.unknown_threshold and state_id != "unknown":
            state_id = "unknown"
        if self.margin_threshold is not None and margin < self.margin_threshold and state_id != "unknown":
            state_id = "unknown"
        if self._current_state_id is None:
            self._current_state_id = state_id
            self._consecutive_count = 1
            self._first_seen_at = timestamp
            self._emitted_state_id = state_id
            return Phase2Output(state_id=state_id, confidence=confidence, margin=margin, pooled_embedding=pooled)
        if state_id == self._current_state_id:
            self._consecutive_count += 1
        else:
            self._current_state_id = state_id
            self._consecutive_count = 1
            self._first_seen_at = timestamp
        time_in_state = timestamp - self._first_seen_at
        can_emit = (
            self._consecutive_count >= self.min_consecutive_predictions
            or time_in_state >= self.min_seconds_in_state
        )
        if can_emit and self._current_state_id != self._emitted_state_id:
            self._emitted_state_id = self._current_state_id
        out_id = self._emitted_state_id
        return Phase2Output(state_id=out_id, confidence=confidence, margin=margin, pooled_embedding=pooled)


def build_phase2_from_config(config: dict) -> Phase2Pipeline:
    """Constrói Phase2Pipeline a partir do dict de configuração."""
    state_cfg = config.get("state", config.get("phase2", {}))
    agg_cfg = state_cfg.get("aggregator", {})
    clf_cfg = state_cfg.get("classifier", {})
    hyst_cfg = state_cfg.get("hysteresis", {})
    aggregator = TemporalAggregator(
        window_seconds=agg_cfg.get("window_seconds", 5.0),
        min_embeddings=agg_cfg.get("min_embeddings", 2),
        max_embeddings=agg_cfg.get("max_embeddings"),
        weight_by_recency=agg_cfg.get("weight_by_recency"),
        decay_half_life_seconds=agg_cfg.get("decay_half_life_seconds", 1.0),
    )
    state_ids = state_cfg.get("state_ids", ["unknown"])
    classifier = StateClassifier(
        state_ids=state_ids,
        k=clf_cfg.get("k", 3),
        dedup_min_similarity=clf_cfg.get("dedup_min_similarity"),
    )
    examples_path = clf_cfg.get("examples_path")
    if examples_path and (Path(examples_path) / "states.json").exists():
        classifier.load(Path(examples_path))
    return Phase2Pipeline(
        aggregator=aggregator,
        classifier=classifier,
        unknown_threshold=state_cfg.get("unknown_threshold", 0.5),
        margin_threshold=state_cfg.get("margin_threshold"),
        min_consecutive_predictions=hyst_cfg.get("min_consecutive_predictions", 1),
        min_seconds_in_state=hyst_cfg.get("min_seconds_in_state", 0.0),
    )


def build_agent_state_classifier_from_config(config: dict) -> StateClassifier:
    """
    Constrói apenas o StateClassifier para uso no modo agente (Fase 8).
    Não cria TemporalAggregator nem Phase2Pipeline — só o classificador e exemplos.
    """
    state_cfg = config.get("state", config.get("phase2", {}))
    clf_cfg = state_cfg.get("classifier", {})
    state_ids = state_cfg.get("state_ids", ["unknown"])
    classifier = StateClassifier(
        state_ids=state_ids,
        k=clf_cfg.get("k", 3),
        dedup_min_similarity=clf_cfg.get("dedup_min_similarity"),
    )
    examples_path = clf_cfg.get("examples_path")
    if examples_path and (Path(examples_path) / "states.json").exists():
        classifier.load(Path(examples_path))
    return classifier
