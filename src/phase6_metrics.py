"""
Fase 6: Métricas do pipeline (latência por estágio, taxa de mudou, erros de execução).
Conforme PROPOSTA_PIPELINE_TELA_TEMPO_REAL.md sec. 11 Fase 6 (6.6).
"""
from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class StageSamples:
    """Amostras de latência de um estágio (últimas N para média e percentis)."""
    name: str
    max_samples: int = 500
    _latencies_ms: deque = field(default_factory=deque)

    def __post_init__(self) -> None:
        if self.max_samples > 0 and (not self._latencies_ms or self._latencies_ms.maxlen is None):
            self._latencies_ms = deque(maxlen=self.max_samples)

    def record(self, latency_ms: float) -> None:
        if latency_ms >= 0:
            self._latencies_ms.append(latency_ms)

    @property
    def count(self) -> int:
        return len(self._latencies_ms)

    @property
    def mean_ms(self) -> float:
        if not self._latencies_ms:
            return 0.0
        return sum(self._latencies_ms) / len(self._latencies_ms)

    def _percentile_ms(self, p: float) -> float:
        """p em 0..1 (ex.: 0.95 para p95)."""
        if not self._latencies_ms:
            return 0.0
        arr = sorted(self._latencies_ms)
        idx = min(int(len(arr) * p), len(arr) - 1)
        return arr[idx]

    def summary(self, include_percentiles: bool = False) -> str:
        n = self.count
        if n == 0:
            return f"{self.name}: (sem amostras)"
        line = f"{self.name}: n={n}  média={self.mean_ms:.1f}ms"
        if include_percentiles and n > 0:
            p95 = self._percentile_ms(0.95)
            max_ms = max(self._latencies_ms)
            line += f"  p95={p95:.1f}ms  max={max_ms:.1f}ms"
        return line


class PipelineMetrics:
    """
    Coleta latência por estágio, taxa de 'mudou' e erros de execução.
    Uso: criar uma instância; chamar record_* nos pontos do pipeline; ao final get_summary() ou log_summary().
    """

    def __init__(
        self,
        summary_interval_seconds: float = 0,
        latency_window: int = 500,
        report_percentiles: bool = False,
    ):
        self.summary_interval_seconds = summary_interval_seconds
        self._last_summary_time = 0.0
        self.report_percentiles = report_percentiles

        def make_stage(name: str) -> StageSamples:
            return StageSamples(name=name, max_samples=latency_window)

        self.capture = make_stage("capture")
        self.embed = make_stage("embed")
        self.aggregate_classify = make_stage("aggregate_classify")
        self.phase4_enrich = make_stage("phase4_enrich")
        self.phase5_vlm = make_stage("phase5_vlm")
        self.execution = make_stage("execution")
        self.full_cycle = make_stage("full_cycle")

        self.samples_total = 0
        self.mudou_count = 0
        self.execution_ok = 0
        self.execution_errors = 0

    def record_phase1(self, capture_latency_ms: float, embed_latency_ms: float, changed: bool) -> None:
        self.samples_total += 1
        if changed:
            self.mudou_count += 1
        if capture_latency_ms >= 0:
            self.capture.record(capture_latency_ms)
        if embed_latency_ms >= 0:
            self.embed.record(embed_latency_ms)

    def record_phase2(self, latency_ms: float) -> None:
        if latency_ms >= 0:
            self.aggregate_classify.record(latency_ms)

    def record_phase4_enrich(self, latency_ms: float) -> None:
        if latency_ms >= 0:
            self.phase4_enrich.record(latency_ms)

    def record_phase5_vlm(self, latency_ms: float) -> None:
        if latency_ms >= 0:
            self.phase5_vlm.record(latency_ms)

    def record_execution(self, success: bool, latency_ms: float = 0.0) -> None:
        if success:
            self.execution_ok += 1
        else:
            self.execution_errors += 1
        if latency_ms >= 0:
            self.execution.record(latency_ms)

    def record_full_cycle(self, latency_ms: float) -> None:
        if latency_ms >= 0:
            self.full_cycle.record(latency_ms)

    def mudou_rate(self) -> float:
        if self.samples_total == 0:
            return 0.0
        return self.mudou_count / self.samples_total

    def get_summary(self) -> str:
        p = self.report_percentiles
        lines = [
            "--- Métricas Fase 6 ---",
            f"Amostras: {self.samples_total}  Mudou: {self.mudou_count}  Taxa mudou: {self.mudou_rate():.2%}",
            self.capture.summary(include_percentiles=p),
            self.embed.summary(include_percentiles=p),
            self.aggregate_classify.summary(include_percentiles=p),
            self.phase4_enrich.summary(include_percentiles=p),
            self.phase5_vlm.summary(include_percentiles=p),
            self.execution.summary(include_percentiles=p),
            self.full_cycle.summary(include_percentiles=p),
            f"Execução: ok={self.execution_ok}  erros={self.execution_errors}",
        ]
        return "\n".join(lines)

    def log_summary(self) -> None:
        logger.info("\n%s", self.get_summary())

    def maybe_log_periodic_summary(self) -> None:
        if self.summary_interval_seconds <= 0:
            return
        now = time.perf_counter()
        if now - self._last_summary_time >= self.summary_interval_seconds:
            self._last_summary_time = now
            self.log_summary()
