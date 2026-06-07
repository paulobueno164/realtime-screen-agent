"""
Testes de latência e estabilidade em uso contínuo (checklist PROPOSTA sec. 15).
Roda o pipeline por um tempo configurável com métricas ativas e valida:
- Número mínimo de amostras (estabilidade do loop).
- Latência de embedding dentro de limite (opcional).
- Erros de execução zero ou dentro do limite.
Uso: pytest tests/test_latency_stability.py -v
      ou: python -m pytest tests/test_latency_stability.py --duration 15 -v
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    import pytest
except ImportError:
    pytest = None

# raiz do projeto
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config


def run_pipeline_for_test(
    duration_seconds: float = 12.0,
    config_path: str | None = None,
    min_samples: int = 5,
    max_embed_mean_ms: float = 5000.0,
    max_execution_errors: int = 0,
) -> dict:
    """
    Executa o pipeline com métricas ativas e retorna resultado para asserções.
    Garante phase6.metrics.enabled=True no config.
    """
    from run_phase3 import run_pipeline

    config = load_config(config_path)
    config.setdefault("phase6", {})
    config["phase6"].setdefault("metrics", {})
    config["phase6"]["metrics"]["enabled"] = True

    args = argparse.Namespace(
        duration=duration_seconds,
        config=config_path,
        verbose=False,
        execute=False,
    )
    result = run_pipeline(config, args)

    count = result["count"]
    metrics = result.get("metrics")
    assert count >= min_samples, f"Esperado >= {min_samples} amostras, obteve {count}"
    assert metrics is not None, "Métricas devem estar ativas (phase6.metrics.enabled)"

    if metrics.embed.count > 0 and metrics.embed.mean_ms > max_embed_mean_ms:
        raise AssertionError(
            f"Latência média do embed {metrics.embed.mean_ms:.1f}ms excede limite {max_embed_mean_ms}ms"
        )
    if metrics.execution_errors > max_execution_errors:
        raise AssertionError(
            f"Erros de execução {metrics.execution_errors} excedem limite {max_execution_errors}"
        )

    return result


def test_latency_stability_short_run() -> None:
    """Roda o pipeline por 12 s e valida amostras, latência e erros. Pular com: pytest -m 'not slow'."""
    result = run_pipeline_for_test(
        duration_seconds=12.0,
        config_path=None,
        min_samples=5,
        max_embed_mean_ms=5000.0,
        max_execution_errors=0,
    )
    assert result["count"] >= 5
    assert result["metrics"] is not None
    assert result["metrics"].samples_total == result["count"]


# Marca como slow quando pytest está disponível (pytest -m "not slow" para pular)
if pytest is not None:
    test_latency_stability_short_run = pytest.mark.slow(test_latency_stability_short_run)


def test_latency_stability_config_override() -> None:
    """Com --duration 2, verifica que run_pipeline retorna métricas coerentes (mock rápido)."""
    from run_phase3 import run_pipeline

    config = load_config(None)
    config.setdefault("phase6", {})["metrics"] = {"enabled": True}
    args = argparse.Namespace(duration=2.0, config=None, verbose=False, execute=False)
    result = run_pipeline(config, args)
    assert "count" in result and "metrics" in result
    # Em 2 s podemos ter 0 ou poucas amostras (sample_fps ~4)
    assert result["count"] >= 0
    if result["metrics"]:
        assert result["metrics"].samples_total == result["count"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Teste de latência e estabilidade (uso contínuo)")
    parser.add_argument("--duration", type=float, default=8, help="Segundos de execução")
    parser.add_argument("--min-samples", type=int, default=3, help="Mínimo de amostras para passar")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()
    result = run_pipeline_for_test(
        duration_seconds=args.duration,
        config_path=args.config,
        min_samples=args.min_samples,
        max_embed_mean_ms=5000.0,
        max_execution_errors=0,
    )
    print("Teste de latência/estabilidade concluído com sucesso.")
    print(f"  Amostras: {result['count']}  Mudou: {result['changed_count']}")
    if result.get("metrics"):
        m = result["metrics"]
        print(f"  Embed média: {m.embed.mean_ms:.1f}ms  Full cycle: {m.full_cycle.mean_ms:.1f}ms")
