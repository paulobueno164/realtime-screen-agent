"""
Script para executar o pipeline da Fase 1.
Captura tela -> embedding -> detecção de mudança; imprime "mudou" / "não mudou" e latência.
Use: python run_phase1.py [--duration 30] [--config config/default.yaml]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Garantir que src está no path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import load_config
from src.phase1_pipeline import build_phase1_from_config, Phase1Output


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline Fase 1: captura + embedding + detecção de mudança")
    parser.add_argument("--duration", type=float, default=0, help="Segundos para rodar (0 = indefinido até Ctrl+C)")
    parser.add_argument("--config", type=str, default=None, help="Caminho para YAML de configuração")
    parser.add_argument("--verbose", action="store_true", default=True, help="Mostrar similarity e pixel_diff (padrão: on)")
    parser.add_argument("--no-verbose", action="store_false", dest="verbose", help="Desativar métricas verbose")
    args = parser.parse_args()

    config = load_config(args.config)
    print("Carregando modelo de embedding (pode baixar na primeira execução)...")
    pipeline = build_phase1_from_config(config)
    print(pipeline.extractor)

    count = 0
    changed_count = 0

    def on_out(out: Phase1Output) -> None:
        nonlocal count, changed_count
        count += 1
        if out.changed:
            changed_count += 1
        status = "mudou" if out.changed else "não mudou"
        lat = f"embed={out.embed_latency_ms:.0f}ms"
        extra = ""
        if args.verbose and (out.similarity is not None or out.pixel_diff is not None):
            parts = []
            if out.similarity is not None:
                parts.append(f"sim={out.similarity:.4f}")
            if out.pixel_diff is not None:
                parts.append(f"pd={out.pixel_diff:.2f}")
            extra = "  " + "  ".join(parts)
        print(f"  [{count}] {status}  {lat}{extra}")

    pipeline.on_output = on_out
    pipeline.start()
    print("Pipeline iniciado. Movimente a tela para ver 'mudou'. Ctrl+C para encerrar.\n")

    try:
        if args.duration <= 0:
            while True:
                pipeline.tick()
                time.sleep(0.05)
        else:
            deadline = time.perf_counter() + args.duration
            while time.perf_counter() < deadline:
                pipeline.tick()
                time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()

    print(f"\nResumo: {changed_count} mudanças em {count} amostras.")


if __name__ == "__main__":
    main()
