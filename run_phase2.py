"""
Pipeline Fase 1 + Fase 2: captura -> embedding -> detecção de mudança -> estado.
Uso padrão: python run_phase2.py  (duration=0, verbose=True)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import load_config
from src.phase1_pipeline import build_phase1_from_config, Phase1Output
from src.phase2_pipeline import build_phase2_from_config, Phase2Output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pipeline Fase 1+2: captura + embedding + mudança + estado (state_id)"
    )
    parser.add_argument("--duration", type=float, default=0, help="Segundos (0 = até Ctrl+C)")
    parser.add_argument("--config", type=str, default=None, help="YAML de configuração")
    parser.add_argument("--verbose", action="store_true", default=True, help="Métricas Fase 1 + estado")
    parser.add_argument("--no-verbose", action="store_false", dest="verbose")
    args = parser.parse_args()

    config = load_config(args.config)
    classify_only_on_change = config.get("state", {}).get("classify_only_on_change", False)
    print("Carregando modelo de embedding...")
    phase1 = build_phase1_from_config(config)
    phase2 = build_phase2_from_config(config)
    print(phase1.extractor)
    print(f"Estados: {phase2.classifier.state_ids} (exemplos: {phase2.classifier.num_examples})")

    count = 0
    changed_count = 0

    def on_phase1_output(out: Phase1Output) -> None:
        nonlocal count, changed_count
        if out.embedding is None:
            return
        count += 1
        if out.changed:
            changed_count += 1
        run_clf = out.changed if classify_only_on_change else True
        phase2_out = phase2.process(out.timestamp, out.embedding, run_classifier=run_clf)
        status = "mudou" if out.changed else "não mudou"
        lat = f"embed={out.embed_latency_ms:.0f}ms"
        extra = ""
        if args.verbose:
            if out.similarity is not None:
                extra += f"  sim={out.similarity:.4f}"
            if out.pixel_diff is not None:
                extra += f"  pd={out.pixel_diff:.2f}"
        if phase2_out is not None:
            extra += f"  |  estado={phase2_out.state_id}  conf={phase2_out.confidence:.3f}  margem={phase2_out.margin:.3f}"
        print(f"  [{count}] {status}  {lat}{extra}")

    phase1.on_output = on_phase1_output
    phase1.start()
    print("Pipeline Fase 1+2 iniciado. Ctrl+C para encerrar.\n")

    try:
        if args.duration <= 0:
            while True:
                phase1.tick()
                time.sleep(0.05)
        else:
            deadline = time.perf_counter() + args.duration
            while time.perf_counter() < deadline:
                phase1.tick()
                time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        phase1.stop()

    print(f"\nResumo: {changed_count} mudanças em {count} amostras.")


if __name__ == "__main__":
    main()
