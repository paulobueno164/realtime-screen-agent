"""
Coleta exemplos (embedding + state_id) para o classificador de estado (Fase 2).
Comandos: 1-5 = gravar estado; l = listar por estado; d = remover último; b = balanceamento; q = sair.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import load_config
from src.phase1_pipeline import build_phase1_from_config, Phase1Output
from src.state_classifier import StateClassifier

KEY_TO_INDEX = {"1": 1, "2": 2, "3": 3, "4": 4, "5": 5}
pending_keys = []
lock = threading.Lock()


def input_thread() -> None:
    while True:
        try:
            line = input().strip().lower()
            with lock:
                pending_keys.append(line)
        except (EOFError, KeyboardInterrupt):
            break


def main() -> None:
    config = load_config()
    state_cfg = config.get("state", {})
    state_ids = state_cfg.get("state_ids", ["unknown", "desktop", "browser", "menu"])
    clf_cfg = state_cfg.get("classifier", {})
    out_dir = Path("data/state_examples")
    out_dir.mkdir(parents=True, exist_ok=True)

    classifier = StateClassifier(
        state_ids=state_ids,
        k=clf_cfg.get("k", 3),
        dedup_min_similarity=clf_cfg.get("dedup_min_similarity"),
    )
    if (out_dir / "states.json").exists():
        classifier.load(out_dir)
        state_ids = classifier.state_ids
        print(f"Carregados {classifier.num_examples} exemplos existentes.")

    print("Carregando modelo...")
    phase1 = build_phase1_from_config(config)
    last_embedding_ref = [None]

    def on_out(out: Phase1Output) -> None:
        if out.embedding is not None:
            last_embedding_ref[0] = out.embedding.copy()

    phase1.on_output = on_out
    phase1.start()
    print(f"\nEstados: {state_ids}")
    print("Comandos: 1-5 = gravar estado 1-5 | l = listar | d = remover último | b = balanceamento | q = sair\n")
    t = threading.Thread(target=input_thread, daemon=True)
    t.start()

    try:
        while True:
            phase1.tick()
            with lock:
                keys = list(pending_keys)
                pending_keys.clear()
            for line in keys:
                if line == "q":
                    phase1.stop()
                    print("Encerrado.")
                    return
                if line == "l":
                    counts = classifier.counts_by_state()
                    for sid, n in sorted(counts.items(), key=lambda x: -x[1]):
                        print(f"  {sid}: {n}")
                    print(f"  Total: {classifier.num_examples}")
                    continue
                if line == "d":
                    if classifier.remove_last_example():
                        classifier.save(out_dir)
                        print(f"  Último exemplo removido (restam {classifier.num_examples})")
                    else:
                        print("  Nenhum exemplo para remover.")
                    continue
                if line == "b":
                    counts = classifier.counts_by_state()
                    total = classifier.num_examples
                    if not total:
                        print("  Nenhum exemplo.")
                        continue
                    for sid, n in sorted(counts.items(), key=lambda x: -x[1]):
                        pct = 100 * n / total
                        print(f"  {sid}: {n} ({pct:.0f}%)")
                    print(f"  Total: {total}")
                    continue
                idx = KEY_TO_INDEX.get(line)
                if idx is not None and idx < len(state_ids) and last_embedding_ref[0] is not None:
                    state_id = state_ids[idx]
                    added = classifier.add_example(last_embedding_ref[0], state_id)
                    if added:
                        classifier.save(out_dir)
                        print(f"  Gravado: {state_id} (total {classifier.num_examples} exemplos)")
                    else:
                        print(f"  Ignorado (dedup): muito similar a exemplo existente de {state_id}")
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        phase1.stop()
    print("Encerrado.")


if __name__ == "__main__":
    main()
