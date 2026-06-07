"""
Pipeline Fase 1 + Fase 2 + Fase 3 + Fase 4 + Fase 5 + Fase 6: captura -> embedding -> mudança -> estado -> (OCR/UI) -> decisão -> ação.
Loop fechado: tela → estado → enriquecimento opcional → FSM/VLM → executor (pyautogui).
Fase 6: métricas (latência por estágio, taxa mudou, erros) e opcional pipeline assíncrono.
"""
from __future__ import annotations

import argparse
import logging
import queue
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import load_config
from src.phase1_pipeline import build_phase1_from_config, Phase1Output
from src.phase2_pipeline import build_phase2_from_config
from src.phase4_pipeline import build_phase4_from_config, Phase4Output
from src.phase5_pipeline import build_phase5_from_config
from src.decision_engine import build_decision_engine_from_config, EVENT_ENTER, EVENT_LEAVE
from src.executor import ActionExecutor
from src.phase6_metrics import PipelineMetrics

logger = logging.getLogger(__name__)


def _point_in_bbox(x: float, y: float, bbox: list, margin: float = 0) -> bool:
    """True se (x,y) está dentro do bbox [x_min, y_min, x_max, y_max] (com margem opcional)."""
    if len(bbox) < 4:
        return False
    x_min, y_min, x_max, y_max = bbox[0], bbox[1], bbox[2], bbox[3]
    return (x_min - margin <= x <= x_max + margin and y_min - margin <= y <= y_max + margin)


def _screen_to_capture(
    screen_x: float, screen_y: float,
    capture_w: int, capture_h: int,
    screen_w: int | None, screen_h: int | None,
) -> tuple[float, float]:
    """Converte coordenadas de tela (pyautogui) para espaço da captura (bboxes da Phase4)."""
    if screen_w is None or screen_h is None or (screen_w == capture_w and screen_h == capture_h):
        return screen_x, screen_y
    scale_x = capture_w / screen_w
    scale_y = capture_h / screen_h
    return screen_x * scale_x, screen_y * scale_y


def _validate_click_action(
    action,
    phase4_output: Phase4Output | None,
    margin_px: float,
    allow_when_no_elements: bool,
    capture_w: int,
    capture_h: int,
    screen_w: int | None,
    screen_h: int | None,
) -> bool:
    """
    Se validate_click_inside_ui: só permite CLICK se (x,y) estiver em algum elemento (em espaço captura).
    (x,y) da ação é em tela; converte para captura antes de comparar com bboxes.
    Se não houver ui_elements, retorna allow_when_no_elements.
    """
    if phase4_output is None or action.type != "CLICK":
        return True
    if action.x is None or action.y is None:
        return True
    if not phase4_output.ui_elements:
        return allow_when_no_elements
    cx, cy = _screen_to_capture(
        action.x, action.y, capture_w, capture_h, screen_w, screen_h,
    )
    for el in phase4_output.ui_elements:
        bbox = el.get("bbox")
        if bbox and _point_in_bbox(cx, cy, bbox, margin_px):
            return True
    logger.debug(
        "CLICK (tela %s,%s -> captura %.0f,%.0f) fora de qualquer elemento UI; ação ignorada",
        action.x, action.y, cx, cy,
    )
    return False


def run_pipeline(config: dict, args: argparse.Namespace) -> dict:
    """
    Executa o pipeline (Fases 1–6) com o config e args fornecidos.
    Retorna dict com count, changed_count e metrics (para testes de latência/estabilidade).
    """
    classify_only_on_change = config.get("state", {}).get("classify_only_on_change", False)
    phase3_cfg = config.get("phase3", {})
    executor_cfg = phase3_cfg.get("executor", {})
    dry_run = not args.execute and executor_cfg.get("dry_run", True)
    min_confidence_to_act = phase3_cfg.get("min_confidence_to_act")
    allowed_state_ids = phase3_cfg.get("allowed_state_ids")
    if allowed_state_ids is not None and not isinstance(allowed_state_ids, list):
        allowed_state_ids = [allowed_state_ids] if allowed_state_ids else None
    cooldown_seconds = phase3_cfg.get("cooldown_seconds", 0.0)
    emit_enter_on_first_state = phase3_cfg.get("emit_enter_on_first_state", False)

    phase4 = build_phase4_from_config(config)
    phase4_cfg = config.get("phase4", {})
    validate_click_inside_ui = phase4_cfg.get("validate_click_inside_ui", False)
    validate_click_margin_px = phase4_cfg.get("validate_click_margin_px", 5)
    allow_click_when_no_elements = phase4_cfg.get("allow_click_when_no_elements", True)
    capture_w = config.get("capture", {}).get("width", 1280)
    capture_h = config.get("capture", {}).get("height", 720)
    screen_w = phase4_cfg.get("screen_width")
    screen_h = phase4_cfg.get("screen_height")
    phase4_run_on_enter_only = phase4_cfg.get("run_on_enter_only", True)
    phase4_cooldown_seconds = phase4_cfg.get("cooldown_seconds", 2.0)

    phase5 = build_phase5_from_config(config)
    phase5_cfg = config.get("phase5", {})
    phase5_cooldown_seconds = phase5_cfg.get("cooldown_seconds", 10.0)
    phase5_cooldown_per_state = phase5_cfg.get("cooldown_per_state", False)

    print("Carregando modelo de embedding...")
    phase1 = build_phase1_from_config(config)
    if capture_w is None or capture_h is None:
        capture_w, capture_h = phase1.capture.width, phase1.capture.height
    phase2 = build_phase2_from_config(config)
    decision = build_decision_engine_from_config(config)
    executor = ActionExecutor(
        dry_run=dry_run,
        type_interval=executor_cfg.get("type_interval", 0.02),
        retry_count=executor_cfg.get("retry_count", 2),
        retry_delay_seconds=executor_cfg.get("retry_delay_seconds", 0.1),
    )
    print(phase1.extractor)
    print(f"Estados: {phase2.classifier.state_ids} (exemplos: {phase2.classifier.num_examples})")
    print(f"Fase 3: executor dry_run={executor.dry_run}  cooldown={cooldown_seconds}s  min_conf={min_confidence_to_act}  allowed={allowed_state_ids}")
    if phase4:
        print(
            f"Fase 4: OCR/UI ativo  run_on_enter_only={phase4_run_on_enter_only}  cooldown={phase4_cooldown_seconds}s  "
            f"validate_click={validate_click_inside_ui}  margin={validate_click_margin_px}px"
        )
    if phase5:
        print(f"Fase 5: VLM ativo  cooldown={phase5_cooldown_seconds}s  cooldown_per_state={phase5_cooldown_per_state}")

    phase6_cfg = config.get("phase6", {})
    metrics_cfg = phase6_cfg.get("metrics", {})
    metrics_enabled = metrics_cfg.get("enabled", False)
    metrics: PipelineMetrics | None = None
    if metrics_enabled:
        metrics = PipelineMetrics(
            summary_interval_seconds=metrics_cfg.get("summary_interval_seconds", 0),
            latency_window=500,
            report_percentiles=metrics_cfg.get("report_percentiles", False),
        )
        print("Fase 6: métricas ativas")
    if phase6_cfg.get("async_pipeline", False):
        print("Fase 6: pipeline assíncrono (thread captura/embed → fila → decisão/execução)")
    if (phase6_cfg.get("encoder_onnx_path") and
            (phase6_cfg.get("tensorrt") or {}).get("use_tensorrt_ep")):
        print("Fase 6.2: TensorRT EP ativo para encoder (FP16/INT8)")

    count = 0
    changed_count = 0
    last_state_id: str | None = None
    last_execute_time: float = 0.0
    first_state_emitted = False
    last_phase4_output: Phase4Output | None = None
    last_phase4_time: float = 0.0
    last_vlm_time: float = 0.0
    last_vlm_time_per_state: dict[str, float] = {}

    def _allowed_to_act(state_id: str, confidence: float) -> bool:
        if min_confidence_to_act is not None and confidence < min_confidence_to_act:
            return False
        if allowed_state_ids is not None and len(allowed_state_ids) > 0 and state_id not in allowed_state_ids:
            return False
        return True

    def _run_actions(actions: list) -> None:
        for action in actions:
            if not decision.should_execute(action):
                continue
            if validate_click_inside_ui and not _validate_click_action(
                action, last_phase4_output,
                margin_px=validate_click_margin_px,
                allow_when_no_elements=allow_click_when_no_elements,
                capture_w=capture_w, capture_h=capture_h,
                screen_w=screen_w, screen_h=screen_h,
            ):
                continue
            t0_exec = time.perf_counter()
            ok = executor.execute(action)
            if metrics:
                metrics.record_execution(ok, (time.perf_counter() - t0_exec) * 1000)

    def on_phase1_output(out: Phase1Output) -> None:
        nonlocal count, changed_count, last_state_id, last_execute_time, first_state_emitted, last_phase4_output, last_phase4_time, last_vlm_time, last_vlm_time_per_state
        if out.embedding is None:
            return
        t0_cycle = time.perf_counter()
        if metrics:
            metrics.record_phase1(out.capture_latency_ms, out.embed_latency_ms, out.changed)
        count += 1
        if out.changed:
            changed_count += 1
        run_clf = out.changed if classify_only_on_change else True
        t0_phase2 = time.perf_counter()
        phase2_out = phase2.process(out.timestamp, out.embedding, run_classifier=run_clf)
        if metrics:
            metrics.record_phase2((time.perf_counter() - t0_phase2) * 1000)

        if phase2_out is not None:
            state_id = phase2_out.state_id
            confidence = phase2_out.confidence
            now = time.perf_counter()

            if phase4:
                state_just_entered = (last_state_id is None or state_id != last_state_id)
                cooldown_elapsed = (now - last_phase4_time) >= phase4_cooldown_seconds
                should_enrich = (
                    (phase4_run_on_enter_only and state_just_entered) or not phase4_run_on_enter_only
                ) and cooldown_elapsed
                if should_enrich:
                    frame = phase1.capture.get_latest_frame()
                    if frame is not None:
                        t0_enrich = time.perf_counter()
                        last_phase4_output = phase4.enrich(state_id, frame.rgb, out.timestamp)
                        if metrics:
                            metrics.record_phase4_enrich((time.perf_counter() - t0_enrich) * 1000)
                        last_phase4_time = now
                    else:
                        last_phase4_output = None

            def _get_enter_actions():
                nonlocal last_vlm_time, last_vlm_time_per_state
                if phase5 and phase5.should_use_vlm(state_id, confidence):
                    last_vlm = last_vlm_time_per_state.get(state_id, 0.0) if phase5_cooldown_per_state else last_vlm_time
                    if (now - last_vlm) >= phase5_cooldown_seconds:
                        frame = phase1.capture.get_latest_frame()
                        if frame is not None:
                            t0_vlm = time.perf_counter()
                            vlm_actions = phase5.get_actions_from_vlm(
                                state_id, confidence, frame.rgb, last_phase4_output,
                            )
                            if metrics:
                                metrics.record_phase5_vlm((time.perf_counter() - t0_vlm) * 1000)
                            if vlm_actions:
                                if phase5_cooldown_per_state:
                                    last_vlm_time_per_state[state_id] = now
                                else:
                                    last_vlm_time = now
                                return vlm_actions
                return decision.get_actions(state_id, EVENT_ENTER)

            # Primeira vez que temos estado: opcionalmente disparar enter
            if last_state_id is None:
                last_state_id = state_id
                if emit_enter_on_first_state and not first_state_emitted:
                    first_state_emitted = True
                    if _allowed_to_act(state_id, confidence) and (cooldown_seconds <= 0 or (now - last_execute_time) >= cooldown_seconds):
                        actions_enter = _get_enter_actions()
                        if decision.should_execute_actions(actions_enter):
                            _run_actions(actions_enter)
                            last_execute_time = now
            else:
                if state_id != last_state_id:
                    if _allowed_to_act(state_id, confidence) and (cooldown_seconds <= 0 or (now - last_execute_time) >= cooldown_seconds):
                        actions_leave = decision.get_actions(last_state_id, EVENT_LEAVE)
                        if decision.should_execute_actions(actions_leave):
                            _run_actions(actions_leave)
                        actions_enter = _get_enter_actions()
                        if decision.should_execute_actions(actions_enter):
                            _run_actions(actions_enter)
                        last_execute_time = now
                    last_state_id = state_id
                else:
                    last_state_id = state_id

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
        if last_phase4_output is not None and args.verbose:
            if last_phase4_output.ocr_text:
                s = last_phase4_output.ocr_text
                extra += f"  |  ocr={repr(s[:50] + ('...' if len(s) > 50 else ''))}"
            if last_phase4_output.ui_elements:
                extra += f"  |  ui#={len(last_phase4_output.ui_elements)}"
        print(f"  [{count}] {status}  {lat}{extra}")
        if metrics:
            metrics.record_full_cycle((time.perf_counter() - t0_cycle) * 1000)
            metrics.maybe_log_periodic_summary()

    phase1.on_output = on_phase1_output
    async_pipeline = phase6_cfg.get("async_pipeline", False)
    running = True

    if async_pipeline:
        # Fase 6.4: pipeline assíncrono — thread produtora (phase1) e consumidor no main (phase2 → decisão → execução)
        queue_maxsize = phase6_cfg.get("queue_maxsize", 4)
        queue_put_timeout = phase6_cfg.get("queue_put_timeout_seconds", 0.5)
        output_queue: queue.Queue[Phase1Output | None] = queue.Queue(maxsize=queue_maxsize)
        queue_drops = [0]  # list para permitir mutação na closure

        def producer() -> None:
            phase1.start()
            try:
                while running:
                    out = phase1.tick()
                    if out is not None:
                        if queue_put_timeout > 0:
                            try:
                                output_queue.put(out, timeout=queue_put_timeout)
                            except queue.Full:
                                queue_drops[0] += 1
                                logger.debug("Fase 6: fila cheia, amostra descartada (total drops=%d)", queue_drops[0])
                        else:
                            try:
                                output_queue.put_nowait(out)
                            except queue.Full:
                                queue_drops[0] += 1
                                logger.debug("Fase 6: fila cheia, amostra descartada (total drops=%d)", queue_drops[0])
                    time.sleep(0.05)
            finally:
                phase1.stop()
                try:
                    output_queue.put_nowait(None)
                except queue.Full:
                    pass

        producer_thread = threading.Thread(target=producer, daemon=True)
        producer_thread.start()
        print("Pipeline Fase 1–6 (assíncrono) iniciado. Ctrl+C para encerrar.\n")
        try:
            deadline = (time.perf_counter() + args.duration) if args.duration > 0 else None
            while running:
                try:
                    out = output_queue.get(timeout=0.5)
                except queue.Empty:
                    if deadline and time.perf_counter() >= deadline:
                        break
                    continue
                if out is None:
                    break
                on_phase1_output(out)
                if deadline and time.perf_counter() >= deadline:
                    break
        except KeyboardInterrupt:
            pass
        finally:
            running = False
            producer_thread.join(timeout=2.0)
            if queue_drops[0] > 0:
                logger.info("Fase 6 assíncrono: %d amostras descartadas (fila cheia)", queue_drops[0])
    else:
        phase1.start()
        print("Pipeline Fase 1+2+3 iniciado. Ctrl+C para encerrar.\n")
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
    if metrics:
        logger.info("\n%s", metrics.get_summary())

    return {"count": count, "changed_count": changed_count, "metrics": metrics}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pipeline Fase 1+2+3: captura + estado + FSM + executor"
    )
    parser.add_argument("--duration", type=float, default=0, help="Segundos (0 = até Ctrl+C)")
    parser.add_argument("--config", type=str, default=None, help="YAML de configuração")
    parser.add_argument("--verbose", action="store_true", default=True)
    parser.add_argument("--no-verbose", action="store_false", dest="verbose")
    parser.add_argument("--execute", action="store_true", help="Executar ações (pyautogui); sem isso é dry_run")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s")

    config = load_config(args.config)
    run_pipeline(config, args)


if __name__ == "__main__":
    main()
