"""
Modo agente (Fase 7): objetivo único → loop observar (tela) → VLM decide ação ou DONE → executar → repetir.
Usa VLM carregada conforme Fase 6.3 (config phase7.vlm). Parada: DONE, Ctrl+C ou max_steps.
Conforme PROPOSTA_PIPELINE_TELA_TEMPO_REAL.md (Fase 6.3, Fase 7).
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import load_config
from src.phase1_pipeline import build_phase1_from_config
from src.phase2_pipeline import build_agent_state_classifier_from_config
from src.executor import ActionExecutor
from src.agent_vlm import build_agent_vlm_from_config
from src.vlm_parser import parse_vlm_response
from src.response_interpreter import interpret_response as interpret_response_text
from src.actions import Action
from src.run_script_sandbox import run_script_sandbox

logger = logging.getLogger(__name__)

DEFAULT_AGENT_PROMPT = (
    "You control the computer. Goal: {goal}\n"
    "{initial_state}"
    "{history}"
    "{last_script_output}"
    "{anti_loop_note}"
    "Analyze the CURRENT screen and the HISTORY. Use history to: (1) avoid repeating the same action, (2) if an action failed, try a contingency (e.g. other coordinates, KEY/HOTKEY instead of CLICK, WAIT then retry, or click elsewhere). (3) Choose the next action that best fits the current frame state and moves the goal forward.\n"
    "Think: what do you see now? What was already tried? What is the single best next action? Output one short reasoning line (optional), then on the next line ONLY the action: CLICK x y | TYPE \"text\" | WAIT seconds | KEY key | HOTKEY k1 k2 | NOOP | DONE\n"
    "CLICK: the image you see is ONLY {vlm_width} pixels wide and {vlm_height} pixels tall. Give x in 0..{vlm_width}-1 and y in 0..{vlm_height}-1 (not full screen coordinates). Say DONE only when the goal is fully achieved.\n"
    "Output only one action per response. You may reply in either format:\n"
    "- One line: KEY win | TYPE \"Chrome\" | CLICK 200 300 | WAIT 2 | NOOP | DONE\n"
    "- Or JSON (preferred for exact coordinates): {\"action\":\"CLICK\",\"x\":100,\"y\":200} or {\"action\":\"TYPE\",\"text\":\"Chrome\"}. Do not output OK or the format description.\n"
    "Example: CLICK 120 450"
)


def _safe_format_prompt(
    template: str,
    goal: str,
    history_text: str,
    anti_loop_note: str = "",
    initial_state: str = "",
    last_script_output: str = "",
    vlm_width: int = 384,
    vlm_height: int = 216,
) -> str:
    """Substitui {goal}, {history}, {anti_loop_note}, {initial_state}, {last_script_output}, {vlm_width}, {vlm_height}."""
    return (
        template.replace("{goal}", goal)
        .replace("{history}", history_text)
        .replace("{anti_loop_note}", anti_loop_note or "")
        .replace("{initial_state}", initial_state or "")
        .replace("{last_script_output}", last_script_output or "")
        .replace("{vlm_width}", str(vlm_width))
        .replace("{vlm_height}", str(vlm_height))
    )


def _resize_to_vlm_space(rgb, vlm_w: int, vlm_h: int):
    """Redimensiona a captura para exatamente (vlm_w, vlm_h) para o modelo.
    Garante que o espaço de coordenadas do prompt (0..vlm_w-1, 0..vlm_h-1) seja o mesmo da imagem enviada."""
    from PIL import Image
    import numpy as np
    pil = Image.fromarray(rgb.astype(np.uint8))
    pil = pil.resize((vlm_w, vlm_h), Image.Resampling.LANCZOS)
    return np.array(pil)


def _capture_to_screen(
    capture_x: float,
    capture_y: float,
    cap_w: int,
    cap_h: int,
    screen_w: int | None,
    screen_h: int | None,
) -> tuple[int, int]:
    """Converte coordenadas do espaço da captura para coordenadas da tela (pyautogui)."""
    if screen_w is None or screen_h is None:
        try:
            import pyautogui
            screen_w, screen_h = pyautogui.size()
        except Exception:
            return int(capture_x), int(capture_y)
    if cap_w <= 0 or cap_h <= 0 or (screen_w == cap_w and screen_h == cap_h):
        return int(capture_x), int(capture_y)
    scale_x = screen_w / cap_w
    scale_y = screen_h / cap_h
    return int(capture_x * scale_x), int(capture_y * scale_y)


def _format_history(
    history: list[tuple[int, list[str], str | None, bool | None]],
    max_entries: int = 10,
    max_chars: int = 1200,
) -> str:
    """Formata últimas max_entries entradas (state_after, exec_ok opcionais); trunca por linha até max_chars."""
    if not history:
        return ""
    header = "Recent actions you took (use this to avoid repeating and to try alternatives if something failed):\n"
    step_lines: list[str] = []
    for entry in history[-max_entries:]:
        step = entry[0]
        descs = entry[1]
        state_after = entry[2] if len(entry) > 2 else None
        exec_ok = entry[3] if len(entry) > 3 else None
        line = f"  Step {step}: {'; '.join(descs)}"
        if exec_ok is False:
            line += " (failed — try a different action or coordinates)"
        elif exec_ok is True:
            line += " (ok)"
        if state_after:
            line += f". Screen after: {state_after}"
        line += "\n"
        step_lines.append(line)
    out = header + "".join(step_lines) + "\n"
    if max_chars > 0 and len(out) > max_chars:
        # Remove linhas de passo mais antigas (do início) até caber
        for j in range(1, len(step_lines) + 1):
            candidate = header + "".join(step_lines[j:]) + "\n"
            if len(candidate) <= max_chars:
                out = candidate
                break
        else:
            out = header + (step_lines[-1] if step_lines else "") + "...\n\n"
    return out


def _action_desc(a: Action) -> str:
    if a.type == "CLICK":
        return f"CLICK {a.x} {a.y}"
    if a.type == "TYPE":
        return f'TYPE "{a.text}"'
    if a.type == "WAIT":
        return f"WAIT {a.seconds}"
    if a.type == "KEY":
        return f"KEY {a.key}"
    if a.type == "HOTKEY":
        return f"HOTKEY {' '.join(a.keys or [])}"
    if a.type == "RUN_SCRIPT":
        code = (a.text or "")[:60]
        return f"RUN_SCRIPT ({len(a.text or '')} chars)" + (f": {code}..." if len(a.text or "") > 60 else "")
    return a.type


def _action_signature(actions: list, click_grid_size: int | None = None) -> str:
    """Assinatura da primeira ação (anti-loop Fase 9). CLICK pode usar região (grid). RUN_SCRIPT não conta."""
    if not actions or actions[0].type == "DONE" or actions[0].type == "RUN_SCRIPT":
        return ""
    a = actions[0]
    if a.type == "CLICK" and (a.x is not None or a.y is not None):
        x, y = a.x or 0, a.y or 0
        if click_grid_size and click_grid_size > 0:
            rx, ry = x // click_grid_size, y // click_grid_size
            return f"CLICK_region_{rx}_{ry}"
        return f"CLICK {x} {y}"
    if a.type == "TYPE":
        return f'TYPE "{a.text}"'
    if a.type == "WAIT":
        return f"WAIT {a.seconds}"
    if a.type == "KEY":
        return f"KEY {a.key}"
    if a.type == "HOTKEY":
        return f"HOTKEY {' '.join(a.keys or [])}"
    return a.type


def _check_gpu() -> str:
    """Retorna 'cuda' se GPU disponível, senão 'cpu'. Loga o dispositivo usado."""
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0) if torch.cuda.device_count() else "GPU"
            print(f"GPU: {name} (CUDA)")
            return "cuda"
    except Exception:
        pass
    print("GPU: não disponível, usando CPU")
    return "cpu"


def run_agent(config: dict, goal: str, max_steps: int, dry_run: bool) -> None:
    _check_gpu()
    phase7 = config.get("phase7", {})
    phase8 = config.get("phase8", {})
    phase9 = config.get("phase9", {})
    vlm_cfg = phase7.get("vlm", {})
    prompt_template = phase7.get("prompt_template") or DEFAULT_AGENT_PROMPT
    history_max_entries = phase7.get("history_max_entries", 10)
    history_max_chars = phase7.get("history_max_chars", 1200)
    post_action_delay = phase7.get("post_action_delay_seconds", 0.3)
    screen_w = phase7.get("screen_width")
    screen_h = phase7.get("screen_height")
    image_max_size = vlm_cfg.get("image_max_size")
    use_state_in_history = phase8.get("use_state_in_history", False)
    anti_loop_enabled = phase9.get("anti_loop_enabled", False)
    anti_loop_window = max(2, phase9.get("anti_loop_window", 3))
    anti_loop_action = phase9.get("anti_loop_action", "inject")
    anti_loop_click_grid_size = phase9.get("anti_loop_click_grid_size")  # None = pixel exato; 50 = região 50px
    confirm_before_execute = phase9.get("confirm_before_execute", False)
    metrics_enabled = phase7.get("metrics", {}).get("enabled", False)
    interp_cfg = phase7.get("interpret_response", {})
    interpret_enabled = interp_cfg.get("enabled", False)
    interpret_backend = interp_cfg.get("backend", "ollama")
    interpret_ollama_model = interp_cfg.get("ollama_model_name")
    interpret_ollama_url = interp_cfg.get("ollama_base_url", "http://localhost:11434")
    interpret_timeout = interp_cfg.get("timeout_seconds", 30)
    phase10 = config.get("phase10", {})
    run_script_enabled = phase10.get("enabled", False)
    run_script_timeout = phase10.get("timeout_seconds", 30.0)
    run_script_cwd = phase10.get("sandbox_dir")
    run_script_allow_network = phase10.get("allow_network", False)
    run_script_max_code = phase10.get("max_code_chars")
    run_script_max_stdout = phase10.get("max_stdout_chars", 2000)
    run_script_max_stderr = phase10.get("max_stderr_chars", 1000)

    print("Carregando captura (Fase 1)...")
    phase1 = build_phase1_from_config(config)
    state_classifier = None
    if use_state_in_history:
        print("Carregando classificador de estado (Fase 8, só classificador) para histórico...")
        state_classifier = build_agent_state_classifier_from_config(config)
    print("Carregando VLM do agente (Fase 6.3)...")
    agent_vlm = build_agent_vlm_from_config(config)
    if vlm_cfg.get("preload", False) and hasattr(agent_vlm, "preload"):
        print("Preload da VLM...")
        agent_vlm.preload()

    phase3 = config.get("phase3", {})
    exec_cfg = phase3.get("executor", {})
    executor = ActionExecutor(
        dry_run=dry_run,
        type_interval=exec_cfg.get("type_interval", 0.02),
        retry_count=exec_cfg.get("retry_count", 2),
        retry_delay_seconds=exec_cfg.get("retry_delay_seconds", 0.1),
    )
    print(f"Objetivo: {goal}")
    print(f"Max passos: {max_steps}  dry_run={executor.dry_run}")
    if executor.dry_run:
        print("Modo dry_run: ações NÃO são executadas (só simuladas). Use --execute para clicar/digitar de verdade.")
    if confirm_before_execute and not dry_run:
        print("Fase 9: confirmação antes de cada passo ativa.")
    if run_script_enabled:
        print("Fase 10: RUN_SCRIPT em sandbox ativo.")
    print("Iniciando captura. Ctrl+C para parar (FAILSAFE: mover mouse para canto).\n")

    phase1.start()
    history: list[tuple[int, list[str], str | None]] = []
    recent_signatures: list[str] = []
    step_metrics: list[tuple[float, float]] = []  # (vlm_ms, exec_ms) por passo
    last_script_output: str = ""  # Fase 10: stdout/stderr do último RUN_SCRIPT para o próximo prompt

    try:
        step = 0
        while step < max_steps:
            frame = phase1.capture.get_latest_frame()
            if frame is None:
                time.sleep(0.1)
                continue
            step += 1
            cap_w = frame.rgb.shape[1]
            cap_h = frame.rgb.shape[0]
            if image_max_size and max(cap_w, cap_h) > image_max_size:
                scale = image_max_size / max(cap_w, cap_h)
                vlm_w, vlm_h = int(cap_w * scale), int(cap_h * scale)
            else:
                vlm_w, vlm_h = cap_w, cap_h
            vlm_w, vlm_h = max(1, vlm_w), max(1, vlm_h)
            # IMPORTANTE: o modelo NÃO vê a tela inteira em 1920x1080; vê imagem redimensionada vlm_w x vlm_h
            if step == 1:
                print(f"  [debug] Captura {cap_w}x{cap_h} -> imagem enviada à VLM: {vlm_w}x{vlm_h} (modelo vê essa resolução, não a tela nativa)")

            # Estado após o passo anterior (Fase 8): frame atual = tela após últimas ações
            if state_classifier and history and use_state_in_history:
                try:
                    emb = phase1.extractor.encode(frame.rgb)
                    state_id, _, _ = state_classifier.predict(emb)
                    last = history[-1]
                    history[-1] = (last[0], last[1], state_id, last[3] if len(last) > 3 else None)
                except Exception as e:
                    logger.debug("Fase 8 estado após passo: %s", e)

            # Estado atual da tela no prompt (raciocínio depende do frame atual)
            initial_state_text = ""
            if state_classifier and use_state_in_history:
                if step == 1 and not history:
                    try:
                        emb = phase1.extractor.encode(frame.rgb)
                        state_id, _, _ = state_classifier.predict(emb)
                        initial_state_text = f"Current screen state: {state_id}.\n"
                    except Exception:
                        pass
                elif history and len(history[-1]) > 2:
                    initial_state_text = f"Current screen state: {history[-1][2]}.\n"

            history_text = _format_history(history, history_max_entries, history_max_chars)
            anti_loop_note = ""
            if anti_loop_enabled and len(recent_signatures) >= anti_loop_window:
                if len(set(recent_signatures[-anti_loop_window:])) == 1 and recent_signatures[-1]:
                    if anti_loop_action == "stop":
                        print(f"[{step}] Anti-loop: mesma ação repetida {anti_loop_window} vezes. Encerrando.")
                        break
                    anti_loop_note = "You already repeated this action; try another strategy or say DONE.\n"
            if history and step >= 2:
                last_desc = "; ".join(history[-1][1]) if history[-1][1] else "?"
                anti_loop_note += f"Last action you did: {last_desc}. Do NOT repeat it. Do the NEXT step (e.g. CLICK on an icon, TYPE in search box, HOTKEY, or different KEY).\n"
            prompt = _safe_format_prompt(
                prompt_template, goal, history_text, anti_loop_note, initial_state_text, last_script_output,
                vlm_width=vlm_w, vlm_height=vlm_h,
            )

            # Imagem exatamente vlm_w x vlm_h para coordenadas 100% alinhadas com o prompt
            vlm_image = _resize_to_vlm_space(frame.rgb, vlm_w, vlm_h)
            t0_vlm = time.perf_counter()
            print(f"[{step}] Chamando VLM... (pode levar 1–2 min no primeiro passo)")
            try:
                response = agent_vlm.run(prompt, vlm_image)
            except Exception as e:
                logger.warning("VLM falhou no passo %d: %s", step, e)
                response = "NOOP"
            vlm_ms = (time.perf_counter() - t0_vlm) * 1000
            print(f"[{step}] VLM respondeu em {vlm_ms/1000:.1f}s")

            if interpret_enabled and interpret_ollama_model and (response or "").strip():
                response = interpret_response_text(
                    response,
                    goal=goal,
                    backend=interpret_backend,
                    ollama_model_name=interpret_ollama_model,
                    ollama_base_url=interpret_ollama_url,
                    timeout_seconds=interpret_timeout,
                )
            actions = parse_vlm_response(response, goal=goal)
            done = any(a.type == "DONE" for a in actions)
            # Debug: log o que a VLM recebeu (histórico) e retornou (resposta bruta + ação parseada)
            try:
                _dbg = Path(__file__).resolve().parent / ".cursor" / "debug_agent.log"
                _dbg.parent.mkdir(parents=True, exist_ok=True)
                import json
                _rec = {
                    "step": step,
                    "history_tail": history_text[-500:] if len(history_text) > 500 else history_text,
                    "anti_loop_note": bool(anti_loop_note),
                    "raw_response": (response or "")[:600],
                    "parsed_types": [a.type for a in actions],
                    "parsed_first": _action_desc(actions[0]) if actions else None,
                }
                with open(_dbg, "a", encoding="utf-8") as _f:
                    _f.write(json.dumps(_rec, ensure_ascii=False) + "\n")
            except Exception:
                pass

            if done:
                print(f"[{step}] VLM respondeu DONE. Tarefa encerrada.")
                if metrics_enabled:
                    step_metrics.append((vlm_ms, 0.0))
                break

            if not actions:
                print(f"[{step}] Nenhuma ação reconhecida: {response[:80]}...")
                history.append((step, ["NOOP (parse vazio)"], None, None))
                continue

            # Fase 10: RUN_SCRIPT — executar em sandbox e repassar stdout/stderr ao próximo prompt
            if (
                run_script_enabled
                and actions
                and actions[0].type == "RUN_SCRIPT"
                and (actions[0].text or "").strip()
            ):
                code = (actions[0].text or "").strip()
                if run_script_max_code is not None and len(code) > run_script_max_code:
                    last_script_output = (
                        "Last RUN_SCRIPT: code rejected (max_code_chars=%s, got %s).\n\n"
                        % (run_script_max_code, len(code))
                    )
                    history.append((step, [_action_desc(actions[0])], "rejected (too long)", None))
                    print(f"[{step}] RUN_SCRIPT rejeitado (>{run_script_max_code} chars)")
                    continue
                if confirm_before_execute and not dry_run:
                    try:
                        ans = input(f"[{step}] Execute RUN_SCRIPT? [y/N] ").strip().lower()
                        if not ans.startswith("y"):
                            print("  Pulado.")
                            last_script_output = "Last RUN_SCRIPT: (skipped by user).\n\n"
                            if metrics_enabled:
                                step_metrics.append((vlm_ms, 0.0))
                            history.append((step, [_action_desc(actions[0])], None, None))
                            continue
                    except EOFError:
                        print("  EOF: pulado.")
                        last_script_output = "Last RUN_SCRIPT: (skipped, non-interactive).\n\n"
                        if metrics_enabled:
                            step_metrics.append((vlm_ms, 0.0))
                        history.append((step, [_action_desc(actions[0])], None, None))
                        continue
                if not dry_run:
                    t0_sandbox = time.perf_counter()
                    out, err, ok = run_script_sandbox(
                        code,
                        timeout_seconds=run_script_timeout,
                        cwd=run_script_cwd,
                        allow_network=run_script_allow_network,
                    )
                    sandbox_ms = (time.perf_counter() - t0_sandbox) * 1000
                    if metrics_enabled:
                        step_metrics.append((vlm_ms, sandbox_ms))
                    out_trim = out[:run_script_max_stdout] if run_script_max_stdout else out
                    err_trim = err[:run_script_max_stderr] if run_script_max_stderr else err
                    last_script_output = (
                        "Last RUN_SCRIPT output (success=%s):\nstdout: %s\nstderr: %s\n\n"
                        % (ok, out_trim, err_trim)
                    )
                    script_summary = "success; stdout %s chars" % len(out) if ok else "fail; stderr %s chars" % len(err)
                else:
                    if metrics_enabled:
                        step_metrics.append((vlm_ms, 0.0))
                    last_script_output = "(dry_run: RUN_SCRIPT not executed)\n"
                    script_summary = None
                history.append((step, [_action_desc(actions[0])], script_summary, None))
                print(f"[{step}] RUN_SCRIPT ({len(code)} chars)")
                if post_action_delay > 0:
                    time.sleep(post_action_delay)
                continue

            # Não foi RUN_SCRIPT: limpar último output de script para não repetir no prompt
            last_script_output = ""

            if anti_loop_enabled:
                sig = _action_signature(actions, anti_loop_click_grid_size)
                if sig:
                    recent_signatures.append(sig)
                    if len(recent_signatures) > anti_loop_window:
                        recent_signatures.pop(0)

            # Fase 9: confirmação antes de executar; EOF = não executar (modo não interativo)
            if confirm_before_execute and not dry_run:
                try:
                    ans = input(f"[{step}] Execute? [y/N] ").strip().lower()
                    if not ans.startswith("y"):
                        print("  Pulado.")
                        if metrics_enabled:
                            step_metrics.append((vlm_ms, 0.0))
                        history.append((step, [_action_desc(a) for a in actions if a.type != "DONE"], None, None))
                        continue
                except EOFError:
                    print("  EOF (não interativo): pulado.")
                    if metrics_enabled:
                        step_metrics.append((vlm_ms, 0.0))
                    history.append((step, [_action_desc(a) for a in actions if a.type != "DONE"], None, None))
                    continue

            t0_exec = time.perf_counter()
            step_exec_ok = True
            step_descs: list[str] = []
            for action in actions:
                if action.type == "DONE":
                    break
                act = action
                if action.type == "CLICK" and (action.x is not None or action.y is not None):
                    vx, vy = action.x or 0, action.y or 0
                    # Sempre interpretar no espaço da imagem VLM (vlm_w x vlm_h): clamp e escalar para captura/tela
                    vx = max(0, min(int(round(vx)), vlm_w - 1))
                    vy = max(0, min(int(round(vy)), vlm_h - 1))
                    cx = int(round(vx * cap_w / vlm_w))
                    cy = int(round(vy * cap_h / vlm_h))
                    cx = max(0, min(cx, cap_w - 1))
                    cy = max(0, min(cy, cap_h - 1))
                    sx, sy = _capture_to_screen(cx, cy, cap_w, cap_h, screen_w, screen_h)
                    logger.debug("CLICK VLM(%s,%s) img=%sx%s cap=%sx%s -> tela (%s,%s)", vx, vy, vlm_w, vlm_h, cap_w, cap_h, sx, sy)
                    # Log da cadeia completa para descobrir se o erro é do modelo ou da nossa lógica (NDJSON)
                    _screen_w, _screen_h = screen_w, screen_h
                    if _screen_w is None or _screen_h is None:
                        try:
                            import pyautogui as _pa
                            _screen_w, _screen_h = _pa.size()
                        except Exception:
                            _screen_w, _screen_h = cap_w, cap_h
                    try:
                        _log_path = Path(__file__).resolve().parent / ".cursor" / "debug.log"
                        _log_path.parent.mkdir(parents=True, exist_ok=True)
                        import json
                        _rec = {
                            "message": "click_chain",
                            "timestamp": time.time(),
                            "hypothesisId": "coord_chain",
                            "data": {
                                "cap_w": cap_w, "cap_h": cap_h,
                                "vlm_w": vlm_w, "vlm_h": vlm_h,
                                "model_x": action.x, "model_y": action.y,
                                "clamp_vx": vx, "clamp_vy": vy,
                                "cx": cx, "cy": cy,
                                "screen_w": _screen_w, "screen_h": _screen_h,
                                "sx": sx, "sy": sy,
                                "formula_ok": (cx == int(round(vx * cap_w / vlm_w)) and cy == int(round(vy * cap_h / vlm_h))),
                            },
                        }
                        with open(_log_path, "a", encoding="utf-8") as _f:
                            _f.write(json.dumps(_rec, ensure_ascii=False) + "\n")
                    except Exception:
                        pass
                    print(f"  (imagem VLM: {vlm_w}x{vlm_h} px | modelo apontou ({action.x},{action.y}) -> clamp ({vx},{vy}) | clicar no PIXEL da tela: ({sx},{sy}))")
                    act = Action(type="CLICK", x=sx, y=sy, text=action.text, seconds=action.seconds, key=action.key, keys=action.keys, extra=action.extra)
                ok = executor.execute(act)
                step_descs.append(_action_desc(act))
                if not ok and not executor.dry_run:
                    step_exec_ok = False
                    logger.warning("Execução falhou: %s", _action_desc(act))
            exec_ms = (time.perf_counter() - t0_exec) * 1000
            if metrics_enabled:
                step_metrics.append((vlm_ms, exec_ms))
            history.append((step, step_descs, None, step_exec_ok))

            if post_action_delay > 0:
                time.sleep(post_action_delay)

            print(f"[{step}] {'; '.join(step_descs)}")
    except KeyboardInterrupt:
        print("\nInterrompido pelo usuário (Ctrl+C).")
    finally:
        phase1.stop()

    if metrics_enabled and step_metrics:
        n = len(step_metrics)
        vlm_times = [m[0] for m in step_metrics]
        exec_times = [m[1] for m in step_metrics if m[1] > 0]
        avg_vlm = sum(vlm_times) / n
        avg_exec = sum(exec_times) / len(exec_times) if exec_times else 0
        print(f"\nMétricas ({n} passos): VLM médio={avg_vlm:.0f}ms  Exec médio={avg_exec:.0f}ms")
    print("Agente encerrado.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Modo agente (Fase 7): objetivo único → VLM decide ações até DONE ou max_steps"
    )
    parser.add_argument("--goal", "-g", type=str, default=None, help="Objetivo (ex.: abrir Chrome e pesquisar X)")
    parser.add_argument("--config", type=str, default=None, help="YAML de configuração")
    parser.add_argument("--max-steps", type=int, default=None, help="Limite de passos (default: config phase7.max_steps)")
    parser.add_argument("--execute", action="store_true", help="Executar ações (pyautogui); sem isso é dry_run")
    parser.add_argument("--verbose", action="store_true", default=True)
    parser.add_argument("--no-verbose", action="store_false", dest="verbose")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s")

    config = load_config(args.config)
    phase7 = config.get("phase7", {})
    goal = args.goal or phase7.get("goal_from_config")
    if not goal or not goal.strip():
        print("Erro: informe --goal \"...\" ou defina phase7.goal_from_config no YAML.")
        sys.exit(1)
    max_steps = args.max_steps if args.max_steps is not None else phase7.get("max_steps", 200)
    dry_run = not args.execute
    if not dry_run:
        try:
            import pyautogui  # noqa: F401
        except ImportError:
            print("Erro: --execute exige pyautogui. Instale com: pip install pyautogui")
            sys.exit(1)

    run_agent(config, goal.strip(), max_steps, dry_run)


if __name__ == "__main__":
    main()
