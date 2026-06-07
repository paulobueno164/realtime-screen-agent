"""
Parser de resposta do VLM (Fase 5): texto → List[Action].

Estratégia: o modelo entende e decide; nós só convertemos a saída em Action.
1) Se a resposta for JSON (ex.: {"action":"CLICK","x":100,"y":200}), usamos direto — decisão estruturada.
2) Senão, interpretamos texto livre (regex/fallbacks) — fallback quando o modelo não emite JSON.
Conforme PROPOSTA_PIPELINE_TELA_TEMPO_REAL.md (5.4).
"""
from __future__ import annotations

import json
import logging
import re
from typing import List

from .actions import Action, noop

logger = logging.getLogger(__name__)


def _hotkey_keys(s: str) -> List[str]:
    """Normaliza HOTKEY: 'ctrl+c' ou 'ctrl c' -> ['ctrl', 'c']."""
    parts = re.split(r"[\s+]+", s.strip())
    out = []
    for p in parts:
        out.extend(p.split("+"))
    return [x for x in out if x]


def _type_text(s: str) -> str:
    """Remove aspas opcionais em volta do texto TYPE."""
    s = s.strip()
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1].strip()
    return s


# DONE: agente encerrou a tarefa (Fase 7); retornar ação especial para o loop parar
def _done_action() -> Action:
    return Action(type="DONE")


# RUN_SCRIPT (Fase 10): extrai bloco de código só se RUN_SCRIPT for início de linha (evita "Do not RUN_SCRIPT")
def _extract_run_script_code(text: str) -> str | None:
    import re
    text = text.strip()
    lines = text.split("\n")
    # Exige que alguma linha comece com RUN_SCRIPT (primeira palavra da linha)
    run_script_line_idx = None
    for i, line in enumerate(lines):
        stripped = line.strip().upper()
        if stripped == "RUN_SCRIPT" or stripped.startswith("RUN_SCRIPT "):
            run_script_line_idx = i
            break
    if run_script_line_idx is None:
        return None
    # Código entre ``` (opcional linguagem) e ``` após essa linha
    rest_after = "\n".join(lines[run_script_line_idx:])
    m = re.search(r"```(?:\w+)?\s*\n(.*?)```", rest_after, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    # Sem backticks: resto da resposta após a linha RUN_SCRIPT
    rest = "\n".join(lines[run_script_line_idx + 1 :]).strip()
    return rest if rest else None


# Padrões: uma ação por linha (case-insensitive); CLICK aceita decimais; DONE = parada do agente
_PATTERNS = [
    (r"CLICK\s+([\d.]+)\s+([\d.]+)", lambda m: Action(type="CLICK", x=int(float(m.group(1))), y=int(float(m.group(2))))),
    (r"TYPE\s*:\s*(.+)", lambda m: Action(type="TYPE", text=_type_text(m.group(1)))),  # "Type: \"Chrome\"" ou "Type: Chrome"
    (r"TYPE\s+(.+)", lambda m: Action(type="TYPE", text=_type_text(m.group(1)))),
    (r"WAIT\s+([\d.]+)", lambda m: Action(type="WAIT", seconds=float(m.group(1)))),
    (r"KEY\s+(\S+)", lambda m: Action(type="KEY", key=m.group(1))),
    (r"HOTKEY\s+(.+)", lambda m: Action(type="HOTKEY", keys=_hotkey_keys(m.group(1)))),
    (r"NOOP", lambda m: noop()),
    (r"DONE", lambda m: _done_action()),
]


def _try_parse_json_action(text: str) -> Action | None:
    """Se a resposta for um JSON de ação (decisão estruturada do modelo), retorna a Action; senão None."""
    raw = text.strip()
    # Bloco ```json ... ``` ou linha que parece um único objeto JSON
    m = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", raw)
    if not m:
        m = re.search(r"(\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\})", raw)
    if not m:
        if raw.startswith("{") and raw.endswith("}"):
            m = re.match(r"^(\{[\s\S]*\})$", raw)
    if not m:
        return None
    try:
        obj = json.loads(m.group(1))
        action_type = (obj.get("action") or obj.get("type") or "").strip().upper()
        if not action_type or action_type not in ("CLICK", "TYPE", "WAIT", "KEY", "HOTKEY", "NOOP", "DONE"):
            return None
        d = {"type": action_type}
        if action_type == "CLICK":
            if "x" in obj and "y" in obj:
                d["x"], d["y"] = int(float(obj["x"])), int(float(obj["y"]))
        elif action_type == "TYPE":
            if "text" in obj:
                d["text"] = str(obj["text"]).strip()
        elif action_type == "WAIT":
            if "seconds" in obj:
                d["seconds"] = float(obj["seconds"])
        elif action_type == "KEY":
            if "key" in obj:
                d["key"] = str(obj["key"]).strip()
        elif action_type == "HOTKEY":
            if "keys" in obj:
                d["keys"] = obj["keys"] if isinstance(obj["keys"], list) else [str(obj["keys"])]
        return Action.from_dict(d)
    except (json.JSONDecodeError, ValueError, TypeError):
        return None


def parse_vlm_response(text: str, goal: str | None = None) -> List[Action]:
    """
    Converte texto de resposta do VLM em lista de Action.
    Primeiro tenta JSON (modelo emite decisão estruturada); depois texto livre (regex/fallbacks).
    goal: opcional; usado no fallback semântico para interpretar palavra solta.
    """
    if not text or not text.strip():
        return []
    # 1) Decisão estruturada: modelo respondeu em JSON
    json_action = _try_parse_json_action(text)
    if json_action is not None:
        return [json_action]
    # Fase 10: RUN_SCRIPT tem prioridade se presente (resposta = código para sandbox)
    code = _extract_run_script_code(text)
    if code is not None and code.strip():
        return [Action(type="RUN_SCRIPT", text=code)]
    actions = []
    for line in text.strip().split("\n"):
        line = line.strip()
        if not line:
            continue
        for pattern, builder in _PATTERNS:
            m = re.match(pattern, line, re.IGNORECASE)
            if m:
                try:
                    a = builder(m)
                    if a.type == "TYPE" and a.text:
                        if "→" in a.text or len(a.text) > 80:
                            break  # eco do prompt/few-shot; não usar
                    actions.append(a)
                except (ValueError, IndexError):
                    pass
                break
    # Prefer last concrete action when model outputs multiple lines (reasoning first, action last)
    if actions and any(a.type != "NOOP" for a in actions):
        last_concrete = next((a for a in reversed(actions) if a.type != "NOOP"), None)
        if last_concrete:
            actions = [last_concrete]
    # Se só temos NOOP e o texto é longo, tentar extrair CLICK x y de qualquer lugar da resposta
    if actions and all(a.type == "NOOP" for a in actions) and len(text) > 80:
        click_fallback = re.search(r"CLICK\s+([\d.]+)\s+([\d.]+)", text, re.IGNORECASE)
        if click_fallback:
            try:
                actions = [Action(type="CLICK", x=int(float(click_fallback.group(1))), y=int(float(click_fallback.group(2))))]
            except (ValueError, IndexError):
                pass
    if not actions and text.strip():
        # Fallback semântico: resposta curta (ex.: "CHROME.") → TYPE para busca/abrir app
        raw = text.strip()
        if 2 <= len(raw) <= 40 and re.match(r"^[\w\u00c0-\u024f.]+$", raw, re.IGNORECASE):
            word = raw.rstrip(".").strip()
            if word and word.upper() in ("OK", "TYPE"):
                return [noop()]  # "OK." / "Type." sem conteúdo útil
            if word and word.upper() not in ("DONE", "NOOP", "NO", "CHECK", "YES", "CANCEL"):
                normalized = word.capitalize() if word.isupper() or word.islower() else word
                # Se goal foi passado, só aceitar se a palavra fizer sentido no contexto (ex.: goal "chrome" e resposta "CHROME")
                if goal:
                    goal_lower = goal.lower()
                    word_lower = normalized.lower()
                    if word_lower not in goal_lower and not any(w in goal_lower for w in word_lower.split()):
                        pass  # palavra não relacionada ao goal; não aplicar fallback para evitar TYPE errado
                    else:
                        return [Action(type="TYPE", text=normalized)]
                else:
                    return [Action(type="TYPE", text=normalized)]
        # Fallback: resposta longa sem ações — procurar CLICK x y em qualquer lugar do texto
        if len(text) > 80:
            click_fallback = re.search(r"CLICK\s+([\d.]+)\s+([\d.]+)", text, re.IGNORECASE)
            if click_fallback:
                try:
                    return [Action(type="CLICK", x=int(float(click_fallback.group(1))), y=int(float(click_fallback.group(2))))]
                except (ValueError, IndexError):
                    pass
        # Resposta curta tipo instrução genérica ("Run command.", "Do it.") → NOOP para não travar
        raw = text.strip()
        if len(raw) <= 60 and re.match(r"^[A-Za-z].*\.$", raw) and not re.search(r"\d", raw):
            return [noop()]
        logger.warning("VLM respondeu mas nenhuma ação reconhecida: %r", raw[:200])
    return actions
