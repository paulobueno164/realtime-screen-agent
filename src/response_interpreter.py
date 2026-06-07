"""
Modelo especialista para interpretar a resposta bruta da VLM → ação estruturada (JSON).
Reduz erros quando a VLM de tela devolve texto ambíguo ("OK.", "Type.", linguagem natural).
Só texto: sem imagem; pode usar um LLM menor ou mais obediente a formato.
"""
from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)

INTERPRETER_PROMPT = """Convert the following robot response into exactly ONE computer action in JSON.
Valid actions: CLICK (need "x","y" numbers), TYPE (need "text"), KEY (need "key"), HOTKEY (need "keys" array), WAIT (need "seconds"), NOOP, DONE.
Output ONLY a single JSON object, nothing else. Examples:
{"action":"CLICK","x":100,"y":200}
{"action":"TYPE","text":"Chrome"}
{"action":"KEY","key":"enter"}
{"action":"DONE"}
If the message says nothing actionable or is unclear, output {"action":"NOOP"}.

Robot response:
"""


def interpret_via_ollama(
    raw_response: str,
    model_name: str,
    base_url: str = "http://localhost:11434",
    timeout_seconds: int = 30,
    goal: Optional[str] = None,
) -> str:
    """
    Envia a resposta bruta da VLM para um modelo Ollama (só texto) e retorna o texto gerado (esperado JSON).
    goal: opcional; não usado por padrão, pode ser incluído no prompt para contexto.
    """
    if not raw_response or not raw_response.strip():
        return '{"action":"NOOP"}'
    try:
        import requests
    except ImportError:
        logger.warning("requests não instalado; interpretação via Ollama ignorada.")
        return raw_response
    url = base_url.rstrip("/") + "/api/chat"
    prompt = INTERPRETER_PROMPT
    if goal:
        prompt = f"Current goal: {goal}\n\n" + prompt
    prompt += raw_response.strip()[:2000]
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "format": "json",  # Ollama: força saída JSON para interpretação estável
        "options": {"num_predict": 128},
    }
    try:
        r = requests.post(url, json=payload, timeout=timeout_seconds)
        r.raise_for_status()
        data = r.json()
        msg = data.get("message", {})
        out = (msg.get("content") or "").strip()
        return out or raw_response
    except Exception as e:
        logger.warning("Interpretador Ollama falhou: %s", e)
        return raw_response


def interpret_response(
    raw_response: str,
    goal: Optional[str] = None,
    backend: str = "ollama",
    ollama_model_name: Optional[str] = None,
    ollama_base_url: str = "http://localhost:11434",
    timeout_seconds: int = 30,
) -> str:
    """
    Interpreta a resposta bruta com um modelo especialista (text-only).
    Retorna o texto que deve ser parseado (idealmente JSON); em falha retorna raw_response.
    """
    if backend == "ollama" and ollama_model_name:
        return interpret_via_ollama(
            raw_response,
            model_name=ollama_model_name,
            base_url=ollama_base_url,
            timeout_seconds=timeout_seconds,
            goal=goal,
        )
    return raw_response
