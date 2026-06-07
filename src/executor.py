"""
Executor de ações: CLICK, TYPE, WAIT, KEY, HOTKEY via pyautogui (desktop).
Conforme PROPOSTA_PIPELINE_TELA_TEMPO_REAL.md (10, Fase 3.4).
Refinado: validação CLICK, FAILSAFE, logging, retry, interval configurável.
"""
from __future__ import annotations

import logging
import time
from typing import Optional

from .actions import Action

logger = logging.getLogger(__name__)


class ActionExecutor:
    """
    Executa Action com pyautogui.
    dry_run=True: apenas loga, não executa (segurança).
    FAILSAFE: mover mouse para canto da tela aborta (pyautogui padrão).
    """

    def __init__(
        self,
        dry_run: bool = True,
        type_interval: float = 0.02,
        retry_count: int = 2,
        retry_delay_seconds: float = 0.1,
    ):
        self.dry_run = dry_run
        self.type_interval = type_interval
        self.retry_count = max(0, retry_count)
        self.retry_delay_seconds = retry_delay_seconds
        self._pyautogui = None

    def _get_pyautogui(self):
        if self._pyautogui is None:
            try:
                import pyautogui
                self._pyautogui = pyautogui
                # FAILSAFE: mover mouse para canto da tela aborta (segurança)
                self._pyautogui.FAILSAFE = True
            except ImportError:
                raise ImportError("Instale pyautogui: pip install pyautogui")
        return self._pyautogui

    def execute(self, action: Action) -> bool:
        """
        Executa a ação. Retorna True se executou (ou se dry_run).
        NOOP sempre retorna True.
        CLICK com x ou y ausentes não executa e retorna False.
        """
        if action.type == "NOOP" or action.type == "DONE" or action.type == "RUN_SCRIPT":
            return True
        if self.dry_run:
            logger.info("dry_run %s %s", action.type, action.to_dict())
            return True
        interval = (action.extra or {}).get("interval")
        if interval is None:
            interval = self.type_interval
        last_error = None
        for attempt in range(self.retry_count + 1):
            try:
                if action.type == "CLICK":
                    if action.x is None or action.y is None:
                        logger.error("CLICK requer x e y; recebido x=%s y=%s", action.x, action.y)
                        return False
                    self._get_pyautogui().click(action.x, action.y)
                elif action.type == "TYPE":
                    text = action.text or ""
                    self._get_pyautogui().write(text, interval=interval)
                elif action.type == "WAIT":
                    sec = action.seconds if action.seconds is not None else 0
                    if sec > 0:
                        time.sleep(sec)
                elif action.type == "KEY":
                    key = action.key or action.text or ""
                    if key:
                        self._get_pyautogui().press(key)
                    else:
                        logger.warning("KEY sem key/text definido")
                elif action.type == "HOTKEY":
                    keys = action.keys or []
                    if keys:
                        self._get_pyautogui().hotkey(*keys)
                    else:
                        logger.warning("HOTKEY sem keys definido")
                else:
                    logger.warning("Tipo de ação desconhecido: %s", action.type)
                    return False
                return True
            except Exception as e:
                last_error = e
                logger.warning("executor tentativa %s/%s %s: %s", attempt + 1, self.retry_count + 1, action.type, e)
                if attempt < self.retry_count:
                    time.sleep(self.retry_delay_seconds)
        logger.error("executor falhou %s: %s", action.type, last_error)
        return False
