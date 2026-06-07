"""
Pipeline Fase 5: VLM para planejamento/fallback (estado ambíguo ou precisa_planejamento).
Integra com FSM: quando ativar, VLM recebe imagem + contexto e retorna ações.
Conforme PROPOSTA_PIPELINE_TELA_TEMPO_REAL.md (Fase 5).
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import List, Optional

import numpy as np

from .actions import Action
from .phase4_pipeline import Phase4Output
from .vlm import VLMPlanner
from .vlm_parser import parse_vlm_response

logger = logging.getLogger(__name__)

DEFAULT_PROMPT_TEMPLATE = (
    "Estado atual da tela: {state_id}. "
    "Confiança do classificador: {confidence:.2f}. "
    "{extra}"
    "Com base nesta imagem da tela, responda com UMA linha contendo exatamente uma ação no formato: "
    "CLICK x y | TYPE texto | WAIT segundos | KEY tecla | HOTKEY tecla1 tecla2 | NOOP. "
    "Exemplo: CLICK 100 200 ou NOOP."
)


class Phase5Planner:
    """
    Aciona VLM quando confiança < threshold ou state_id está em need_planning_states.
    Retorna ações parseadas e validadas (allowlist, clamp CLICK); senão o caller usa FSM.
    """

    def __init__(
        self,
        vlm: VLMPlanner,
        confidence_threshold: float = 0.5,
        need_planning_states: Optional[List[str]] = None,
        prompt_template: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
        validate_actions: bool = True,
        allowed_action_types: Optional[List[str]] = None,
        max_click_width: Optional[int] = None,
        max_click_height: Optional[int] = None,
        max_type_length: Optional[int] = None,
    ):
        self.vlm = vlm
        self.confidence_threshold = confidence_threshold
        self.need_planning_states = need_planning_states or []
        self.prompt_template = prompt_template or DEFAULT_PROMPT_TEMPLATE
        self.timeout_seconds = timeout_seconds
        self.validate_actions = validate_actions
        self.allowed_action_types = allowed_action_types  # None = todos
        self.max_click_width = max_click_width
        self.max_click_height = max_click_height
        self.max_type_length = max_type_length
        self._executor = (
            ThreadPoolExecutor(max_workers=1)
            if (timeout_seconds is not None and timeout_seconds > 0)
            else None
        )

    def should_use_vlm(self, state_id: str, confidence: float) -> bool:
        """True se devemos consultar o VLM em vez da FSM."""
        if confidence < self.confidence_threshold:
            return True
        if state_id in self.need_planning_states:
            return True
        return False

    def _build_prompt(
        self,
        state_id: str,
        confidence: float,
        phase4_output: Optional[Phase4Output] = None,
    ) -> str:
        extra = ""
        if phase4_output:
            if phase4_output.ocr_text:
                extra += f"Texto visível (OCR): {phase4_output.ocr_text[:200]}. "
            if phase4_output.ui_elements:
                extra += f"Elementos de UI detectados: {len(phase4_output.ui_elements)}. "
        return self.prompt_template.format(
            state_id=state_id[:100],
            confidence=confidence,
            extra=extra or "",
        )

    def get_actions_from_vlm(
        self,
        state_id: str,
        confidence: float,
        frame_rgb: np.ndarray,
        phase4_output: Optional[Phase4Output] = None,
    ) -> List[Action]:
        """
        Chama VLM com imagem e contexto; retorna lista de Action parseada.
        Em timeout ou erro, retorna lista vazia (caller deve usar FSM).
        """
        prompt = self._build_prompt(state_id, confidence, phase4_output)

        def _run() -> str:
            return self.vlm.run(prompt, frame_rgb)

        try:
            if self._executor is not None and self.timeout_seconds:
                future = self._executor.submit(_run)
                text = future.result(timeout=self.timeout_seconds)
            else:
                text = _run()
        except FuturesTimeoutError:
            logger.warning("phase5 VLM timeout (%.1fs)", self.timeout_seconds)
            return []
        except Exception as e:
            logger.warning("phase5 VLM falhou: %s", e)
            return []

        actions = parse_vlm_response(text)
        if not actions:
            logger.info("phase5 VLM retornou vazio, caller usará FSM")
            return []
        if self.validate_actions:
            actions = self._validate_actions(actions)
        if actions:
            logger.debug("VLM retornou %s ações: %s", len(actions), text[:100])
        return actions

    def _validate_actions(self, actions: List[Action]) -> List[Action]:
        """Filtra por allowed_action_types, limita CLICK ao retângulo e TYPE ao max_type_length."""
        out = []
        for a in actions:
            if self.allowed_action_types is not None and a.type not in self.allowed_action_types:
                logger.debug("phase5 ação %s ignorada (fora do allowlist)", a.type)
                continue
            if a.type == "CLICK" and (self.max_click_width is not None or self.max_click_height is not None):
                x = a.x if a.x is not None else 0
                y = a.y if a.y is not None else 0
                if self.max_click_width is not None:
                    x = max(0, min(x, self.max_click_width))
                if self.max_click_height is not None:
                    y = max(0, min(y, self.max_click_height))
                a = Action(type=a.type, x=x, y=y, text=a.text, seconds=a.seconds, key=a.key, keys=a.keys, extra=a.extra)
            if a.type == "TYPE" and self.max_type_length is not None and a.text:
                a = Action(type=a.type, x=a.x, y=a.y, text=(a.text[: self.max_type_length]), seconds=a.seconds, key=a.key, keys=a.keys, extra=a.extra)
            out.append(a)
        return out


def build_phase5_from_config(config: dict) -> Optional[Phase5Planner]:
    """
    Constrói Phase5Planner a partir da seção phase5 do config.
    Retorna None se phase5 não existir ou enabled=false.
    """
    phase5 = config.get("phase5", {})
    if not phase5.get("enabled", False):
        return None

    device = phase5.get("device", config.get("pipeline", {}).get("embed_device", "cuda"))
    vlm = VLMPlanner(
        model_id=phase5.get("model_id", "HuggingFaceTB/SmolVLM2-2.2B-Instruct"),
        device=device,
        max_new_tokens=phase5.get("max_new_tokens", 128),
        image_max_size=phase5.get("image_max_size", 512),
        use_flash_attention=phase5.get("use_flash_attention", False),
    )

    planner = Phase5Planner(
        vlm=vlm,
        confidence_threshold=phase5.get("confidence_threshold", 0.5),
        need_planning_states=phase5.get("need_planning_states", ["unknown"]),
        prompt_template=phase5.get("prompt_template"),
        timeout_seconds=phase5.get("timeout_seconds"),
        validate_actions=phase5.get("validate_actions", True),
        allowed_action_types=phase5.get("allowed_action_types"),
        max_click_width=phase5.get("max_click_width"),
        max_click_height=phase5.get("max_click_height"),
        max_type_length=phase5.get("max_type_length"),
    )
    if phase5.get("preload", False):
        vlm._ensure_loaded()
    return planner
