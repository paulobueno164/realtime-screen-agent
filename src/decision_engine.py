"""
Motor de decisão: state_id + evento → ação(ões) (Fase 3).
Encapsula FSM e entrega ações para o executor.
Conforme PROPOSTA_PIPELINE_TELA_TEMPO_REAL.md (9, Fase 3.3).
"""
from __future__ import annotations

import logging
from typing import List, Optional

from .actions import Action, noop
from .fsm import EVENT_ENTER, EVENT_LEAVE, FSM

logger = logging.getLogger(__name__)


class DecisionEngine:
    """
    Dado state_id e evento, retorna as ações a executar.
    Usa FSM interna; pode ser estendido para LLM/planejador depois.
    """

    def __init__(self, fsm: FSM):
        self.fsm = fsm

    def get_actions(self, state_id: str, event: str = EVENT_ENTER) -> List[Action]:
        """Retorna a lista de ações para (state_id, event)."""
        return self.fsm.get_actions(state_id, event)

    def get_action(self, state_id: str, event: str = EVENT_ENTER) -> Action:
        """Retorna a primeira ação para (state_id, event). Compatibilidade."""
        return self.fsm.get_action(state_id, event)

    def should_execute(self, action: Action) -> bool:
        """Retorna False se a ação for NOOP."""
        return action.type != "NOOP"

    def should_execute_actions(self, actions: List[Action]) -> bool:
        """Retorna True se houver pelo menos uma ação não-NOOP."""
        return any(self.should_execute(a) for a in actions)


def _validate_transitions(transitions: list, state_ids: List[str]) -> None:
    """Loga aviso para estados em transitions que não estão em state_ids."""
    known = set(state_ids or [])
    for t in transitions:
        state = t.get("state", "")
        if state and state not in known:
            logger.warning(
                "phase3 transition state '%s' não está em state.state_ids %s",
                state, state_ids,
            )


def build_decision_engine_from_config(config: dict) -> DecisionEngine:
    """Constrói DecisionEngine a partir da seção phase3 do config. Valida estados das transições."""
    phase3 = config.get("phase3", config.get("fsm", {}))
    transitions = phase3.get("transitions", [])
    state_ids = config.get("state", {}).get("state_ids", [])
    _validate_transitions(transitions, state_ids)
    fsm = FSM(transitions=transitions)
    return DecisionEngine(fsm=fsm)
