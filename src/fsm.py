"""
FSM: estado + evento → ação(ões).
Tabela de transições configurável (state_id, event) -> List[Action].
Conforme PROPOSTA_PIPELINE_TELA_TEMPO_REAL.md (9, Fase 3.1).
Suporta uma ação ou lista de ações por transição.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from .actions import Action, noop


# Eventos: "enter" = ao entrar no estado; "leave" = ao sair
EVENT_ENTER = "enter"
EVENT_LEAVE = "leave"


def _parse_actions(action_cfg) -> List[Action]:
    """Converte action (dict ou lista de dict) em lista de Action."""
    if isinstance(action_cfg, dict):
        return [Action.from_dict(action_cfg)]
    if isinstance(action_cfg, list):
        return [Action.from_dict(a) if isinstance(a, dict) else a for a in action_cfg]
    return [action_cfg] if isinstance(action_cfg, Action) else [noop()]


class FSM:
    """
    Máquina de estados: (state_id, event) -> List[Action].
    Chave da tabela: (state_id, event). Valor: lista de Action.
    """

    def __init__(self, transitions: Optional[List[dict]] = None):
        """
        transitions: lista de { state: str, event: str, action: dict | list[dict] }.
        action pode ser um dict ou lista de dicts (sequência de ações).
        """
        self._table: Dict[Tuple[str, str], List[Action]] = {}
        if transitions:
            for t in transitions:
                state = t.get("state", "")
                event = t.get("event", EVENT_ENTER)
                action_cfg = t.get("action", {})
                self._table[(state, event)] = _parse_actions(action_cfg)

    def add(self, state_id: str, event: str, action: Action) -> None:
        self._table[(state_id, event)] = [action]

    def get_actions(self, state_id: str, event: str = EVENT_ENTER) -> List[Action]:
        """Retorna a lista de ações para (state_id, event). Lista vazia = nenhuma ação (equivalente a NOOP)."""
        key = (state_id, event)
        return self._table.get(key, [])

    def get_action(self, state_id: str, event: str = EVENT_ENTER) -> Action:
        """Retorna a primeira ação para (state_id, event) ou NOOP. Compatibilidade com código que espera uma ação."""
        actions = self.get_actions(state_id, event)
        return actions[0] if actions else noop()
