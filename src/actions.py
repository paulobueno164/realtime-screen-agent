"""
Tipos de ação para execução (Fase 3).
CLICK, TYPE, WAIT, KEY, HOTKEY, NOOP com parâmetros.
Conforme PROPOSTA_PIPELINE_TELA_TEMPO_REAL.md (3.2, 10).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class Action:
    """
    Ação a ser executada pelo executor.
    type: CLICK | TYPE | WAIT | KEY | HOTKEY | NOOP
    Parâmetros: x,y (CLICK); text (TYPE); seconds (WAIT); key (KEY); keys (HOTKEY).
    """
    type: str  # CLICK, TYPE, WAIT, KEY, HOTKEY, NOOP
    x: Optional[int] = None
    y: Optional[int] = None
    text: Optional[str] = None
    seconds: Optional[float] = None
    key: Optional[str] = None   # KEY: uma tecla (enter, tab, etc.)
    keys: Optional[List[str]] = None  # HOTKEY: lista (ex.: ["ctrl", "c"])
    extra: Optional[Dict[str, Any]] = None

    def to_dict(self) -> dict:
        d = {"type": self.type}
        if self.x is not None:
            d["x"] = self.x
        if self.y is not None:
            d["y"] = self.y
        if self.text is not None:
            d["text"] = self.text
        if self.seconds is not None:
            d["seconds"] = self.seconds
        if self.key is not None:
            d["key"] = self.key
        if self.keys is not None:
            d["keys"] = self.keys
        if self.extra:
            d["extra"] = self.extra
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Action":
        return cls(
            type=d.get("type", "NOOP"),
            x=d.get("x"),
            y=d.get("y"),
            text=d.get("text"),
            seconds=d.get("seconds"),
            key=d.get("key"),
            keys=d.get("keys"),
            extra=d.get("extra"),
        )


def noop() -> Action:
    return Action(type="NOOP")
