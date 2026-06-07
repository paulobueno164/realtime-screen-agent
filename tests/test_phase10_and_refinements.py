"""
Testes das implementações Fase 10 e refinamentos: sandbox, parser RUN_SCRIPT, executor, config.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from src.run_script_sandbox import run_script_sandbox
from src.vlm_parser import parse_vlm_response, _extract_run_script_code
from src.executor import ActionExecutor
from src.actions import Action
from src.config import load_config


# --- run_script_sandbox ---
def test_sandbox_empty_code():
    out, err, ok = run_script_sandbox("")
    assert ok is False
    assert "empty" in err.lower()


def test_sandbox_success():
    out, err, ok = run_script_sandbox("print(42)")
    assert ok is True
    assert "42" in out
    assert err == ""


def test_sandbox_failure():
    out, err, ok = run_script_sandbox("raise RuntimeError('x')")
    assert ok is False
    assert "x" in err or "RuntimeError" in err


def test_sandbox_timeout():
    out, err, ok = run_script_sandbox("import time; time.sleep(10)", timeout_seconds=0.1)
    assert ok is False
    assert "timeout" in err.lower()


def test_sandbox_creates_and_removes_tmp_dir():
    """Com cwd=None, o sandbox cria um dir temporário e remove no finally."""
    out, err, ok = run_script_sandbox("print(1)", cwd=None)
    assert ok is True
    # Não temos referência ao path criado; verificar que execução não quebrou e que não deixou lixo óbvio
    # (listar temp não é confiável em CI). Apenas garantir que não falhou.
    assert out.strip() == "1"


def test_sandbox_with_explicit_cwd():
    """Com cwd explícito, não remove o diretório (não foi criado por nós)."""
    with tempfile.TemporaryDirectory(prefix="test_sandbox_") as d:
        out, err, ok = run_script_sandbox("print(3)", cwd=d)
        assert ok is True
        assert out.strip() == "3"
        assert Path(d).exists()


# --- _extract_run_script_code (parser RUN_SCRIPT só no início de linha) ---
def test_extract_run_script_code_at_line_start():
    assert _extract_run_script_code("RUN_SCRIPT\nprint(1)") == "print(1)"
    assert _extract_run_script_code("RUN_SCRIPT\n```python\nprint(2)\n```") == "print(2)"


def test_extract_run_script_code_do_not_run_script_returns_none():
    """'Do not RUN_SCRIPT' não deve ser interpretado como comando RUN_SCRIPT."""
    assert _extract_run_script_code("Do not RUN_SCRIPT anything") is None
    assert _extract_run_script_code("Please avoid RUN_SCRIPT here") is None


def test_extract_run_script_code_run_script_alone():
    assert _extract_run_script_code("RUN_SCRIPT") is None  # sem código após
    text = "RUN_SCRIPT \nx=1"
    assert _extract_run_script_code(text) == "x=1"


# --- parse_vlm_response (RUN_SCRIPT e DONE) ---
def test_parse_run_script_returns_one_action_with_text():
    actions = parse_vlm_response("RUN_SCRIPT\nprint(99)")
    assert len(actions) == 1
    assert actions[0].type == "RUN_SCRIPT"
    assert actions[0].text == "print(99)"


def test_parse_do_not_run_script_no_run_script_action():
    """Texto 'Do not RUN_SCRIPT' não deve gerar ação RUN_SCRIPT."""
    actions = parse_vlm_response("Do not RUN_SCRIPT.\nNOOP")
    assert not any(a.type == "RUN_SCRIPT" for a in actions)
    assert len(actions) >= 1
    assert actions[0].type == "NOOP"


def test_parse_done():
    actions = parse_vlm_response("DONE")
    assert len(actions) == 1
    assert actions[0].type == "DONE"


# --- executor: RUN_SCRIPT como noop ---
def test_executor_run_script_returns_true():
    ex = ActionExecutor(dry_run=False)
    assert ex.execute(Action(type="RUN_SCRIPT", text="print(1)")) is True


def test_executor_run_script_dry_run_returns_true():
    ex = ActionExecutor(dry_run=True)
    assert ex.execute(Action(type="RUN_SCRIPT", text="print(1)")) is True


# --- config phase10 ---
def test_config_phase10_has_limits():
    config = load_config()
    p10 = config.get("phase10", {})
    assert "max_code_chars" in p10
    assert "max_stdout_chars" in p10
    assert "max_stderr_chars" in p10
    assert p10.get("max_code_chars") == 10000
    assert p10.get("max_stdout_chars") == 2000
    assert p10.get("max_stderr_chars") == 1000
