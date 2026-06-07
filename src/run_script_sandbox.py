"""
Fase 10: execução de código gerado pelo agente em sandbox (subprocess, timeout, diretório restrito).
Conforme PROPOSTA_PIPELINE_TELA_TEMPO_REAL.md (Fase 10.1, 10.2).
"""
from __future__ import annotations

import logging
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def run_script_sandbox(
    code: str,
    timeout_seconds: float = 30.0,
    cwd: Optional[str] = None,
    allow_network: bool = False,
) -> tuple[str, str, bool]:
    """
    Executa o código Python em subprocess com timeout e diretório restrito.
    Retorna (stdout, stderr, success).

    allow_network: quando False, apenas limpa PYTHONPATH no subprocess; não bloqueia rede.
    Isolamento real de rede exigiria ferramentas externas (ex.: unshare --net no Linux).
    """
    if not code or not code.strip():
        return "", "empty code", False
    code = code.strip()
    created_tmp_dir = False
    if cwd is None:
        cwd = tempfile.mkdtemp(prefix="agent_sandbox_")
        created_tmp_dir = True
    cwd_path = Path(cwd)
    cwd_path.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mktemp(suffix=".py", dir=cwd))
    try:
        tmp.write_text(code, encoding="utf-8")
    except Exception as e:
        return "", f"write failed: {e}", False
    try:
        env = None
        if not allow_network:
            env = dict(__import__("os").environ)
            env["PYTHONPATH"] = ""  # evita import do projeto; rede não é bloqueada
        result = subprocess.run(
            [sys.executable, str(tmp)],
            cwd=str(cwd_path),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            env=env,
        )
        out = (result.stdout or "").strip()
        err = (result.stderr or "").strip()
        ok = result.returncode == 0
        return out, err, ok
    except subprocess.TimeoutExpired:
        return "", f"timeout ({timeout_seconds}s)", False
    except Exception as e:
        logger.warning("Sandbox run_script falhou: %s", e)
        return "", str(e), False
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass
        if created_tmp_dir:
            try:
                shutil.rmtree(cwd_path, ignore_errors=True)
            except Exception:
                pass
