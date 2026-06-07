"""
Baixa modelos do Hugging Face: embedding (SigLIP) e VLM (phase7.vlm do config).
Execute uma vez antes de rodar o pipeline, ou deixe a primeira execução baixar.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from transformers import AutoImageProcessor, AutoModel, AutoProcessor

SIGLIP_ID = "google/siglip-base-patch16-224"


def _download_siglip() -> None:
    print(f"Baixando embedding {SIGLIP_ID}...")
    AutoImageProcessor.from_pretrained(SIGLIP_ID)
    AutoModel.from_pretrained(SIGLIP_ID)
    print("SigLIP pronto.")


def _download_vlm(model_id: str) -> None:
    print(f"Baixando VLM {model_id}...")
    AutoProcessor.from_pretrained(model_id)
    mid_lower = (model_id or "").lower()
    if "qwen2-vl" in mid_lower or "qwen2_vl" in mid_lower:
        from transformers import Qwen2VLForConditionalGeneration
        Qwen2VLForConditionalGeneration.from_pretrained(model_id)
    else:
        try:
            from transformers import AutoModelForImageTextToText
            AutoModelForImageTextToText.from_pretrained(model_id)
        except (OSError, ValueError):
            from transformers import AutoModelForVision2Seq
            AutoModelForVision2Seq.from_pretrained(model_id)
    print("VLM pronto.")


def main() -> None:
    from src.config import load_config

    _download_siglip()

    config = load_config()
    phase7 = config.get("phase7", {})
    vlm_cfg = phase7.get("vlm", {})
    if (vlm_cfg.get("backend") or "transformers").lower().strip() == "transformers":
        model_id = vlm_cfg.get("model_id")
        if model_id:
            _download_vlm(model_id)
        else:
            print("phase7.vlm.model_id não definido; pulando download da VLM.")
    else:
        print("VLM usa backend não-transformers; pulando download.")

    print("Todos os modelos prontos.")


if __name__ == "__main__":
    main()
