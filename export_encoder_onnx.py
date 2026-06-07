"""
Fase 6.1: Exporta o encoder de embedding (SigLIP vision) para ONNX.
Uso: python export_encoder_onnx.py [--model_id MODEL_ID] [--output PATH] [--opset N]
Gera um arquivo .onnx que pode ser usado em phase6.encoder_onnx_path.
Conforme PROPOSTA_PIPELINE_TELA_TEMPO_REAL.md sec. 11 Fase 6 (6.1).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from transformers import AutoModel, AutoImageProcessor

# Permitir rodar da raiz do projeto
sys.path.insert(0, str(Path(__file__).resolve().parent))


class SigLIPVisionWrapper(torch.nn.Module):
    """Wrapper apenas da parte vision: pixel_values -> embedding (1, dim) não normalizado."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self._model = model

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if hasattr(self._model, "get_image_features"):
            out = self._model.get_image_features(pixel_values)
        else:
            vision = getattr(self._model, "vision_model", self._model)
            out = vision(pixel_values)
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            emb = out.pooler_output
        elif hasattr(out, "last_hidden_state"):
            emb = out.last_hidden_state[:, 0]
        else:
            emb = out
        if hasattr(self._model, "visual_projection") and self._model.visual_projection is not None:
            emb = self._model.visual_projection(emb)
        return emb


def main() -> None:
    parser = argparse.ArgumentParser(description="Exporta encoder SigLIP (vision) para ONNX")
    parser.add_argument("--model_id", type=str, default="google/siglip-base-patch16-224")
    parser.add_argument("--output", type=str, default="encoder_siglip.onnx")
    parser.add_argument("--opset", type=int, default=14)
    parser.add_argument("--device", type=str, default="cpu", help="Device para trace (CPU recomendado para ONNX)")
    args = parser.parse_args()

    print(f"Carregando {args.model_id}...")
    model = AutoModel.from_pretrained(args.model_id)
    model.eval()

    wrapper = SigLIPVisionWrapper(model)
    # Dummy input: batch=1, channels=3, height=224, width=224 (SigLIP base)
    dummy = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        out = wrapper(dummy)
    dim = out.shape[-1]
    print(f"Saída do encoder: (1, {dim})")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Exportando para {output_path} (opset={args.opset})...")
    torch.onnx.export(
        wrapper,
        dummy,
        str(output_path),
        input_names=["pixel_values"],
        output_names=["embedding"],
        dynamic_axes={"pixel_values": {0: "batch"}, "embedding": {0: "batch"}},
        opset_version=args.opset,
        do_constant_folding=True,
    )
    print("Concluído. Use phase6.encoder_onnx_path no config com o caminho deste arquivo.")
    print("O pré-processamento usa o mesmo model_id (AutoImageProcessor); mantenha embedding.model_id igual no config.")


if __name__ == "__main__":
    main()
