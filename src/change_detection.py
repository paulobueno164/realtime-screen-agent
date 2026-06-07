"""
Detecção de mudança entre frames: embedding (cosine) + pixel (multi-escala, por região).
Refinado ao máximo: pequenas mudanças em qualquer área da tela disparam "mudou".
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Similaridade de cosseno entre dois vetores (já normalizados)."""
    return float(np.dot(a, b))


def _frame_to_small_grayscale(rgb: np.ndarray, scale: int) -> np.ndarray:
    """Reduz frame RGB a miniatura grayscale (scale x scale)."""
    from PIL import Image
    pil = Image.fromarray(rgb.astype(np.uint8)).convert("L")
    return np.array(pil.resize((scale, scale), Image.Resampling.BOX), dtype=np.float32)


def _pixel_diff_small(
    rgb: np.ndarray,
    last_small: Optional[np.ndarray],
    scale: int,
) -> Tuple[float, np.ndarray]:
    """
    Miniatura scale x scale, grayscale. Retorna mean abs diff (0-255) e o novo small.
    """
    small = _frame_to_small_grayscale(rgb, scale)
    if last_small is None:
        return 0.0, small
    diff = np.abs(small - last_small)
    return float(np.mean(diff)), small


def _region_max_diff(small: np.ndarray, last_small: np.ndarray, grid: int) -> float:
    """
    Divide small em grid x grid regiões; retorna o maior mean abs diff entre regiões.
    Assim uma mudança pequena num canto ainda dispara.
    """
    h, w = small.shape
    sh, sw = h // grid, w // grid
    if sh == 0 or sw == 0:
        return float(np.mean(np.abs(small - last_small)))
    max_diff = 0.0
    for i in range(grid):
        for j in range(grid):
            r = small[i * sh : (i + 1) * sh, j * sw : (j + 1) * sw]
            r_prev = last_small[i * sh : (i + 1) * sh, j * sw : (j + 1) * sw]
            max_diff = max(max_diff, float(np.mean(np.abs(r - r_prev))))
    return max_diff


class ChangeDetector:
    """
    Detecta mudança por:
    1) Embedding: similarity < threshold -> mudou (semântico).
    2) Pixel (opcional): multi-escala + por região; qualquer escala/região > threshold -> mudou.
    Expõe last_similarity e last_pixel_diff após cada update() para afinagem.
    """

    def __init__(
        self,
        threshold: float = 0.99,
        use_pixel_diff: bool = True,
        pixel_scale: int = 64,
        pixel_threshold: float = 2.0,
        pixel_scales: Optional[List[int]] = None,
        region_grid: int = 4,
    ):
        """
        threshold: cosine similarity abaixo disso = embedding mudou.
        use_pixel_diff: se True, usa diff de pixel (multi-escala e/ou região).
        pixel_scale: usado quando pixel_scales não é informado (escala única).
        pixel_threshold: mean/max diff (0-255) acima disso = pixel mudou.
        pixel_scales: lista de escalas, ex. [32, 128]. Se dada, usa multi-escala (mais sensível).
        region_grid: divide cada miniatura em grid x grid; mudou se qualquer região passar do threshold.
        """
        self.threshold = threshold
        self.use_pixel_diff = use_pixel_diff
        self.pixel_scale = pixel_scale
        self.pixel_threshold = pixel_threshold
        self.pixel_scales: List[int] = pixel_scales if pixel_scales else [pixel_scale]
        self.region_grid = max(1, region_grid)
        self._last_embedding: Optional[np.ndarray] = None
        self._last_small_per_scale: dict[int, np.ndarray] = {}
        self.last_similarity: Optional[float] = None
        self.last_pixel_diff: Optional[float] = None

    def update(
        self,
        embedding: np.ndarray,
        frame_rgb: Optional[np.ndarray] = None,
    ) -> bool:
        """
        Retorna True se houve mudança. Atualiza last_similarity e last_pixel_diff.
        """
        if self._last_embedding is None:
            self._last_embedding = embedding.copy()
            self.last_similarity = 1.0
            self.last_pixel_diff = 0.0
            if self.use_pixel_diff and frame_rgb is not None:
                for s in self.pixel_scales:
                    _, small = _pixel_diff_small(frame_rgb, None, s)
                    self._last_small_per_scale[s] = small
            return True

        sim = cosine_similarity(self._last_embedding, embedding)
        self.last_similarity = sim
        embedding_changed = sim < self.threshold

        pixel_changed = False
        max_pixel_diff = 0.0
        if self.use_pixel_diff and frame_rgb is not None:
            for scale in self.pixel_scales:
                last_s = self._last_small_per_scale.get(scale)
                mean_diff, new_small = _pixel_diff_small(frame_rgb, last_s, scale)
                self._last_small_per_scale[scale] = new_small
                if self.region_grid > 1 and last_s is not None:
                    region_diff = _region_max_diff(new_small, last_s, self.region_grid)
                    max_pixel_diff = max(max_pixel_diff, region_diff)
                    if region_diff > self.pixel_threshold:
                        pixel_changed = True
                else:
                    max_pixel_diff = max(max_pixel_diff, mean_diff)
                    if mean_diff > self.pixel_threshold:
                        pixel_changed = True
        self.last_pixel_diff = max_pixel_diff

        changed = embedding_changed or pixel_changed
        if changed:
            self._last_embedding = embedding.copy()

        return changed

    def reset(self) -> None:
        """Zera as referências."""
        self._last_embedding = None
        self._last_small_per_scale.clear()
        self.last_similarity = None
        self.last_pixel_diff = None
