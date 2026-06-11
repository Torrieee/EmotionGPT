"""EmotionGPT: auditable multimodal emotion reasoning system.

Three core capabilities:
  1. Multimodal pipeline (ViViT + WavLM + OpenFace + Subtitle -> Qwen2.5)
  2. Structured auditable rationale (recognition -> evidence -> strategy)
  3. Open-vocabulary / long-tail emotion representation space
"""

from .registry import registry

__all__ = ["registry"]
__version__ = "0.2.0"
