"""Modality encoders. Importing this package registers every encoder."""

from .base import ModalityEncoder, EncoderOutput
from . import vivit_encoder      # noqa: F401  (registers "ViViT")
from . import wavlm_encoder      # noqa: F401  (registers "WavLM")
from . import openface_encoder   # noqa: F401  (registers "OpenFace")
from . import text_encoder       # noqa: F401  (registers "Subtitle")

__all__ = ["ModalityEncoder", "EncoderOutput"]
