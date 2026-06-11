"""Multimodal projector: fusion tokens -> LLM hidden space (soft-prompt prefix)."""

from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from ..fusion.temporal_fusion import MODALITIES

IGNORE_INDEX = -100


class MMProjector(nn.Module):
    """Two-layer MLP mapping fusion tokens into the LLM embedding space."""

    def __init__(self, input_dim: int = 768, llm_hidden: int = 1536):
        super().__init__()
        self.input_dim = input_dim
        self.llm_hidden = llm_hidden
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, llm_hidden),
            nn.GELU(),
            nn.Linear(llm_hidden, llm_hidden),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: [N, input_dim] -> [N, llm_hidden]"""
        return self.mlp(tokens)

    def project_fused_tokens(self, fused_tokens: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Concatenate modality tokens in fixed order and project."""
        parts: List[torch.Tensor] = []
        for m in MODALITIES:
            if m in fused_tokens:
                parts.append(fused_tokens[m])
        if not parts:
            raise ValueError("No fused tokens to project.")
        stacked = torch.cat(parts, dim=0)
        return self.forward(stacked)


@dataclass
class MultimodalLMInputs:
    inputs_embeds: torch.Tensor
    attention_mask: torch.Tensor
    labels: Optional[torch.Tensor] = None
    mm_token_count: int = 0
    prompt_text: str = ""


def build_multimodal_inputs(
    *,
    mm_embeds: torch.Tensor,
    text_embeds: torch.Tensor,
    labels: Optional[torch.Tensor] = None,
) -> MultimodalLMInputs:
    """Prepend multimodal soft tokens before text token embeddings."""
    mm = mm_embeds.unsqueeze(0) if mm_embeds.dim() == 2 else mm_embeds
    if text_embeds.dim() == 2:
        text_embeds = text_embeds.unsqueeze(0)
    mm_count = mm.shape[1]
    inputs_embeds = torch.cat([mm.to(text_embeds.dtype), text_embeds], dim=1)
    attention_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long,
                                device=inputs_embeds.device)
    if labels is not None:
        if labels.dim() == 1:
            labels = labels.unsqueeze(0)
        if labels.shape[1] != inputs_embeds.shape[1]:
            raise ValueError("labels length must match inputs_embeds sequence length")
    return MultimodalLMInputs(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        labels=labels,
        mm_token_count=mm_count,
    )


def build_labels_for_mm_prefix(
    full_text_ids: torch.Tensor,
    prompt_text_ids: torch.Tensor,
    mm_token_count: int,
) -> torch.Tensor:
    """Mask mm prefix + prompt; supervise only target JSON tokens."""
    if full_text_ids.dim() == 1:
        full_text_ids = full_text_ids.unsqueeze(0)
    if prompt_text_ids.dim() == 1:
        prompt_text_ids = prompt_text_ids.unsqueeze(0)
    seq_len = mm_token_count + full_text_ids.shape[1]
    labels = torch.full((1, seq_len), IGNORE_INDEX, dtype=torch.long,
                        device=full_text_ids.device)
    prompt_len = prompt_text_ids.shape[1]
    target_start = mm_token_count + prompt_len
    labels[0, target_start:] = full_text_ids[0, prompt_len:]
    return labels
