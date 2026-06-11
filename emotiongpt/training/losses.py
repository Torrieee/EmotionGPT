"""Training losses for EmotionGPT.

Structured JSON rationale targets use standard causal LM loss with prompt
tokens masked (IGNORE_INDEX), matching the AffectGPT / LLaMA training convention.
"""

import torch
import torch.nn.functional as F

IGNORE_INDEX = -100


def compute_causal_lm_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Cross-entropy on next-token prediction; labels == IGNORE_INDEX are skipped."""
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=IGNORE_INDEX,
    )


def build_labels(input_ids: torch.Tensor, prompt_len: int) -> torch.Tensor:
    """Mask prompt tokens; only target JSON tokens contribute to loss."""
    labels = input_ids.clone()
    labels[:, :prompt_len] = IGNORE_INDEX
    return labels
