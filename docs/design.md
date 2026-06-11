# Design Rationale

This document explains the architectural choices behind EmotionGPT and how they support auditable, open-vocabulary emotion reasoning.

## Problem

Open-vocabulary multimodal emotion recognition (OV-MER) requires models to:

1. Fuse heterogeneous signals (video, audio, face, text) that arrive at different frame rates
2. Produce interpretable outputs, not just a single label
3. Handle rare or user-defined emotion words without retraining the full vocabulary

EmotionGPT addresses these with explicit temporal alignment, a structured rationale format, an automatic auditor, and a prototype-based OOV routing space.

## Encoder Choices

### Video: ViViT over frame-wise CLIP

ViViT applies spatio-temporal tubelets, capturing motion dynamics in a single forward pass. For emotion cues such as sudden head movement or expressive gestures, temporal context matters as much as per-frame appearance. ViViT is the default; a deterministic fallback encoder enables CPU smoke tests.

### Audio: WavLM over generic speech encoders

WavLM is pretrained on large-scale speech with emphasis on paralinguistic and speaker-related features—prosody, energy, and timbre that correlate with affect. This complements semantic content from subtitles rather than duplicating it.

### Face: OpenFace action units

Facial action units (AUs) provide a compact, interpretable signal. The pipeline reads AU intensities and landmarks from OpenFace-style CSV exports, making face evidence legible in the rationale JSON (e.g., "AU12 lip-corner pull").

### Text: Subtitle encoder

Subtitle text captures lexical sentiment and discourse cues. A lightweight text encoder (or fallback hash embedding) produces token-level features aligned with the video timeline.

## Temporal Alignment

Each modality encoder may output a different sequence length. Before fusion, features are resampled to a unified temporal grid (`align_method`: linear interpolation or nearest-neighbour). This makes cross-modal attention well-defined and prevents silent frame-rate mismatches from corrupting fusion.

Configurable parameters:

- `align_length` — target sequence length after resampling
- `align_method` — `linear` (default) or `nearest`

## Cross-Modal Fusion

Aligned modality tensors are fused via cross-attention into a fixed number of fusion tokens (`fusion_tokens`, default 8). These tokens feed the language-model head alongside a text prompt. The design keeps fusion **explicit and inspectable**—unlike opaque pre-fusion placeholder tokens, the number of fusion tokens and alignment method are ablatable (see `experiments/ablation.md`).

## Structured Rationale

Free-form text outputs are hard to validate automatically. EmotionGPT enforces a three-stage JSON schema:

| Stage | Field | Purpose |
|-------|-------|---------|
| 1 | `recognition` | List of recognised emotion labels |
| 2 | `evidence` | Per-emotion, per-modality observations grounding the labels |
| 3 | `strategy` | Actionable response suggestion |

`audit_rationale()` checks:

- Every recognised emotion has at least one evidence item (coverage)
- Evidence modalities exist in the provided input set (no hallucinated modalities)
- Evidence emotions appear in recognition (no dangling evidence)
- Strategy is non-empty

Failed audits trigger structured repair in the agent loop. See [failure_taxonomy.md](failure_taxonomy.md) for failure types and repair strategies.

## Open-Vocabulary Emotion Space

A ~1.2k-word emotion vocabulary is embedded and clustered into prototypes. New or out-of-vocabulary words map to the nearest prototype via cosine similarity. `add_word()` extends the space online; `explain_assignment()` returns the routing rationale for debugging.

This decouples **label flexibility** from **LM vocabulary size**, so users can introduce domain-specific affect words without full model retraining.

## Agent Loop

The `EmotionAgent` implements a ReAct-style cycle:

```
perceive → reason → audit → (repair if failed) → recommend_strategy
```

Five tools (`perceive`, `reason`, `audit`, `repair`, `recommend_strategy`) are defined with JSON schemas. On audit failure, the agent inspects the failure type and attempts a targeted repair (e.g., add missing evidence, remove hallucinated modality) before returning.

## Multimodal Soft-Prompt Injection

Fusion tokens are projected into the LLM hidden space via a 2-layer `MMProjector` MLP and prepended to text token embeddings:

```
inputs_embeds = [MMProjector(fusion_tokens) ; Embed(tokenizer(prompt + target))]
```

During training, multimodal prefix positions and the text prompt are masked in the label tensor (`IGNORE_INDEX`); loss is applied only on the structured JSON target tokens. This follows the LLaVA / Video-LLaMA pattern: frozen perception encoders, trainable bridge + LLM adapters.

## Training Strategy

Full fine-tuning of a 7B multimodal LM is expensive. EmotionGPT freezes pretrained encoders and trains:

1. `ParallelFusion` projection + cross-attention layers
2. `MMProjector` (fusion dim → Qwen hidden size)
3. 4-bit QLoRA on Qwen2.5 (`q/k/v/o_proj` + `gate/up/down_proj`)

| Config | Hardware | LLM | LoRA rank | batch × accum |
|--------|----------|-----|-----------|---------------|
| `train_local_4080.yaml` | RTX 4080 16GB | Qwen2.5-1.5B | 8 | 1 × 8 |
| `train_cloud_a100.yaml` | A100 40GB+ | Qwen2.5-7B | 16 | 2 × 4 |

Loss is standard causal LM on structured JSON targets from MELD/IEMOCAP labels. A `--smoke` path uses a tiny proxy LM on CPU for CI without GPU dependencies.

## Evaluation

**Primary MER metrics** (on MELD/IEMOCAP test split):

- **WAR** — weighted accuracy (overall accuracy)
- **UAR** — unweighted accuracy (macro per-class recall)
- **weighted-F1** — class-weighted F1

**Auditable reasoning metrics** (differentiator):

- Audit pass rate and evidence coverage
- Modality hallucination rate
- OOV routing accuracy

Run: `python experiments/run_benchmark.py --split test`

## Related Work

- **OV-MER** — Open-vocabulary multimodal emotion recognition benchmark and task formulation
- **AffectGPT** — Multimodal LLM for OV emotion understanding with emotion-wheel vocabulary and MER-Caption+ training data

EmotionGPT is independently implemented. It shares the OV-MER problem setting but differs in encoder stack (ViViT/WavLM), explicit temporal alignment, mandatory structured JSON output with auditing, prototype-based OOV routing, and a built-in agent + evaluation harness.
