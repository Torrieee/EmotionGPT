# EmotionGPT Ablation Study

Eval set: 5 synthetic profiles (happy/sad/angry/surprise/disgust).
Run: `conda run -n emotiongpt python experiments/run_ablation.py`
Results: `experiments/ablation_results.json` (2026-06-11)

| Config | Audit Pass | Evidence Coverage | Hallucination | F1 | OOV Routing |
|--------|-----------|-------------------|---------------|-----|-------------|
| baseline_linear_align (default) | 100% | 100% | 0% | 0.89 | 100% |
| align_nearest | 100% | 100% | 0% | 0.89 | 100% |
| align_len_8 | 100% | 100% | 0% | 0.89 | 100% |
| fusion_tokens_4 | 100% | 100% | 0% | 0.89 | 100% |

## Analysis

On the current **synthetic eval set**, all ablation variants achieve identical metrics because:
1. The rule-reasoner is deterministic and does not depend on fusion token count for digest-based reasoning.
2. Synthetic profiles have strong per-modality cues, so align method differences do not surface.

## Expected differences on real data (to validate with GPU + real weights)

1. **ViViT vs CLIP**: dynamic profiles (angry, surprise) should favor ViViT on motion-sensitive evidence.
2. **align_nearest vs linear**: real async audio/video should show coverage differences.
3. **fusion_tokens_4 vs 8**: may affect LLM-conditioned outputs after LoRA training.

## Next steps for meaningful ablation

- Replace synthetic eval with 50+ MER samples
- Enable `use_pretrained: true` and compare encoder backends
- Measure post-LoRA metrics, not just rule-reasoner baseline
