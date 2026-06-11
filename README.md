# EmotionGPT

Auditable multimodal emotion reasoning for open-vocabulary emotion recognition (OV-MER).

EmotionGPT ingests video, audio, facial action units, and subtitles, fuses them with explicit temporal alignment, and produces a **structured three-stage rationale** (recognition → evidence → strategy). An automatic auditor validates the evidence chain before outputs are returned. A ReAct-style agent can repair failed rationales, and a dedicated evaluation harness tracks audit pass rate, hallucination rate, and OOV routing accuracy.

## Key Features

1. **Multimodal pipeline** — ViViT (video) + WavLM (audio) + OpenFace (face) + subtitle encoder → temporal alignment → cross-modal fusion → Qwen2.5-compatible LM head
2. **Structured rationale** — JSON template with recognition, per-modality evidence, and strategy; `audit_rationale()` checks coverage, dangling evidence, and modality hallucinations
3. **Open-vocabulary emotion space** — ~1.2k-word vocabulary clustered into prototypes; arbitrary OOV words route to nearest prototypes with online extension (`add_word`)
4. **Training** — freeze backbone encoders; train fusion projections + LoRA with causal LM loss on structured JSON targets
5. **Agent** — ReAct loop (perceive → reason → audit → repair) with five tools and evidence buffer
6. **Evaluation** — harness metrics + optional LLM-as-judge rubric + [failure taxonomy](docs/failure_taxonomy.md)

All modules include **CPU fallbacks** so smoke tests and demos run without GPU or HuggingFace weights.

## Architecture

```mermaid
flowchart LR
  subgraph inputs [Inputs]
    V[Video]
    A[Audio]
    F[OpenFace]
    T[Subtitle]
  end

  subgraph encoders [Encoders]
    ViViT[ViViT]
    WavLM[WavLM]
    OF[OpenFace]
    TE[TextEncoder]
  end

  subgraph fusion [Fusion]
    Align[TemporalAlign]
    Fuse[CrossModalFusion]
  end

  subgraph output [Output]
    LM[LMHead]
    JSON[StructuredJSON]
    Audit[Auditor]
  end

  V --> ViViT
  A --> WavLM
  F --> OF
  T --> TE
  ViViT --> Align
  WavLM --> Align
  OF --> Align
  TE --> Align
  Align --> Fuse --> LM --> JSON --> Audit
```

See [docs/design.md](docs/design.md) for design rationale and encoder/fusion trade-offs.

## Installation

### Conda (recommended)

```bash
conda env create -f environment.yml
conda activate emotiongpt
pip install -e .
```

### pip only

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

### GPU training / inference

```bash
pip install -e ".[train]"
python scripts/prepare_meld.py --synthetic   # dev manifest (no MELD download)
python demo/run_pipeline.py --profile happy --config configs/pretrained.yaml

# RTX 4080: Qwen2.5-1.5B + 4-bit QLoRA
python -m emotiongpt.training.train_adapter --config configs/train_local_4080.yaml

# Cloud A100: Qwen2.5-7B + 4-bit QLoRA
python -m emotiongpt.training.train_adapter --config configs/train_cloud_a100.yaml

# CPU smoke training (CI, no GPU)
python -m emotiongpt.training.train_adapter --smoke
```

## Usage

```bash
# Run all smoke tests (9 tests, CPU-only)
python tests/test_smoke.py

# End-to-end pipeline
python demo/run_pipeline.py --profile happy

# Rationale audit demo
python demo/run_audit.py

# Open-vocabulary routing
python demo/run_longtail.py

# Audit failure case studies
python demo/run_case_study.py

# ReAct agent with self-repair
python demo/run_agent.py --profile angry

# Evaluation harness
python demo/run_eval.py

# Prepare MELD manifest + benchmark
python scripts/prepare_meld.py --synthetic
python experiments/run_benchmark.py --split test

# Ablation experiments (synthetic or manifest-backed)
python experiments/run_ablation.py
```

### Example output

`examples/happy/output.json` (truncated):

```json
{
  "profile": "happy",
  "recognition": ["happy", "positive"],
  "evidence": [
  {
    "emotion": "happy",
    "modality": "face",
    "observation": "strongest action unit: lip-corner pull / smile (AU12)"
  }
  ],
  "strategy": "Mirror the positive tone and keep the interaction light and encouraging.",
  "audit_ok": true,
  "audit_coverage": 1.0
}
```

## Project Structure

```
.
├── emotiongpt/           # Core package
│   ├── encoders/         # ViViT, WavLM, OpenFace, subtitle
│   ├── fusion/           # Temporal alignment + cross-modal fusion
│   ├── rationale/        # Three-stage JSON + auditor
│   ├── longtail/         # Open-vocabulary emotion space
│   ├── models/           # MMProjector (fusion -> LLM soft prompts)
│   ├── training/         # QLoRA + smoke trainer
│   ├── eval/             # Harness + MER metrics (WAR/UAR/F1)
│   ├── agent/            # ReAct agent + tools
│   └── data/             # MELD/IEMOCAP loaders + synthetic
├── configs/              # default, pretrained, train_local_4080, train_cloud_a100
├── data/                 # emotion_vocab.csv, meld/manifest.json
├── demo/                 # Runnable demos
├── tests/                # Smoke tests
├── experiments/          # Ablation scripts + results
├── examples/             # Sample outputs and media
└── docs/                 # Design notes + failure taxonomy
```

## Evaluation

The evaluation harness (`emotiongpt/eval/harness.py`) reports:

| Metric | Description |
|--------|-------------|
| `WAR` | Weighted accuracy (overall classification accuracy) |
| `UAR` | Unweighted accuracy (macro-averaged per-class recall) |
| `weighted_f1` | Class-weighted F1 on emotion labels |
| `audit_pass_rate` | Fraction of rationales passing `audit_rationale()` |
| `evidence_coverage` | Recognised emotions with at least one evidence item |
| `hallucination_rate` | Evidence citing modalities not present in input |
| `oov_routing_accuracy` | Correct prototype assignment for OOV words |

An optional `LLMJudge` scores rationale quality on a rubric (coherence, evidence grounding, strategy usefulness). Failure modes are catalogued in [docs/failure_taxonomy.md](docs/failure_taxonomy.md).

## Training architecture

Frozen ViViT/WavLM/OpenFace/text encoders → trainable fusion + `MMProjector` → **soft-prompt prefix** prepended to Qwen `inputs_embeds` → 4-bit QLoRA on attention + MLP layers. Loss is causal LM on structured JSON targets with prompt tokens masked.

## Roadmap

- [x] Multimodal soft-prompt injection + QLoRA training path
- [x] MELD manifest loader + WAR/UAR/F1 benchmark harness
- [ ] Full MELD video download + ffmpeg audio extraction pipeline
- [ ] IEMOCAP manifest + benchmark numbers on cloud A100
- [ ] MER-UniBench / MER-Caption+ evaluation

## Acknowledgements

Design ideas draw on open-vocabulary multimodal emotion recognition research, including [OV-MER](https://openreview.net/pdf?id=Y8lfuSoqQz) and [AffectGPT](https://openreview.net/pdf?id=xmbdACI0xu) (ICML 2025). EmotionGPT is an **independent implementation** with its own pipeline, auditor, agent loop, and evaluation harness. The emotion vocabulary is derived from the public emotion-wheel format used in OV-MER benchmarks.

## License

Apache-2.0. Research use only. See [LICENSE](LICENSE).
