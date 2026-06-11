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

### Optional: pretrained backbones (GPU)

```bash
pip install transformers peft accelerate soundfile pyyaml
python demo/run_pipeline.py --profile happy --config configs/pretrained.yaml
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

# Train fusion adapter (CPU proxy LM or real weights)
python -m emotiongpt.training.train_adapter

# Generate example media files, then run on disk
python scripts/prepare_examples.py
python demo/run_real_sample.py --profile happy

# Ablation experiments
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
│   ├── training/         # Adapter + LoRA trainer
│   ├── eval/             # Harness + LLM-as-judge
│   ├── agent/            # ReAct agent + tools
│   └── data/             # Synthetic samples + media I/O
├── configs/              # default.yaml, pretrained.yaml
├── data/                 # emotion_vocab.csv (~1.2k words)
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
| `audit_pass_rate` | Fraction of rationales passing `audit_rationale()` |
| `evidence_coverage` | Recognised emotions with at least one evidence item |
| `hallucination_rate` | Evidence citing modalities not present in input |
| `recognition_f1` | Macro-F1 on emotion labels |
| `oov_routing_accuracy` | Correct prototype assignment for OOV words |

An optional `LLMJudge` scores rationale quality on a rubric (coherence, evidence grounding, strategy usefulness). Failure modes are catalogued in [docs/failure_taxonomy.md](docs/failure_taxonomy.md).

## Roadmap

- [ ] Enable `use_pretrained: true` on GPU for ViViT / WavLM / Qwen2.5 end-to-end inference
- [ ] Fine-tune fusion adapter + LoRA on MER-Caption+ or custom labelled data
- [ ] Replace synthetic eval set with 50+ real MER samples for meaningful ablation
- [ ] Publish benchmark numbers on MER-UniBench-style tasks

## Acknowledgements

Design ideas draw on open-vocabulary multimodal emotion recognition research, including [OV-MER](https://openreview.net/pdf?id=Y8lfuSoqQz) and [AffectGPT](https://openreview.net/pdf?id=xmbdACI0xu) (ICML 2025). EmotionGPT is an **independent implementation** with its own pipeline, auditor, agent loop, and evaluation harness. The emotion vocabulary is derived from the public emotion-wheel format used in OV-MER benchmarks.

## License

Apache-2.0. Research use only. See [LICENSE](LICENSE).
