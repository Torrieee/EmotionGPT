# Contributing

Thank you for your interest in EmotionGPT.

## Development Setup

```bash
git clone https://github.com/Torrieee/EmotionGPT.git
cd EmotionGPT
conda env create -f environment.yml
conda activate emotiongpt
pip install -e ".[dev]"
```

## Running Tests

```bash
python tests/test_smoke.py
```

On Windows with conda:

```powershell
.\scripts\run_tests.ps1
```

All nine smoke tests should pass on CPU without optional pretrained dependencies.

## Code Style

- Keep modules focused: encoders, fusion, rationale, training, eval, and agent are separate packages
- Prefer deterministic CPU fallbacks so CI and local dev work without GPU
- Add or update smoke tests when introducing new public APIs

## Pull Requests

1. Fork the repository and create a feature branch
2. Ensure `python tests/test_smoke.py` passes
3. Describe the change and link any related issue
4. Keep commits focused; squash if helpful before merge

## Reporting Issues

Include Python version, OS, command run, and full traceback. For model-weight issues, note whether `use_pretrained` is enabled and which GPU/driver you use.
