"""Smoke tests for EmotionGPT. Run:

    python tests/test_smoke.py
    python -m pytest tests/ -q
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from emotiongpt.config import load_config, default_config_path
from emotiongpt.pipeline import EmotionReasoningPipeline
from emotiongpt.rationale import parse_rationale, audit_rationale
from emotiongpt.longtail import OVEmotionSpace
from emotiongpt.agent import EmotionAgent
from emotiongpt.eval import EvalHarness, LLMJudge
from emotiongpt.data.synthetic import make_sample


def _cfg():
    return load_config(default_config_path())


def test_pipeline_runs_and_audits_clean():
    pipe = EmotionReasoningPipeline(_cfg())
    res = pipe.run(make_sample("happy"))
    assert res.rationale.recognition
    assert res.fused_shapes
    counts = {tuple(s) for s in res.fused_shapes.values()}
    assert len(counts) == 1, f"streams not aligned: {res.fused_shapes}"
    assert res.audit.ok, f"clean sample should pass audit: {res.audit.issues}"


def test_profiles_change_recognition():
    pipe = EmotionReasoningPipeline(_cfg())
    happy = pipe.run(make_sample("happy")).rationale.recognition
    sad = pipe.run(make_sample("sad")).rationale.recognition
    assert happy != sad


def test_audit_detects_hallucinated_modality():
    bad = '{"recognition":["happy","fear"],' \
          '"evidence":[{"emotion":"happy","modality":"face","observation":"smile"},' \
          '{"emotion":"anger","modality":"smell","observation":"x"}],"strategy":""}'
    report = audit_rationale(parse_rationale(bad), ["face", "text", "audio"])
    assert not report.ok
    joined = " ".join(report.issues)
    assert "fear" in joined
    assert "smell" in joined


def test_longtail_space_routes_oov():
    space = OVEmotionSpace(num_clusters=12, embed_dim=64, seed=42).build()
    assert len(space.prototypes) == 12
    a = space.assign("bittersweet")
    assert 0 <= a.cluster_id < 12
    exp = space.explain_assignment("bittersweet")
    assert "prototype" in exp and "reason" in exp
    before = len(space.vocab)
    space.add_word("doomscroll-dread")
    assert len(space.vocab) == before + 1


def test_agent_runs_and_succeeds():
    agent = EmotionAgent(_cfg())
    trace = agent.run(make_sample("happy"))
    assert trace.success
    assert len(trace.steps) >= 3


def test_eval_harness_runs():
    report = EvalHarness(_cfg()).run(["happy", "sad", "angry"])
    assert report.n_samples == 3
    assert 0.0 <= report.audit_pass_rate <= 1.0


def test_llm_judge_scores():
    pipe = EmotionReasoningPipeline(_cfg())
    res = pipe.run(make_sample("happy"))
    js = LLMJudge().score(res.rationale, res.audit, list(res.encoders.keys()))
    assert 0.0 <= js.overall <= 1.0


def test_real_sample_from_files():
    import os
    root = os.path.join(os.path.dirname(os.path.dirname(__file__)), "examples", "happy")
    if not os.path.isdir(root):
        return  # skip if examples not prepared
    from emotiongpt.data.media_io import build_sample_from_files
    sample = build_sample_from_files(
        video_pt=os.path.join(root, "video.pt"),
        audio_wav=os.path.join(root, "audio.wav"),
        face_csv=os.path.join(root, "openface.csv"),
        subtitle_txt=os.path.join(root, "subtitle.txt"),
    )
    res = EmotionReasoningPipeline(_cfg()).run(sample)
    assert res.audit.ok


def test_training_one_step():
    from emotiongpt.training import AdapterTrainer
    from emotiongpt.training.dataset import EmotionTrainDataset, collate_batch
    trainer = AdapterTrainer(_cfg(), smoke=True)
    batch = collate_batch([EmotionTrainDataset()[0]])
    loss = trainer.train_step(batch)
    assert loss >= 0.0


def test_mm_projector_shape():
    import torch
    from emotiongpt.models.mm_projector import MMProjector
    proj = MMProjector(input_dim=768, llm_hidden=1536)
    x = torch.randn(32, 768)
    y = proj(x)
    assert y.shape == (32, 1536)


def test_meld_manifest_dataset():
    import os
    manifest = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "data", "meld", "manifest.json")
    if not os.path.isfile(manifest):
        return
    from emotiongpt.data.meld import MELDDataset
    ds = MELDDataset(manifest, split="train")
    assert len(ds) > 0
    sample, target, label = ds[0]
    assert sample.subtitle is not None
    assert "recognition" in target
    assert label


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {fn.__name__}: {e}")
        except Exception as e:
            failed += 1
            print(f"ERROR {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
