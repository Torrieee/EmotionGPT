# EmotionGPT Failure Taxonomy

| Type | Detection | Example | Repair |
|------|-----------|---------|--------|
| broken_chain | recognition emotion has no evidence | fear recognised but no fear evidence | add evidence from available modality |
| hallucinated_modality | evidence.modality not in provided set | smell modality cited | remove invalid evidence |
| dangling_evidence | evidence emotion not in recognition | anger evidence but anger not recognised | add to recognition or remove evidence |
| empty_strategy | strategy field empty | stage 3 missing | fill from STRATEGY_BANK |
| over_confident | many emotions, low coverage | 3 emotions, 1 evidence | increase evidence or reduce recognition |

Run `python demo/run_case_study.py` for side-by-side examples.
