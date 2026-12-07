"""La-JEPA-style policy, reimplemented from the paper (Clémente et al., arXiv 2611.08156v2; official code unreleased).

A compact world-action model trained from scratch in the feature space of a frozen V-JEPA 2.1 ViT-L encoder: a World
DiT over observation and future-feature tokens and an Action DiT over the action chunk, trained jointly with flow
matching on future features and actions; only actions are generated at inference. See docs/07_lajepa_reimplementation.md for what follows
the paper and what was chosen here where the paper is silent or the 8 GB GPU forces a smaller setting.

Runs in .venv-lajepa (torch 2.7.1 cu128, timm, transformers 4.49). V-JEPA 2.1 code: third_party/vjepa2 (MIT).
"""
