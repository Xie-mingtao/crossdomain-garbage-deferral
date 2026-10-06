# LODO run logits (D-41 reproducibility)

Copied from `artifacts/clf4r_lodo/runs/gcnet_eb3-s0lodo_hh/` — that directory is git-ignored
(it holds ~84 MB of checkpoints).

Why here: the run tree is excluded from version control, but `tools/eval_fusion.py` needs the
on-disk logits/embeddings to reproduce D-41 without the checkpoint.

**Protocol.** LODO = leave-one-domain-out. `household30` was excluded from train AND val, so every
`household30*` number produced from these files is a strict never-trained-domain measurement.

| file | content |
| --- | --- |
| `test_logits.npz` | coarse 4-class logits on `household30:test` (n=2332) |
| `test_embed.npz` | 1536-d pre-head pooled features, same rows |
| `val_logits.npz` | coarse logits on the held-out (non-household30) validation split |

Best non-household30 val macro-F1 during training: 0.9465 @ epoch 15 (see `log.json` in the run dir).

Re-export the ONNX with:

    python -m clf4.export_onnx --weights artifacts/clf4r_lodo/runs/gcnet_eb3-s0lodo_hh/best.pt --out artifacts/clf4r_lodo/models/gcnet_eb3v3-lodo.onnx
