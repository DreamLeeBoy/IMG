# IMG-CMSA: Cross-Modal Semantic Alignment

This branch adapts **Constrained Decoupling and Distribution Sampling (CDDS)**,
[Ma et al., arXiv:2603.05566](https://arxiv.org/abs/2603.05566), to the original
IMG video moment retrieval task. It is an experimental adaptation, not a
faithful reproduction of the image-text retrieval method or a reported improvement.

## Placement and task adaptation

Both `IMGNet` (I3D/GloVe) and `IMGNet4VLM` (CLIP+SF or InternVideo2) use the
same optional `CMSA` block. After the stream encoders and V/A self-attention,
but before V-Q and A-Q cross-attention, the four aligned-size streams
(V, A, Qv, Qa; default hidden size 128) pass through independent shared-encoder,
dual-Transformer-decoder splitters. Training applies Gaussian perturbations
and averages decoded outputs. The residual gate
`mixed = raw + sigmoid(gate) * (semantic - raw)` starts with gate logit -2,
so audio-/video-specific information need not be discarded. Padding is excluded.

The original V-Q / A-Q attention, CQ fusion, saliency, audio reliability
predictor, local/event/global fusion, temporal start/end heads, and IMG
training objectives remain in place.

### Training-only CMSA alignment

* Use annotated positive temporal positions (`h_labels & video_mask`) rather
  than every clip. Only valid query tokens are selected.
* Independently compute visual-text and audio-text feature-column similarities.
  Gaussian means/variances approximate marginal KL; use exp(-KL), an adaptive
  per-row cutoff in that same score space, a configurable neighbor cap, and
  normalized weights. Always retain at least the strongest neighbor.
* Preserve empirical percentile rank, interpolate the sorted target column,
  and aggregate weighted mapped features (ties and unequal sequence lengths
  are handled). Bidirectional targets are detached; they require no gradients
  through rank selection. Each stream receives its own gradients.
* Contrast a semantic token with its same-position bridge and contrast pooled
  sample embeddings; exclude other queries from the same video as negatives.
* Align A-Qa only for samples accepted by IMG's existing detached `boola`
  audio reliability decision. If none qualify, skip this pair's semantic /
  cross reconstruction loss. Modal and original reconstruction regularizers
  still apply to all valid tokens.
* Minimize within-stream modal dispersion (a nonnegative variance penalty,
  rather than minimizing the sign-ambiguous exp(-KL) in the CDDS paper).
  Reconstruct original input with semantic + modal and bridge + modal features
  using learned per-dimension weights and stop-gradient reconstruction targets.

The training objective is

```
L = L_IMG + cmsa_weight * ramp *
    (semantic_weight * L_sem + modal_weight * L_modal
     + recon_weight * L_rec + cross_weight * L_cross)
```

The auxiliary objective uses a linear ramp over the first five epochs by
default. TensorBoard logs the individual CMSA losses. At inference CMSA
uses only the semantic decoder and gated residual path; no GT label,
quantile sampling, modality decoder, or extra forward return is needed.

## Run

Use the repository's original environment and prepare features as documented
in the root README. CMSA is opt-in; without `--cmsa`, the original architecture
and checkpoint parameter names remain unchanged.

```bash
# Charades-STA / I3D (baseline-equivalent flags can be supplied)
python main.py --task charades --visual_features i3d --mode train --gpu_idx 0 \
    --seed 515 --cmsa --model_name IMG-CMSA

# ActivityNet Captions / I3D
python main.py --task activitynet --visual_features i3d --mode train --gpu_idx 0 \
    --seed 515 --cmsa --model_name IMG-CMSA

# Charades-STA / CLIP+SF
python main.py --task charades --visual_features clip+sf --mode train --gpu_idx 0 \
    --seed 515 --cmsa --model_name IMG-CMSA

# Charades-STA / InternVideo2
python main.py --task charades --visual_features iv2 --mode train --gpu_idx 0 \
    --seed 515 --cmsa --model_name IMG-CMSA

# Inference (use the same task, feature, model name and suffix as training)
python main.py --task charades --visual_features i3d --mode test --gpu_idx 0 \
    --cmsa --model_name IMG-CMSA
```

The default model name changes from IMG to IMG-CMSA when CMSA is enabled,
avoiding an accidental overwrite of original IMG checkpoints. For the original
baseline omit `--cmsa` and use `--model_name IMG`. A checkpoint trained without
CMSA cannot be strictly loaded into a CMSA-enabled model.

## Parameters / starting points

| Flag | Default | Purpose |
|---|---:|---|
| `--cmsa_weight` | 0.1 | Total auxiliary weight (try 0.01, 0.05, 0.1, 0.2) |
| `--cmsa_semantic_weight` | 1.0 | Semantic bridge contrastive/cosine loss |
| `--cmsa_modal_weight` | 0.1 | Within-stream variance |
| `--cmsa_recon_weight` | 1.0 | Original reconstruction |
| `--cmsa_cross_weight` | 0.5 | Bridge reconstruction |
| `--cmsa_noise_std` | 0.05 | Training perturbation strength |
| `--cmsa_noise_samples` | 2 | Perturbed decodes per stream |
| `--cmsa_neighbors` | 8 | Maximum number of related dimensions |
| `--cmsa_threshold` | 0.5 | Standard deviation multiplier for row threshold |
| `--cmsa_temperature` | 0.1 | Contrastive temperature |
| `--cmsa_warm_epochs` | 5 | Auxiliary loss warm-up epochs (0 disables ramp) |

These defaults are starting points, not tuned results. Suggested ablations:
baseline (no CMSA), split/residual only (`--cmsa_weight 0`), no modal penalty
(`--cmsa_modal_weight 0`), no bridge reconstruction
(`--cmsa_cross_weight 0`), no reconstruction losses (both reconstruction
weights 0), and no Gaussian perturbation (`--cmsa_noise_std 0`).
Compare R@1 IoU=0.3/0.5/0.7 and mIoU with matched splits, features, seed, epochs
and baseline hyperparameters. The original dataset and evaluator are unchanged.
Note that the upstream training loop chooses checkpoints using test_loader,
not val_loader. For a publication-quality experiment, use a separate
validation protocol for model/hyperparameter selection and evaluate the
held-out test set only afterward; do not tune CMSA on the test set.

## Validation status

```bash
python -m py_compile model/cmsa.py model/IMGNet.py main.py tests/test_cmsa.py
python -m unittest discover -s tests -v
```

The tests exercise both IMG model variants, training/backpropagation, padding,
singletons/ties, all-rejected audio supervision, identical initialization of
original parameters with CMSA enabled, and strict enabled checkpoint loading.
The implementation was syntax-checked; the PyTorch tests and full dataset
training still need to be run in the project's environment (PyTorch and data
features were unavailable in the editing environment).

The Gaussian KL estimator, bounded neighbors, empirical interpolation,
gated residuals, moment supervision and explicit audio reliability gating
are design choices for IMG, not claims that CDDS guarantees identifiability
or that performance will improve. The marginal similarity is only a proxy
for related semantics. Compute time and memory should be measured experimentally.
