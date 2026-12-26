# Epoch/batch loss calibration + NCAL-inspired audio sample reselection

Training-only experimental extension of IMG, motivated by the user's
observation that hard audio samples may need later learning opportunities
and by Goel et al., [Reliable Active Learning from Unreliable Labels via
Neural Collapse Geometry](https://arxiv.org/abs/2510.09740) (NCAL-R).
This is **not** a reproduction of NCAL-R: IMG has temporal supervision
rather than newly acquired classification labels.

## 1. Mean-loss calibration (independent flag)

Use per-sample raw audio and visual Start+End CE, A and V. Compute means
over **all** observations of the previous completed training epoch, not
only previously selected samples. For each sample use current batch means
excluding that sample (leave-one-out); for a singleton batch fall
back to the previous epoch means. For modality m:

    ref_m = (1-lambda) * previous_epoch_mean_m + lambda * leave_one_out_mean_m
    r_m = loss_m - ref_m

The signed shift in raw CE units is

    w = 1 if r_a*r_v <= 0 else 0.5
    shift = clip(-alpha*w*r_a, -max_shift, +max_shift)
    score = sigmoid((V-A+shift)/T)

This keeps the original IMG strict lower threshold and upper label clipping.
Both the AIP pseudo-label and normal boola use this score. Zero shift
retains IMG's original exp-ratio (with a stable overflow fallback).
No uniform audio/visual prior is imposed. Raw loss means can still be
affected by variable clip lengths or actual audio quality; this is a
candidate reliability heuristic, not a verified noise estimator. Before
the first full previous epoch or during warmup, shift=0.

## 2. Late reselection (independent flag)

Every probe interval after probe_start, evaluate the **original TRAIN split**
in stable order, using a single frozen model state (eval/no_grad). The two
IMG model variants expose an opt-in audio_probe forward path after
query-conditioned at_features, returning those features and their
audio-only boundary logits. No new parameters, ordinary forward or
inference changes. Probe RNG and training mode are restored afterward.

For every train query pool by true inclusive start/end indices:

- one mean of valid in-interval audio-text features (foreground);
- one mean of valid out-of-interval audio-text features (background).

Padding is excluded. A query without both groups or with nonfinite/zero-norm
means is excluded from geometric scoring, not from normal gating or
rotation. Equal query weights avoid domination by interval length.

References are currently normally selected samples from the training
epoch just completed, evaluated with the same frozen model as all
candidates. Candidate samples are last-epoch rejected queries; their
actual normal gate is re-evaluated on every subsequent training batch.

For a rejected query i, update both reference means with its corresponding
query mean. Define CMA as cosine between the two means and

    G_i = CMA_before - CMA_after

This is the signed separation-gain adaptation of CMAP, **opposite** to
NCAL-R's after-minus-before sign. Higher G means a relatively larger
decrease in cosine similarity; it is not proof of clean audio or a causal
contribution to AV localization. All finite candidates can be ranked, even
if G is negative. FF is adapted from label changes to the recent mean
1-IoU of the decoded audio intervals at successive checkpoints (inclusive
clip bins; same sample/clip grid, no ground truth in FF). Missing/invalid
interval history is excluded from geometric ranking.

Use equal weights on z-scored G and FF, standardized over eligible
remaining rejected candidates. The geometry ranking is allowed only when:

- sufficient valid normally selected reference samples exist;
- fixed-anchor within/between scatter-ratio and cosine separation metrics
  satisfy the configured conservative stability proxy across recent probes;
- at least two interval snapshots exist.

The anchor is frozen from the first sufficiently large normal reference
pool, so later diagnostic comparisons use the same sample IDs.
Ratio = average within-class squared scatter / squared distance between
the foreground and background means. Separation = 1-cos(means).
Default: 3 snapshots, separation >= .05 at each, relative ratio range <= .2,
latest ratio not more than 20% above first valid ratio. This is an
operational **NC-inspired proxy**, not evidence of full Neural Collapse.
If it never passes, geometry ranking stays off; training does not crash
and the late rotating quota remains available.

Starting after completed epoch nc_explore_start (default 40), schedule
ceil(nc_probe_fraction * rejected_count) queries at most per refresh.
Reserve ceil(nc_rotation_fraction * budget) slots for the oldest waiting
queries (time since normal audio CE or a trial, ID order breaks ties).
If geometry is ready, rank other valid candidates for remaining slots.
If not, only schedule the reserved rotating quota. A plan is frozen until
the next probe; on each batch a planned query is tried **only** if the
current normal selector still rejects it. There is no permanent blacklist.
Finite budgets do not guarantee every rejected query will be tried by
epoch 100. A trial that later passes normal selection receives complete
normal supervision again.

## 3. Loss routing

Normal boola is unchanged in meaning: full audio CE, CDL, KD, and saliency.
For scheduled, still rejected samples, add only

    L_explore = nc_explore_weight * sum(trial_mask * L_audio) / batch_size

Use the full batch denominator so the small coefficient cannot cancel when
all samples are trials. Do not send the probe mask into audio CDL, saliency
or KD. Skip AIP BCE for that trial (rather than training a negative gate or
fabricating a positive pseudo-label). Other AIP BCE terms are unchanged.
Visual and audio-visual supervision are never gated. As in original IMG,
the audio branch can still receive gradients via AV fusion.

No new model weights or checkpoint format changes. Selector state and
history are per-run; no cross-process resume is supported by existing IMG.
Existing test-time checkpoint selection is unchanged; use an independent
validation set for rigorous paper-quality checkpoint/hyperparameter selection.

## Charades-IV2 command (both parts; 100 epochs)

Use the user's validated Gaussian-CDL weights. Preserve baseline training
hyperparameters and use a new output path. Do not enable DAAS/MDA/CCS with
either new switch.

```bash
python -u main.py \
  --task charades --visual_features iv2 --save_dir datasets \
  --word_dim 300 --char_dim 50 --dim 128 --num_heads 8 --drop_rate 0.2 \
  --epochs 100 --batch_size 16 --init_lr 0.0005 --clip_norm 1.0 \
  --warmup_proportion 0.0 --warm_epoch 20 \
  --layers 3 --event_num 3 --slot_layers 3 --max_n 2 \
  --ia_lamb 5 --sa_lamb 0.5 --kl_lamb 10 --lamb 1 --cons_lamb 1 \
  --w_cdl 1.0 --cdl_type gaussian --gaussian_sigma 0.1 \
  --mode train --gpu_idx 0 --seed 515 \
  --model_name IMGMeanNC0515 --model_dir experiments/mean_nc/charades_iv2/checkpoints \
  --loss_calibration --loss_calibration_lambda 0.25 \
  --loss_calibration_alpha 0.5 --loss_calibration_max_shift 1.0 \
  --loss_calibration_warmup_epochs 5 \
  --nc_reselect --nc_probe_start 20 --nc_probe_every 5 --nc_explore_start 40 \
  --nc_history 4 --nc_stability_window 3 --nc_stability_tol 0.2 \
  --nc_min_reference 32 --nc_min_separation 0.05 \
  --nc_probe_fraction 0.05 --nc_rotation_fraction 0.2 --nc_explore_weight 0.1
```

Ablations (use different experiment names/paths):
- Neither switch: exact original Gaussian-CDL training path.
- loss_calibration only: epoch/batch mean calibration, no extra probes.
- nc_reselect only: original IMG normal mask and late exploration.
- Both: combined proposal.

All settings are candidates; no accuracy improvement has been established.
Probe epochs incur an extra training-split forward pass up to audio prediction (bypassing AV fusion).

## Logs

"Audio select epoch" includes previous/current visual/audio loss means,
original/adjusted pseudo-scores and keep rates, rescued/suppressed counts,
planned/actual exploration counts, count of previous trials that returned
to normal supervision, and the maximum waiting age among rejected samples.
"never_audio_ce" counts samples with no normal or trial audio CE yet (not
zero AV gradient). "explored_to_normal" is descriptive, not causal evidence.
"NC probe epoch" includes geometry_ready, diagnostic ratio and separation,
reference/anchor counts, snapshot count, pending budget, rotating and
geometric trial counts, mean selected signed gain and FF. A ratio of NaN
indicates undefined geometry, which cannot enable geometric ranking.

Normal mask decisions and snapshot selection never use evaluation labels or
metrics. Current trainer still evaluates test_loader for checkpoint selection.

```bash
python -m unittest discover -s tests -p 'test_audio_reselect.py' -v
```

NumPy tests cover calibration, all-sample means, leave-one-out, stability,
CMAP sign, interval IoU, fixed anchor, fair rotation, late activation and
sample IDs. PyTorch tests cover detached pseudo-targets, masked AIP BCE,
bounded CE gradients, all-trial case and numerical stability; skipped if
PyTorch is not installed. Real GPU training with the user's data is required.
