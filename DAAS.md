# Difficulty-Aware Audio Sample Selection (DAAS)

A training-only experimental extension of IMG's audio gate, compatible with
Gaussian-CDL. DAAS is a proposed loss-gap calibration, not the original DSS
algorithm or a proven estimate of audio relevance.

## Rule

Let A and V be the per-sample audio and visual start+end localization CE,
and N be the number of valid *video* temporal positions (both localization
heads use the same video mask). The original audio pseudo-score is
r = sigmoid((V-A)/T). Original boola is 1 iff r > theta, or, equivalently
in real arithmetic, A-V < kappa0 = T * log((1-theta)/theta).

DAAS uses D = V - 2*log(N) as a length-adjusted visual difficulty proxy;
2*log(N) is the start+end CE of uniform predictions. D is not a ground-truth
difficulty or an audio-noise label. For every completed training epoch:

1. Group its samples with N>1 by D quantiles (default 4 groups; ties are
   not split, identical cuts are merged).
2. Compute the global median mu_G of A-V and the group median mu_k.
3. Freeze cuts and shifts for the entire next training epoch:
   shift_k = clip(alpha*(mu_k-mu_G), -max_shift, +max_shift).

Current samples are assigned using current detached D and those frozen cuts.
Sparse groups (< min_group_size previous samples) and N=1 use zero shift.
For the first warmup_epochs epochs and whenever no previous stats exist,
use the original gate. The selector sees only training batches.

Adjusted score: r_adj = sigmoid((V-A+shift_k)/T);
boola = I(r_adj > theta), equivalently A-V < kappa0+shift_k.
The strict lower threshold and upper clipping (r_adj > 1-theta -> 1) remain
as in IMG. Zero shift follows the original exp-ratio computation, with a
stable sigmoid fallback if the original denominator overflows/underflows.

The same adjusted score defines the AIP BCE target and boola. The latter
controls audio-only CE, CDL, saliency and KD exactly as in existing IMG.
Visual/AV supervision is never gated. DAAS adds no model parameters and
does not change inference or checkpoint format. Audio may still contribute
via the AV branch even when its audio-only losses are gated out.

This is a relative correction anchored at the original IMG threshold, not
a uniform audio/visual prior or a fixed keep-rate constraint. It may either
retain or remove samples. Group median differences could reflect actual
audio quality rather than bias; improved localization is a hypothesis that
must be tested. Do not interpret 'rescued' as verified clean audio.

## Charades-IV2

Preserve the validated Gaussian-CDL setting and all baseline hyperparameters;
use a new name/path. DAAS and DMIL MDA/CCS are mutually exclusive. Without
--daas, the existing training path is untouched.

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
  --model_name IMGDAAS0515 --model_dir experiments/daas/charades_iv2/checkpoints \
  --daas --daas_groups 4 --daas_alpha 0.5 --daas_max_shift 1.0 \
  --daas_warmup_epochs 5 --daas_min_group_size 32
```

Default Charades T=3, theta=0.2, kappa0=3*log(4)=4.15888.
With the proposed max_shift=1, the per-group gap threshold stays within
[3.15888, 5.15888]. First 5 epochs collect statistics with zero shift;
epoch 6 first uses epoch 5's snapshot. All hyperparameters are candidate
settings, not tuned or validated. Compare with the same Gaussian-CDL command
without the DAAS flags and with a distinct model name/directory.

## Diagnostic logs

Every epoch prints DAAS epoch with active, raw_a, adjusted_a, raw_keep,
final_keep, rescued (raw rejected -> adjusted kept), suppressed (raw kept ->
adjusted rejected), and samples. Rates are computed on the same current
DAAS-trained model, not on a separately trained baseline.
DAAS groups prints the previous global median and frozen cuts; each DAAS group
line reports the previous count, previous median gap, current count, signed
threshold shift, effective kappa, and raw/final keep rate. Group indexes start
at 0 (lowest D). Group logs omit single-clip samples; overall logs include all.
The corresponding scalar summaries are in TensorBoard under daas/*.

Checkpoint selection and evaluation are unchanged from IMG: main.py evaluates
test_loader and saves the best R1@0.7, so use independent validation for
paper-quality hyperparameter/model selection. Like DMIL, this selector has
no cross-process resume state (the current training code has no resume path).

## Tests

```bash
python -m unittest discover -s tests -p 'test_daas.py' -v
```

Tests cover previous-epoch isolation, warmup, bidirectional correction,
quantile ties, sparse groups, length normalization, batch order, single
clips, degenerate inputs, baseline BCE/mask equivalence, real mask and
gradient isolation, and overflow safety. PyTorch-specific tests skip if
PyTorch is absent. Real Charades-IV2 GPU training is needed to establish
effectiveness.
