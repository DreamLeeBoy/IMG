# gaussian-test: region-supervised cross-attention predictor

This branch replaces the original `ConditionedPredictor` start/end classifiers.
All three branches (AV, V, A) use their time-aligned features as queries and
`querya_features` as text keys, with distinct temporal and text masks.

## Training and decoding

- Raw predictor attention scores have shape `[B, H, T, Q]`. Each valid head,
  time and text cell inside the inclusive ground-truth interval is supervised
  with target 1; valid cells outside are target 0. Use masked
  `BCEWithLogitsLoss`, averaging per sample. Padding never enters the loss.
- There are no learned Start/End heads. The old boundary CE, Gaussian/Uniform
  CDL and boundary KD objectives are not used. IMG's existing saliency and
  importance-aware audio weighting/GA loss remain enabled. `--w_cdl` and
  `--kl_lamb` must both be 0; older Gaussian-CDL grid scripts are not suitable
  for this branch.
- At inference, compute a softmax along the valid **time axis** for each
  head and text token, then average over heads and valid text tokens. For a
  video of N valid frames, the anchor A is the mean of the original temporal
  indices of all frames with P(t) > 1/N. If no frame exceeds that threshold,
  use the mean index of the valid frames.
- Left candidates are t <= floor(A); right candidates are t >= ceil(A). An
  integral anchor belongs to both sides (including the single-frame case).
  For example, one-based frames 1 and 4 above threshold in a five-frame video
  yield A = 2.5, left [1,2] and right [3,4,5].
- Each side scores every split b by the two-anchor cosine sum
  `sum_{i=2..b} cos(v_1,v_i) + sum_{j=b+1..n} cos(v_n,v_j)` on that side.
  `v_i` is the unnormalized raw attention-score row, with all heads and valid
  text positions flattened. The first argmax on each side is the predicted
  boundary (no extra +/-1 offset). Zero-vector cosines are treated as zero.
- The training target is applied to `sigmoid(scores)` by BCE; raw logits are
  not forced to equal 0/1 or to be exactly identical. The cosine decoder uses
  raw scores. The anchor decoder is not a differentiable training objective.

Run with a separate default model name (`IMG_AttentionRegion`), so prior
checkpoints are not overwritten. Old checkpoints cannot be loaded strictly
into the new predictor; train a new model first.

```bash
python main.py --task charades --visual_features i3d --mode train --gpu_idx 0
python main.py --task charades --visual_features i3d --mode test --gpu_idx 0
python -m unittest tests.test_attention_region
```

The original data splits and model-selection protocol are unchanged; in
particular, the existing training routine evaluates on `test_loader` and
selects checkpoints using its score. Establish a separate validation split
before using this protocol for an unbiased final test result.

---

## Legacy instructions for the original branches

The following historical commands describe the old predictor/CDL code, not
`gaussian-test`.

<div align="center">
cd /data/IMG_rebuild




# 丢弃 main.py 的本地修改
git restore main.py

# 切换到新分支
git switch feature/uniform-cdl

# 更新到远程最新版本
git pull --ff-only origin feature/uniform-cdl

# 验证
git status


# 脚本运行
cd /data/IMG_rebuild

mkdir -p logs

LOG_FILE="/data/IMG_rebuild/logs/uniform_cdl_$(date +%Y%m%d_%H%M%S).log"

nohup env \
    W_CDL=1.0 \
    GPU_IDX=0 \
    PYTHON_BIN="$CONDA_PREFIX/bin/python" \
    bash run_img_uniform_cdl_seed0515.sh \
    > "$LOG_FILE" 2>&1 < /dev/null &

PID=$!

echo "$PID" > /data/IMG_rebuild/logs/uniform_cdl.pid

echo "PID: $PID"
echo "LOG: $LOG_FILE"

## Training

Baseline training (CDL disabled):

```bash
python main.py --task charades --mode train --gpu_idx 0 --w_cdl 0.0
```

Train IMG with the paper's Uniform Complementary Dissimilarity Loss (CDL):

```bash
python main.py --task charades --mode train --gpu_idx 0 --w_cdl 1.0
```

The default `--w_cdl` is `0.0` to keep existing baseline runs unchanged. Set it to
`1.0` to enable the Uniform CDL objective (the default weight used by the official
CDL ImageNet example); other non-negative values can be used for ablations.

For each of IMG's audiovisual, visual, and audio localization heads, Uniform CDL is
computed independently for the start and end logits and added to the original
cross-entropy objective:

```
L_total = L_IMG + w_cdl * (L_CDL_start + L_CDL_end)
```

IMG uses variable-length video sequences within a padded batch. The implementation
therefore normalizes the one-cold target over each sample's valid temporal positions
only; padded positions are excluded from the complementary softmax and loss. The
audio-head CDL retains IMG's existing importance-aware `boola` weighting, matching
the audio-head CE/KD training path. All original IMG losses and model components
remain enabled.

Run the unit tests for the loss implementation with:

```bash
python -m unittest tests.test_uniform_cdl
```

## Inference


```bash
python main.py --task <charades|activitynet|charadesAM> --mode test --gpu_idx <GPU INDEX>
```

Change the config `model_name` in `main.py` to the model_name of `your checkpoint`.




