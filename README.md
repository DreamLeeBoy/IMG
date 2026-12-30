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




## Temporal Drainage (original loss, without distance weights)

The original [Drainage](https://arxiv.org/abs/2512.03182) objective is
available independently of Gaussian-CDL. Start and end each have one
additional learned uncertainty logit in every AV, visual, and audio branch.
The training probability distribution contains all valid temporal nodes
and this extra node. The non-target mass is the **unweighted** sum over
valid temporal positions excluding the true boundary, with no bandwidth
or temporal distance in Drainage:

```
L = log(1 + alpha * (p_d + p_J) / p_t + beta * p_J / p_d)
```

The extra logits are separate from the real temporal logits. Gaussian-CDL
uses only the original temporal logits, excludes the extra nodes from
both its complementary targets and its negative-logit softmax, and
continues to exclude padding. Decoding likewise uses only real times.

```bash
# Original Drainage alone
python -u main.py --task charades --visual_features i3d --mode train --gpu_idx 0 --seed 515 \
    --w_drainage 1.0 --w_cdl 0 --suffix drainage_only

# Original Drainage + Gaussian-CDL
python -u main.py --task charades --visual_features i3d --mode train --gpu_idx 0 --seed 515 \
    --w_drainage 1.0 --drainage_alpha 1.0 --drainage_beta 1.0 \
    --cdl_type gaussian --gaussian_sigma 0.3 --w_cdl 2.0 --suffix drainage_gaussian_cdl
```

`--w_drainage 0` (default) disables the new loss. Values in (0,1)
interpolate CE and Drainage; 1 replaces the boundary CE. Both
`--drainage_alpha` and `--drainage_beta` default to 1.0. The original
CE still drives `labela`/`boola`; saliency, KD, IA, and fusion are unchanged.
Evaluation writes `<task>-<visual_features>-drainage-eval.csv` with
six drainage probabilities, six normalized boundary error means, and
their Pearson correlations. Without an explicit suffix, checkpoints/logs
are isolated under a `_drainage` experiment directory.

```bash
python -m unittest tests.test_drainage
```

The previously implemented Gaussian-weighted Drainage remains available
only as a separate legacy experiment via `--w_gdrainage`, to reproduce
earlier results. Do not enable both Drainage variants in one run.

## Legacy Gaussian distance-aware Drainage (GDrainage)

Experimental extension of [Drainage](https://arxiv.org/abs/2512.03182).
Each AV, visual and audio boundary head (start/end) has its own learnable
sample-level drainage logit. The original temporal logits remain unchanged
in shape; padded positions and the drainage node are excluded during moment
decoding. The original CE remains the `labela`/`boola` supervision signal,
and the new audio boundary loss follows the same `boola` mask.

```bash
# Standalone GDrainage (CE replacement, no complementary loss)
python main.py --task charades --visual_features i3d --mode train --gpu_idx 0 --seed 515 \
    --w_gdrainage 1.0 --gdrainage_sigma 0.1 --w_cdl 0 --suffix gdrainage

# GDrainage + Gaussian-CDL (match your baseline's CDL bandwidth and weight)
python main.py --task charades --visual_features i3d --mode train --gpu_idx 0 --seed 515 \
    --w_gdrainage 1.0 --gdrainage_sigma 0.1 \
    --cdl_type gaussian --gaussian_sigma 0.1 --w_cdl 1.0 --suffix gdrainage_gaussian_cdl
```

`--w_gdrainage 0` (default) adds no heads and uses the original boundary CE.
Values in (0,1) interpolate CE and GDrainage; 1 replaces the boundary CE
without adding a duplicate CE term. `--gdrainage_alpha` and
`--gdrainage_beta` default to 1. Gaussian weights use normalized valid
video length and are not normalized across classes. The CDL objective,
fusion gate, warm-up, and saliency/distillation losses remain unchanged.
The displayed sigma is a starting experiment, not a validated optimum.

Evaluation saves `<task>-<visual_features>-gdrainage-eval.csv` in the
experiment's model directory, with six mean drainage probabilities, six
mean normalized decoded boundary errors, and Pearson correlations between
the two (blank if undefined). With `--save_predictions`, per-example
drainage probabilities and errors are also included in the existing
prediction pickle. These scores measure model uncertainty, not causal
modality gains.

```bash
python -m unittest discover -s tests -p test_gdrainage.py
```
