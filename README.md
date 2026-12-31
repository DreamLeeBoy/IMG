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





## Multi-granularity counterfactual fusion (Gaussian-v3)

The opt-in `--enable_cf` path preserves the original PPModule warm-up and
constructs 26 joint interventions plus the factual triple. The new default
`--cf_mode simple` learns three independent bounded correction heads from
the best joint training intervention, with only three scientific
hyperparameters: `--cf_delta_max` (0.3), `--cf_beta` (0.9) and
`--cf_lamb` (1.0). No gain evaluator, separate loss weights, margin,
L1 penalty or radius plateau are trained/tuned in simple mode.
Inference predicts the continuous triple without candidate search or labels.
Explicit `--cf_mode learned` and `--cf_mode search` retain historical
architectures and checkpoints; disabling CF retains the original model.

12-run factorial sensitivity analysis (Charades + I3D, seed 515):

```bash
python run_img_gaussian_cf_ablation.py --dry-run
python -u run_img_gaussian_cf_ablation.py --gpu-idx 0 --run-tag cf12_seed0515
```

The script runs the Cartesian product D={0.2,0.3,0.5},
beta={0,0.9}, lambda_cf={0.5,1.0}, with unique checkpoints and a shared
dataset cache. Results and commands are recorded in
`logs/gaussian_cf_ablation/<run-tag>/`. It follows the historical test-best
protocol by default (not an independent held-out estimate); use a separate
validation split for rigorous hyperparameter selection.

Current implementation, equations, experiment grid, outputs and limitations:
[三超参数反事实融合与12组消融](docs/counterfactual_simple_ablation.md).
Historical implementation:
[旧版多粒度反事实融合实现文档](docs/counterfactual_implementation.md).

```bash
python -m unittest discover -s tests -p 'test_cf_ablation.py' -v
python -m unittest discover -s tests -p 'test_counterfactual.py' -v
```
