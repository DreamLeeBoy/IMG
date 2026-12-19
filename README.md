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

## Content-similarity local fusion (cdl-cnn)

The additional branch adapts Sec. 3.2--3.3 of [Ego, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Zou_Convolutional_Neural_Networks_Driven_by_Content_Similarity_CVPR_2026_paper.pdf) to offline video moment retrieval. The linked official implementation was unavailable (HTTP 404), so this is an independent implementation of the paper's equations, not an exact reproduction.

Both `IMGNet` and `IMGNet4VLM` support the following modes:

| `--local_fusion_mode` | What runs |
| --- | --- |
| `temporal` (default) | Original 1/3/5 depthwise temporal convolutions and fusion; unchanged checkpoint structure |
| `masked_temporal` | Original temporal path with padding masked before the convolutions and after fusion |
| `ego` | Masked temporal path + content-similarity branch for audio and video, with learnable residual scales initialized to 0.1 |

The content branch independently projects K and V (1x1 convolution), sorts K per channel, gathers V using K's indices, applies a **fixed** symmetric rank kernel, restores time order, and gates the mixed result by K. For each sample's valid length L, the paper's window is `2 * alpha * floor(ln(L)) + 1` (clipped to reachable offsets); weights are proportional to `10 ** (-abs(offset) / (alpha * floor(ln(L)) + 1))` and normalized over valid in-window positions. Default `--ego_alpha 12` matches the paper. Padding is excluded from sorting and normalization. The rank kernel is parameter-free, but the new K/V projections and residual scales add parameters. Audio importance fusion and Uniform/Gaussian CDL losses are unchanged.

Example (use a separate model name to avoid overwriting baseline checkpoints; CDL hyperparameters below are illustrative):

```bash
python main.py --task charades --visual_features i3d --mode train --gpu_idx 0 \
    --model_name IMG_EgoCDL --local_fusion_mode ego --ego_alpha 12 \
    --cdl_type gaussian --w_cdl 1.0 --gaussian_sigma 0.3
```

For a controlled ablation, compare `temporal`, `masked_temporal`, and `ego` with the same seed and training settings, both with and without CDL. The new branch changes model parameters; an Ego checkpoint must use its matching saved configuration. Sorting uses the entire valid sequence, appropriate for offline video retrieval, not causal/streaming prediction.

Unit tests (run in the project's PyTorch environment):

```bash
python -m unittest tests.test_local_audio_fusion tests.test_ego_img_integration tests.test_uniform_cdl
```
