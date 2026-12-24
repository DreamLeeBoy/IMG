#!/usr/bin/env bash
# Examples (run from the IMG repository)
#   DRY_RUN=1 bash run_img_main_experiments_seed0515.sh
#   EXPERIMENT=02 GPU_IDX=0 bash run_img_main_experiments_seed0515.sh
#   VARIANT=stage1 EXPERIMENT=01 bash run_img_main_experiments_seed0515.sh
#   VARIANT=legacy CDDS_ARCH=unet bash run_img_main_experiments_seed0515.sh
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
GPU_IDX="${GPU_IDX:-0}"
EPOCHS="${EPOCHS:-100}"
BATCH_SIZE="${BATCH_SIZE:-16}"
INIT_LR="${INIT_LR:-0.0005}"
SEED=515
SEED_TAG=0515
DIM="${DIM:-128}"
VARIANT="${VARIANT:-temporal}"
EXPERIMENT="${EXPERIMENT:-all}"
DRY_RUN="${DRY_RUN:-0}"

die() { echo "[ERROR] $*" >&2; exit 2; }
case "$EXPERIMENT" in
    all|01|02|03|04) ;;
    *) die "EXPERIMENT must be all, 01, 02, 03 or 04" ;;
esac
[[ "$DRY_RUN" == 0 || "$DRY_RUN" == 1 ]] || die "DRY_RUN must be 0 or 1"
[[ "$DIM" =~ ^[1-9][0-9]*$ ]] || die "DIM must be a positive integer"

# A preset selects the sampler. Override CDDS_ARCH for a controlled comparison
# of the two losses on the same architecture.
case "$VARIANT" in
    temporal) contrast=temporal ;;
    stage1)   contrast=temporal; CDDS_ALIGN_WEIGHT=0; CDDS_XREC_WEIGHT=0 ;;
    legacy)   contrast=legacy; CDDS_ARCH="${CDDS_ARCH:-mlp}" ;;
    img)      ;;
    *) die "VARIANT must be temporal, stage1, legacy or img" ;;
esac

model_args=(--dim "$DIM")
if [[ "$VARIANT" == img ]]; then
    model_args+=(--no_cdds)
else
    CDDS_ARCH="${CDDS_ARCH:-unet}"
    CDDS_SEMANTIC_SHARING="${CDDS_SEMANTIC_SHARING:-pairwise}"
    [[ "$CDDS_ARCH" == unet || "$CDDS_ARCH" == mlp ]] || die "Invalid CDDS_ARCH"
    [[ "$CDDS_SEMANTIC_SHARING" == pairwise || "$CDDS_SEMANTIC_SHARING" == independent ]] || die "Invalid CDDS_SEMANTIC_SHARING"
    model_args+=(
        --use_cdds --cdds_arch "$CDDS_ARCH" --cdds_depth "${CDDS_DEPTH:-2}"
        --cdds_semantic_sharing "$CDDS_SEMANTIC_SHARING"
        --cdds_noise_std "${CDDS_NOISE_STD:-0.05}" --cdds_noise_samples "${CDDS_NOISE_SAMPLES:-2}"
        --cdds_contrast "$contrast" --cdds_bg_margin "${CDDS_BG_MARGIN:-1}"
        --cdds_align_weight "${CDDS_ALIGN_WEIGHT:-0.1}" --cdds_xrec_weight "${CDDS_XREC_WEIGHT:-0.05}"
        --cdds_temperature "${CDDS_TEMPERATURE:-0.1}" --cdds_topk "${CDDS_TOPK:-8}"
    )
fi

# Keep the path short for Windows TensorBoard event files. Each model's
# configs.json records the complete architecture and sampler configuration.
OUTPUT_REL="experiments/${VARIANT}_${SEED_TAG}_$(date +%y%m%d_%H%M%S)_$$"
MANIFEST="$OUTPUT_REL/run_manifest.csv"
SUMMARY="$OUTPUT_REL/summary_main_results.csv"
FAILED=0

selected() { [[ "$EXPERIMENT" == all || "$EXPERIMENT" == "$1" ]]; }

# Validate only the inputs used by the selected experiment(s).
check_inputs() {
    local required=(data/features/glove.840B.300d.txt)
    local features=()
    local missing=0 path
    if selected 01 || selected 02 || selected 03; then
        required+=(data/features/charades/feature_shapes_a.json)
        features+=('data/features/charades/audio/*.npy')
    fi
    if selected 01 || selected 02; then
        required+=(data/dataset/charades/charades.json
                   data/dataset/charades/charades_sta_{train,test}_qid.txt)
    fi
    if selected 01; then
        required+=(data/features/charades/feature_shapes_i3d_v.json)
        features+=('data/features/charades/i3d_video/*.npy')
    fi
    if selected 02; then
        required+=(data/features/charades/feature_shapes_clip_v.json)
        features+=('data/features/charades/clip_features/visual_features/*.npy'
                   'data/features/charades/clip_features/slowfast_features/*.npz'
                   'data/features/charades/clip_features/text_features/*.npy')
    fi
    if selected 03; then
        required+=(data/dataset/charades/charades_sta_{train,test}_tvr_format.jsonl
                   data/features/charades/feature_shapes_iv2_v.json)
        features+=('data/features/charades/iv2_features/visual_features_6b/*.pt'
                   'data/features/charades/iv2_features/llama2_txt/*.pt')
    fi
    if selected 04; then
        required+=(data/dataset/activitynet/{train,val_1,val_2}_qid.json
                   data/features/activitynet/feature_shapes_{a,i3d_v}.json
                   data/features/activitynet/audio/VGGish.pickle)
        features+=('data/features/activitynet/i3d_video/*.npy')
    fi
    for path in "${required[@]}"; do
        if [[ ! -f "$path" ]]; then echo "[MISSING] $path"; missing=1; fi
    done
    for path in "${features[@]}"; do
        if ! compgen -G "$path" >/dev/null; then echo "[MISSING] $path"; missing=1; fi
    done
    [[ "$missing" == 0 ]] || die "Required data are missing"
}

if [[ "$DRY_RUN" == 0 ]]; then
    [[ -f main.py ]] || die "main.py not found"
    command -v "$PYTHON_BIN" >/dev/null || die "Python not found: $PYTHON_BIN"
    check_inputs
    "$PYTHON_BIN" - <<'PY'
import torch
import numpy
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from transformers import get_linear_schedule_with_warmup
from nltk.tokenize import word_tokenize

word_tokenize("this is a test", language="english")
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
for i in range(torch.cuda.device_count()):
    print(f"GPU {i}:", torch.cuda.get_device_name(i))
PY
    mkdir -p "$OUTPUT_REL"
    printf 'experiment,task,visual_features,seed,training_status,log_file,model_dir,eval_file\n' > "$MANIFEST"
fi

run_experiment() {
    local experiment="$1" task="$2" visual="$3" char_dim="$4"
    local model_name="IMG_${VARIANT}" visual_len="$5" audio_len="$6"
    selected "${experiment:0:2}" || return 0
    local exp_dir="$OUTPUT_REL/${experiment:0:2}"
    local model_base="$exp_dir"
    local model_dir="$model_base/${model_name}_${task}_${visual}_v_${visual_len}_a_${audio_len}/model"
    local log="$exp_dir/train.log" eval_file="$model_dir/eval_results.txt"
    local status=FAILED
    local cmd=(
        "$PYTHON_BIN" -u main.py --task "$task" --mode train --gpu_idx "$GPU_IDX"
        --seed "$SEED" --epochs "$EPOCHS" --batch_size "$BATCH_SIZE" --init_lr "$INIT_LR"
        --visual_features "$visual" --char_dim "$char_dim"
        --model_name "$model_name" --model_dir "$model_base"
        "${model_args[@]}"
    )
    echo "========== $experiment ($VARIANT) =========="
    printf 'PYTHONHASHSEED=%s ' "$SEED"; printf '%q ' "${cmd[@]}"; printf '\n'
    [[ "$DRY_RUN" == 0 ]] || return 0

    mkdir -p "$exp_dir"
    # pipefail retains training errors while tee streams the logs.
    if PYTHONHASHSEED="$SEED" "${cmd[@]}" 2>&1 | tee "$log"; then
        status=SUCCESS
        echo "[SUCCESS] $experiment"
    else
        FAILED=1
        echo "[FAILED] $experiment. Check $log" >&2
    fi
    printf '%s,%s,%s,%s,%s,%s,%s,%s\n' \
        "$experiment" "$task" "$visual" "$SEED" "$status" "$log" "$model_dir" "$eval_file" >> "$MANIFEST"
}

# Experiment, task, feature, character width, visual length, audio length.
run_experiment 01_charades_i3d     charades    i3d     50 128 256
run_experiment 02_charades_clip_sf charades    clip+sf 50 128 256
run_experiment 03_charades_iv2     charades    iv2     50  64 128
run_experiment 04_activitynet_i3d  activitynet i3d    100 128  71

[[ "$DRY_RUN" == 0 ]] || exit 0

# Summarize all four metrics from the same evaluation step.
"$PYTHON_BIN" - "$MANIFEST" "$SUMMARY" <<'PY'
import csv
import os
import re
import sys

manifest, summary = sys.argv[1:]

pattern = re.compile(
    r"Epoch\s+(\d+),\s*Step\s+(\d+):\s*\n"
    r"Rank@1,\s*IoU=0\.3:\s*([\d.]+)\s+"
    r"Rank@1,\s*IoU=0\.5:\s*([\d.]+)\s+"
    r"Rank@1,\s*IoU=0\.7:\s*([\d.]+)\s+"
    r"mean IoU:\s*([\d.]+)",
    re.MULTILINE
)

results = []
with open(manifest, newline="", encoding="utf-8") as f:
    for run in csv.DictReader(f):
        result_file = run.pop("eval_file")
        matches = []
        if os.path.isfile(result_file):
            with open(result_file, encoding="utf-8", errors="replace") as rf:
                matches = list(pattern.finditer(rf.read()))
        # main.py keeps the later checkpoint on tied scores.
        best = max(matches, key=lambda m: (float(m[5]), int(m[2])), default=None)
        row = dict(run, best_epoch="", best_step="", result_status="NO_RESULTS")
        names = ("R1@0.3", "R1@0.5", "R1@0.7", "mIoU")
        row.update(dict.fromkeys(names, ""))
        if best:
            row.update(best_epoch=int(best[1]), best_step=int(best[2]), result_status="AVAILABLE")
            row.update(zip(names, map(float, best.groups()[2:])))
        results.append(row)
        print(run["experiment"], run["training_status"], row["result_status"],
              "best epoch", row["best_epoch"], *(f"{key}={row[key]}" for key in names))

columns = ["experiment", "task", "visual_features", "seed", "training_status",
           "best_epoch", "best_step", "R1@0.3", "R1@0.5", "R1@0.7", "mIoU",
           "result_status", "model_dir", "log_file"]
with open(summary, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()
    writer.writerows(results)
PY

echo "Seed: $SEED_TAG"
echo "Manifest: $MANIFEST"
echo "Summary: $SUMMARY"
if [[ "$FAILED" != 0 ]]; then
    echo "[WARNING] Inspect failed jobs in $OUTPUT_REL" >&2
    exit 1
fi
echo "[SUCCESS] All selected training jobs completed."
