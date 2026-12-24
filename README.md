<div align="center">
  
# 【ACM MM'2025】Audio Does Matter: Importance-Aware Multi-Granularity Fusion for Video Moment Retrieval
[![Conference](https://img.shields.io/badge/ACMMM-2025-ff69b4.svg)](https://dl.acm.org/doi/abs/10.1145/3746027.3754982)
[![Paper](http://img.shields.io/badge/Paper-arxiv.2505.12499-FF6B6B.svg)](https://arxiv.org/abs/2508.04273)
</div>

Repo for ACM MM'25 paper "*Audio Does Matter: Importance-Aware Multi-Granularity Fusion for Video Moment Retrieval*". This paper proposes solutions for the Video Moment Retrieval task from an audio-visual collaborative perspective.


![framework](figures/framework.jpg)


## Table of Contents

* [Environments](#Set-up-the-Environment)
* [Data](#Data-Preparation)
* [Training](#Training)
* [Inference](#Inference)
* [Acknowledgement](#Acknowledgement)
* [Citation](#Citation-💖)


## Set up the Environment

* **Ubuntu 20.04**
* **CUDA 12.0**
* **Python 3.7**
* **torch 1.13.1**
* **torchvision 0.7.0**

Use Anaconda and easily build up the required environment by

```bash
cd IMG
conda env create -f env.yml
```

## Data Preparation

Follow previous work [ADPN](https://github.com/hlchen23/ADPN-MM), we use GloVe-840B-300d for text embeddings, I3D/CLIP+SF/InternVideo2 visual features and PANNs audio features for Charades-STA dataset, and I3D visual features and VGGish audio features for ActivityNet Captions dataset. 

We have also prepared CLIP + SlowFast and InternVideo2 features, CLIP features are extracted by ourselves, SlowFast features is derived from [here](https://github.com/wjun0830/CGDETR), while InternVideo2 features is derived from [here](https://huggingface.co/cg1177). 

We already prepare all data below.

Download [here](https://drive.google.com/drive/folders/1yu9-7SFVUKCbO1dgMcODGdaE1mIBkDsC?usp=sharing) to get Charades-STA features and Activitynet-Caption's audio features and json files. 

Download [here](https://mega.nz/folder/gv93jDSI#U9Qf1ZuKdP8cIJj5sdK0bw) to get Activitynet-Captions i3d features and GloVe embeddings, touch `IMG/data/features`, and ensure the following directory structure.

```
|--data
|  |--dataset
|     |--activitynet
|     |     |--train_qid.json
|     |     |--val_1_qid.json
|     |     |--val_2_qid.json
|     |--charades
|     |     |--charades_sta_test_qid.txt
|     |     |--charades_sta_train_qid.txt
|     |     |--charades.json
|     |     |--charades_audiomatter_qid.txt
|     |     |--charades_sta_train_tvr_format.jsonl
|     |     |--charades_sta_test_tvr_format.jsonl
|     |     |--charades_audiomatter_test_tvr_format.jsonl
|  |--features
|     |--activitynet
|     |     |--audio
|     |     |     |--VGGish.pickle
|     |     |--i3d_video
|     |     |     |--feature_shapes.json
|     |     |     |--v___c8enCfzqw.npy
|     |     |     |--...(*.npy)
|     |--charades
|     |     |--audio
|     |     |     |--0A8CF.npy
|     |     |     |--...(*.npy)
|     |     |--i3d_video
|     |     |     |--feature_shapes.json
|     |     |     |--0A8CF.npy
|     |     |     |--...(*.npy)
|     |     |--clip_features
|     |     |     |--visual_features
|     |     |     |     |--0A8CF.npy
|     |     |     |     |--...(*.npy)
|     |     |     |--slowfast_features
|     |     |     |     |--0A8CF.npz
|     |     |     |     |--...(*.npz)
|     |     |     |--text_features
|     |     |     |     |--qid_0.npy
|     |     |     |     |--...(*.npy)
|     |     |--iv2_features
|     |     |     |--visual_features_6b
|     |     |     |     |--0A8CF.pt
|     |     |     |     |--...(*.pt)
|     |     |     |--llama2_txt
|     |     |     |     |--qid0.pt
|     |     |     |     |--...(*.pt)
```



## Training

```bash
python main.py --task <charades|activitynet|charadesAM> --mode train --gpu_idx <GPU INDEX>
```

## IMG-CDDS branch

This branch adapts [Constrained Decoupling and Distribution Sampling (CDDS)](https://arxiv.org/abs/2603.05566)
to video moment retrieval. The default trains a dual-path ViT with temporal
contrast and cross-reconstruction. See the [Chinese training guide](CDDS_STAGE2.md).

### Stage 1: dual-path decoupling

See [CDDS §3.1, Fig. 2, Eqs. (1)–(4)](https://arxiv.org/pdf/2603.05566#page=3)
and the [Chinese integration notes](CDDS_STAGE1.md).

- Both IMG entry points use the contextual clip, audio and query embeddings
  immediately before cross-attention. Each token keeps its original position.
- Each stream has a two-block ViT encoder. A single shared ViT block encodes
  Gaussian noise. The semantic and private decoders see the same perturbed
  hidden state and clean encoder skips. Each decoder level applies a ViT block
  and projects its concatenation with the mirrored skip back to `dim`.
  The two outputs are averaged separately over draws.
- The branch keeps pairwise semantic sharing for V/Query-V and A/Query-A.
  The private decoders are V, A and T. All streams retain their padding masks.
- The model returns the original ten outputs. With `return_aux=True`, the
  eleventh output maps `v`, `a`, `tv`, `ta` to
  `(detached_input, semantic, private)`. No labels enter the decoupler.
  Only semantic tokens enter the original cross-modal interaction. Gated
  private recovery for video/audio follows that interaction.

### Stage 2: training-only distribution alignment

- Compute directed Gaussian channel KL on valid GT and query tokens. Apply
  a learned soft threshold to the nearest channels. Estimate ranks and
  interpolate target quantiles separately for each video-query pair.
- Each mapped GT clip competes against its original clip and eligible
  background clips in the same video. Ignore other GT clips, alternate
  annotated occurrences of the same query, a boundary margin and padding.
  Reverse contrast uses valid word positions within the query. Skip
  degenerate directions without usable negatives or distinct source ranks.
- The audio branch uses IMG's relevance mask. No moment labels or distribution
  sampling are used at inference. Training retains the original IMG losses.

### Run and ablate

```bash
# Preview all four jobs without data. Remove DRY_RUN=1 to train.
DRY_RUN=1 bash run_img_main_experiments_seed0515.sh
# Charades I3D only, then the same job without sampling.
EXPERIMENT=01 bash run_img_main_experiments_seed0515.sh
EXPERIMENT=01 VARIANT=stage1 bash run_img_main_experiments_seed0515.sh
# Paper width and depth, using IMG's pre-extracted Charades features.
python main.py --task charades --visual_features i3d --mode train --gpu_idx 0 --dim 512 --cdds_arch unet --cdds_depth 2
# Same structure with the original IMG width.
python main.py --task charades --visual_features i3d --mode train --gpu_idx 0 --dim 128
# Original IMG-CDDS and pure IMG.
python main.py --task charades --visual_features i3d --mode train --gpu_idx 0 --cdds_arch mlp
python main.py --task charades --visual_features i3d --mode train --gpu_idx 0 --no_cdds
```

For evaluation reuse the training options with `--mode test`. The new default
checkpoint prefix is `IMG-CDDS-unet-{sharing}-d{dim}-n{depth}-temporal`. An explicit
`--model_name` overrides it. For earlier checkpoints use the corresponding
model name. Saved CDDS configurations without `cdds_arch` select the legacy
MLP. Old pre-CDDS configurations still select plain IMG.

| Option | Default / effect |
| --- | --- |
| `--cdds_arch` | `unet` by default, `mlp` for legacy checkpoints and ablations |
| `--cdds_depth` | 2 encoder blocks and 2 blocks per decoder |
| `--dim` | 128 in IMG, set to 512 for the width in CDDS §4.2 |
| `--cdds_semantic_sharing` | `pairwise` or `independent` |
| `--cdds_noise_std` | 0.05 at the noise encoder input. Zero disables perturbations |
| `--cdds_noise_samples` | 2 training draws. Evaluation uses one clean pass |
| `--cdds_contrast` | `temporal` for UNet, `legacy` for MLP or unmasked training |
| `--cdds_bg_margin` | 1 clip on either side of each annotated positive |
| `--cdds_align_weight`, `--cdds_xrec_weight` | 0.1 / 0.05. Set both to 0 to skip sampling |
| `--cdds_modal_weight`, `--cdds_intra_modal_weight` | 0.05 / 0.01 |
| `--cdds_rec_weight`, `--cdds_sep_weight` | 0.1 / 0.01 |
| `--cdds_warmup_epochs` | 5 |
| `--cdds_no_recovery` | Disable private residual recovery |
| `--cdds_no_moment_mask` | Disable the GT mask for `legacy` only |
| `--cdds_no_audio_weight` | Include all examples in audio alignment |
| `--cdds_topk`, `--cdds_temperature` | 8 channels / 0.1 |

### Checks

```bash
python -m unittest discover -s tests -p "test_cdds*.py" -v
```

The tests include encoder reuse, encoded noise, mirrored skips, averaging
after decoding, padding, gradients, both IMG entry points, CDF pairing,
alternate positives, InfoNCE denominators and legacy compatibility.

## Inference


```bash
python main.py --task <charades|activitynet|charadesAM> --mode test --gpu_idx <GPU INDEX>
```

For Bash runs, reuse the logged `--model_name` and `--model_dir` values and the
same task and feature options. The script saves the exact command in its
console output. Each checkpoint directory also includes `configs.json`.



## Acknowledgement

We follow the repo [ADPN](https://github.com/hlchen23/ADPN-MM) and [VSLNet](https://github.com/26hzhang/VSLNet) for the code-running framework to quickly implement our work. We appreciate these great jobs.

This work was supported by the Pioneer and Leading Goose R\&D Program of Zhejiang (No. 2024C01110), National Natural Science Foundation of China (No. 62472385), Young Elite Scientists Sponsorship Program by China Association for Science and Technology (No. 2022QNRC001), Public Welfare Technology Research Project of Zhejiang Province (No. LGF21F020010), Fundamental Research Funds for the Provincial Universities of Zhejiang (No. FR2402ZD) and Zhejiang Provincial High-Level Talent Special Support Program.

## Citation

If you find IMG useful for your project or research, welcome to 🌟 this repo and cite our paper:

```
@inproceedings{lin2025audio,
  title={Audio Does Matter: Importance-Aware Multi-Granularity Fusion for Video Moment Retrieval},
  author={Lin, Junan and Liu, Daizong and Chen, Xianke and Qu, Xiaoye and Yang, Xun and Zhu, Jixiang and Zhang, Sanyuan and Dong, Jianfeng},
  booktitle={Proceedings of the 33rd ACM International Conference on Multimedia},
  pages={6027--6036},
  year={2025}
}
```


