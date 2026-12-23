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
to video moment retrieval. It is an experimental adaptation, not an exact reproduction
of the image-text retrieval network.

### Architecture

- Reuse the IMG feature encoders and video/audio self-attention. Split V, A,
  Query-V and Query-A into semantic and modality-private tokens **before**
  the original cross-attention. The default semantic MLPs share parameters
  **within each pair only**: V and Query-V share the VT semantic decoder;
  A and Query-A share the AT semantic decoder. The VT and AT decoders are
  independent, so video and audio never share semantic decoder parameters.
  Video and audio retain independent modality-private heads, while both
  textual private streams share one private MLP head. This gives two semantic
  and three private heads (528,768 CDDS parameters at dim=128 with recovery).
- Cross Transformer, CQAttention and CQConcat process semantic tokens. Gated
  video/audio private residuals are recovered *after* cross-modal interaction.
  The existing importance predictor, local/event/global fusion, saliency heads
  and moment predictors remain unchanged.
- Training only: estimate channel correlations using Gaussian-moment KL,
  learn a mean/std-based soft selection threshold and cap it at top-k;
  sample empirical equal-percentile values bidirectionally between V and
  Query-V and between A and Query-A. Same-source-position positives and
  other-example token negatives provide a semantic consistency loss.
  The original CDDS dual-path Transformer U-Net and hard sparsification
  are replaced by lightweight dual-path MLP heads and differentiable
  selected-channel weights. Small Gaussian perturbations are averaged during
  training and disabled in evaluation.
- Use the ground-truth moment for the VT and AT sampling populations (not
  all background clips). The existing detached `boola` audio-relevance mask
  filters AT clips and their corresponding text tokens; the fraction of
  active examples additionally scales the AT loss. Neither labels nor
  distribution sampling are required by inference.
- Symmetric Gaussian KL aligns the textual private distributions
  (T_vm vs T_am) in a common decoder space. A small non-negative
  within-modality KL regularizer, original-feature and cross-semantic
  reconstruction, and a squared-cosine separation penalty complete the
  auxiliary objective. All use valid-token masks. The intra-modal KL
  follows the *stated intent* of CDDS Eq. 12 rather than minimizing a
  positive similarity term.

With `w_a` the active audio fraction and a five-epoch linear warm-up by
default, the additional objective is:
`0.1 * (L_vt + w_a * L_at) + 0.05 * L_text_modal
+ 0.01 * L_within_modal + 0.1 * L_rec
+ 0.05 * L_xrec + 0.01 * L_sep`.
These weight defaults are initial experimental choices, not tuned results.

### Run and ablate

CDDS is enabled by default with pair-wise shared semantics. Its default model
name is now `IMG-CDDS-pairwise` to keep its checkpoints separate from the
previous four-independent-head version (`IMG-CDDS`) and original IMG (`IMG`).

```bash
python main.py --task charadesAM --visual_features i3d --mode train --gpu_idx 0
# Original IMG baseline (no extra parameters or auxiliary loss):
python main.py --task charadesAM --visual_features i3d --mode train --gpu_idx 0 --no_cdds --model_name IMG-baseline
# Four-independent-head CDDS ablation:
python main.py --task charadesAM --visual_features i3d --mode train --gpu_idx 0 --cdds_semantic_sharing independent --model_name IMG-CDDS-independent
# Evaluate a pair-wise shared CDDS checkpoint:
python main.py --task charadesAM --visual_features i3d --mode test --gpu_idx 0 --model_name IMG-CDDS-pairwise
```

| Option | Default / effect |
| --- | --- |
| `--no_cdds` | Disable CDDS entirely. |
| `--cdds_semantic_sharing` | `pairwise` (VT and AT each share internally); `independent` (four separate semantic heads). |
| `--cdds_align_weight` | 0.1 (VT/AT distribution sampling alignment) |
| `--cdds_modal_weight` | 0.05 (T_vm / T_am consistency) |
| `--cdds_intra_modal_weight` | 0.01 (within-modality private consistency) |
| `--cdds_rec_weight` | 0.1 (original embedding reconstruction) |
| `--cdds_xrec_weight` | 0.05 (cross-semantic reconstruction) |
| `--cdds_sep_weight` | 0.01 (semantic/private separation) |
| `--cdds_no_moment_mask` | Use all valid clips for sampling, rather than GT clips. |
| `--cdds_no_audio_weight` | Do not filter AT sampling by audio relevance. |
| `--cdds_no_recovery` | Disable private residual recovery. |
| `--cdds_topk` | 8 (maximum associated channels) |
| `--cdds_temperature` | 0.1 (contrastive temperature) |
| `--cdds_noise_std` | 0.05 (set 0 to disable noise) |
| `--cdds_noise_samples` | 2 (training perturbations averaged) |
| `--cdds_warmup_epochs` | 5 (0 disables the auxiliary warm-up) |

To isolate decoupling/reconstruction from distribution sampling, set both
`--cdds_align_weight 0 --cdds_xrec_weight 0`. To isolate text-private alignment,
set `--cdds_modal_weight 0`. TensorBoard logs the individual auxiliary terms
under `cdds/`. `IMGNet` and `IMGNet4VLM` keep the original ten prediction
outputs by default; the training loop explicitly requests an additional
auxiliary dictionary. Old IMG checkpoints need the original architecture
(`--no_cdds`, or a saved configuration without CDDS). Previous CDDS checkpoints
without a semantic-sharing flag load with independent heads when evaluated
using their saved model name (e.g. `--model_name IMG-CDDS`); they cannot be
loaded directly into the pair-wise shared architecture for resumed training.

### Checks

```bash
python -m py_compile model/cdds.py model/IMGNet.py main.py tests/test_cdds.py
python -m unittest discover -s tests -p test_cdds.py
```

The smoke tests cover pair-wise sharing and gradient routing, parameter counts,
channel-rank mapping, masking, inactive audio, gradients,
text-private distribution consistency, and both model entry points. They must
be executed in the project's PyTorch/Transformers environment. No retrieval
accuracy or training convergence is claimed by this implementation alone.

## Inference


```bash
python main.py --task <charades|activitynet|charadesAM> --mode test --gpu_idx <GPU INDEX>
```

Change the config `model_name` in `main.py` to the model_name of `your checkpoint`.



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


