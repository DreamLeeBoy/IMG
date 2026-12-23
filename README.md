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

### IMG-CA-Full (complementary residual attention)

The `IMG-CA` branch applies a signed residual weight to six feature-modeling
sites, without extra trainable parameters or intermediate GT supervision:

```text
A+ = softmax(S), A- = softmax(-S)
W = A+ + alpha * (A+ - A-)
Output = W @ Values
```

Both distributions use the same raw score tensor and the same valid-position
mask. Negation happens before masking. A nonempty attention slice sums to one
before dropout; it can contain negative weights and is not a probability
distribution. Fully masked slices return zero. Cross-attention still returns
the original nonnegative positive distribution to callers. The audio and video
modules keep separate learned parameters.

Train **CA-Full on Charades-STA with I3D video and PANNs audio features**:

```bash
python main.py --task charades --visual_features i3d --mode train \
  --gpu_idx 0 --seed 515 --model_name IMG-CA-Full --ca_alpha 0.1
```

All seven coefficients default to the common `--ca_alpha 0.1`. Each stage can
override that value individually:

| Flag | Location |
| --- | --- |
| `--ca_alpha_q` | CQAttention, text dimension (c2q) |
| `--ca_alpha_t` | CQAttention, temporal dimension (q2c with positive text routing) |
| `--ca_alpha_cross` | VT/AT CrossMultiHeadAttentionBlock |
| `--ca_alpha_self` | Standalone V/A `transformerv` and `transformera` |
| `--ca_alpha_pool` | GlobalAudioFusion audio/video WeightedPool |
| `--ca_alpha_event` | EventAudioFusion clip-to-event cross attention |
| `--ca_alpha_slot` | EventAudioFusion SlotAttention iterative updates |

Feature Encoder internal self-attention, VideoTextConcatenate pooling,
ParameterPredictor pooling, LocalAudioFusion, prediction heads, and all original
training losses remain in the original (non-complementary) mode. This branch
does not add Gaussian-CDL from the separate loss-experiment branch. Parameters
and checkpoint tensor shapes are unchanged. The common mask implementation
now zeroes fully masked attention rows (the original cross-attention could
return uniform weights there), including in zero-alpha runs.

Ablation example: disable CA everywhere, then enable just temporal CQAttention.

```bash
python main.py --task charades --visual_features i3d --mode train \
  --gpu_idx 0 --seed 515 --model_name IMG-CA-T --ca_alpha 0 --ca_alpha_t 0.1
```

Use `--ca_alpha 0` alone for the zero-CA baseline, with a different `--model_name`.
CA-Full evaluation restores the saved per-stage settings from `configs.json`:

```bash
python main.py --task charades --visual_features i3d --mode test \
  --gpu_idx 0 --model_name IMG-CA-Full
```

Use the same model name as the training run. The coefficient choices are
experimental defaults, not optimized values. For CPU unit tests, run:

```bash
python -m unittest discover -s tests -p test_complementary_attention.py
```

### Original training invocation

```bash
python main.py --task <charades|activitynet|charadesAM> --mode train --gpu_idx <GPU INDEX>
```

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


