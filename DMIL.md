# DMIL — 去偏模态重要性学习（DSS-inspired）

基于 Pan et al., *Debiased Sample Selection for Learning with Noisy Labels*
(CVPR 2026) 的 [官方实现](https://github.com/Aliinton/DSS)。
参考其 `model/SampleSelector.py` 中的 MDA（EMA 边际分布校正）与 CCS
（Mann-Kendall 上升趋势检验），并适配 IMG 的二模态重要性监督。
**并非将噪声分类任务原样移植，也不修改 GT 时间边界。**

## 方法

IMG 原本比较同一 video-query 样本的视觉/音频定位损失（Start + End CE）：

```
r = softmax([-L_v/T, -L_a/T])
```

### MDA

每个训练 batch 使用原始、未截断的 r 更新全局 EMA（视觉、音频各一维）：

```
m = momentum * m + (1 - momentum) * mean(r, batch)
q = normalize(r / max(m, eps)^alpha)
```

初始 m = [0.5, 0.5]。alpha=1 对应 DSS 的完整均匀先验校正；
alpha=0 不校正，alpha=0.5 是首次实验推荐值。这是对 IMG 的**候选模态**
级边际校正，并非时间位置校正。原始阈值（Charades 0.2、ActivityNet 0.1）
与上阈值截断保持不变。真实音频使用比例不一定为 50%，因此优先尝试
部分校正，而非强制均衡；这不是音频有效性的因果估计。

### CCS（可选，独立于 MDA）

记录每个训练 `sample_id` 的历史 **原始** 音频相对可靠性 r_a；
按之前已观察到的 epoch 运行单侧 Mann-Kendall 上升趋势检验。
该设计避免将改变中的 MDA 全局先验误识别为个体学习趋势。
采用 DSS 的连续性修正及不考虑 ties 的方差，默认最近 10 个 epoch，
最少 5 个观测，显著性水平为 0.1（仅作为启发式，不是因果或独立样本
统计证明）。`--dmil_ccs_window 0` 可使用全部历史。

若当前 q_a <= IMG 下阈值、但历史呈显著上升趋势，则暂时保护：

* 跳过该样本 AIP 的 BCE 监督，避免直接将可能可靠的音频拟合为 0；
* 将该样本的 `boola` 设为 1，保留其音频定位、Gaussian/Uniform CDL、
  saliency 与 KD 的原有监督；
* **不会将其伪标签强制置为 1，也不会改变真实时间标签。**

因此 CCS 与 DSS 原始的候选类别 logits masking 不完全相同，这是为
IMG 二元 BCE / 音频训练门控所作的适配。需独立消融验证。
CCS mask 只作用于 AIP BCE，其他 loss 仍遵循 IMG 原有 boola 逻辑。

## 使用方式

```bash
git switch gaussian-cdlv2
git pull --ff-only origin gaussian-cdlv2
python -m unittest discover -s tests -p 'test_dmil.py' -v
```

在**原来已经验证有效的 Gaussian-CDL 训练命令**后添加下面的参数，
建议为每个实验使用不同的 `--model_name`，避免覆盖旧 checkpoint
（不要同时传入两个不同 model_name，再不小心使用旧目录）。

| 实验 | 附加参数 |
|---|---|
| Gaussian-CDL 原基线 | 不添加 DMIL 参数 |
| Gaussian-CDL + MDA（首选） | `--dmil_mda --dmil_alpha 0.5 --dmil_momentum 0.99 --dmil_warmup_epochs 5` |
| Gaussian-CDL + 完整 MDA | `--dmil_mda --dmil_alpha 1.0 --dmil_momentum 0.99 --dmil_warmup_epochs 5` |
| Gaussian-CDL + CCS | `--dmil_ccs --dmil_warmup_epochs 5` |
| Gaussian-CDL + MDA + CCS | `--dmil_mda --dmil_alpha 0.5 --dmil_ccs --dmil_warmup_epochs 5` |

例如，先将自己的已验证权重与 sigma 设置为环境变量，再运行：

```bash
python main.py --task charades --visual_features i3d --mode train \
  --gpu_idx 0 --seed 515 --model_name IMGDMILMDA0515 \
  --w_cdl "${W_CDL:?set your validated CDL weight}" --cdl_type gaussian \
  --gaussian_sigma "${GAUSSIAN_SIGMA:?set your validated Gaussian sigma}" \
  --dmil_mda --dmil_alpha 0.5 --dmil_momentum 0.99 --dmil_warmup_epochs 5
```

若原实验用了不同 epochs、batch_size、init_lr 或其他超参数，请保持
与原实验一致。上述方法修改**训练监督**，需要重新训练（或另行实现并
验证适当的微调流程），并不是在旧模型预测后做校正。原始 model.state_dict
格式、旧 checkpoint 的严格加载和推理路径未改变；EMA 与 CCS 历史是
每次训练内的独立状态，当前项目没有优化器/epoch resume，DMIL 也不
提供跨进程断点续训状态恢复。

### 参数与日志

- `--dmil_mda` 和 `--dmil_ccs` 默认关闭，关闭时精确调用原始
  `model.compute_ga_loss`。
- `--dmil_alpha 0` 且 CCS 关闭时，即使指定 MDA 也使用原始路径。
- `--dmil_momentum 0.99`：原始概率的 EMA。
- `--dmil_warmup_epochs 5`：先收集统计量，之后才进行校正或保护。
- `--dmil_ccs_significance 0.1`、`--dmil_ccs_min_history 5`、
  `--dmil_ccs_window 10`：CCS 检验设置。

每个 epoch 输出及 TensorBoard `dmil/*`：

- raw_audio_mean / calibrated_audio_mean：截断前的平均音频伪重要性；
- prior_visual / prior_audio：EMA 边际分布；
- raw_audio_keep_rate / mda_audio_keep_rate / audio_keep_rate：原始、
  MDA 校正后、CCS 保护后的音频保留比例；
- ccs_protected_rate / ccs_protected_count：被 CCS 保护的样本占比与数量。

建议先看 MDA 是否改变伪标签分布并带来检索性能收益，不保证音频保留率
越高越好。保持相同种子、特征、训练超参数与评价协议。原 main.py 的
既有训练评估/选 checkpoint 逻辑未改动（它使用 test_loader）；严格的
论文验证需另行用独立验证集选模型和超参数，并保持最终测试集独立。

## 测试

```bash
python -m unittest discover -s tests -p 'test_dmil.py' -v
```

包含 MDA 完整校正与官方公式等价性、partial alpha、warmup、数值稳定、
阈值、MK 趋势、打乱 batch 顺序下的 sample_id、保护 mask、滚动窗口、
BCE 梯度隔离和全部保护情况下的零梯度测试；PyTorch 不可用时后两项
会明确 skip。无数据时即可运行单元测试，真实数据训练需在原环境完成。
