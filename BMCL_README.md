# BMCL v1：Boundary-aware Modality Complementary Learning

本实现面向已经训练好的 IMG / Gaussian-CDL 权重。不修改原有
`main.py`、`model/IMGNet.py`、`model/losses.py` 或 Gaussian-CDL 的训练流程。
现阶段采用 **冻结 IMG + 单独训练四路边界质量路由器**，不是端到端联合训练。

## 1. 实验思想

现有 IMG 已有 V、A、AV 三路预测。本版本复用 V 与 AV 的 Start/End logits
（Audio-only 暂不加入候选），先构造四种合法区间的联合预测：

| 路由 | Start | End |
|---|---|---|
| V-V | Visual | Visual |
| V-AV | Visual | Audio-Visual |
| AV-V | Audio-Visual | Visual |
| AV-AV | Audio-Visual | Audio-Visual |

对于候选路由 u-v，使用
`P_uv(i,j) = p_start^u(i) * p_end^v(j) * 1(i<=j)`，屏蔽 padding。保留
有效区间的**非归一化**联合概率，逆序区间的概率质量不被重新分配。实现
在 log-space 中计算联合得分和融合，避免极端 logits 下的数值下溢。

训练路由监督为
`Q_uv = sum_ij P_uv(i,j) * tIoU([i,j], GT)`，
`r = softmax(Q / temperature)`。使用 GT 连续时间戳，而非四舍五入的离散
边界标签，遵循 IMG 的 clip 约定 `[i/L, (j+1)/L]`。路由损失为
`-sum(r * log_softmax(router_logits))`。梯度仅更新路由器。

路由器输入为 23 个**无标签**预测特征：四个边界概率分布的归一化熵、峰值、
均值和标准差（16），V 与 AV 的两个边界总变差距离（2），四条路由的合法
联合概率质量（4），原 IMG 音频重要性（1）。所有输入均来自已按 query
条件化的 IMG 输出，不使用 GT 构造路由器输入。

推理 `argmax_ij sum_uv softmax(router_logits)_uv * P_uv(i,j)`，无需 GT。
使用展平后单次联合 argmax，若有完全相等的分数，平局处理可能不同于原 IMG
的行/列分别 argmax。Oracle 的真实 IoU 仅用于诊断，不是模型输入。

## 2. 使用旧 checkpoint

进入项目根目录并激活**原来训练 IMG 的环境**。准备：

- `CKPT`：原始 IMG/Gaussian-CDL 的一个明确的 `.t7` 文件，而不是目录。
- `configs.json`：训练这个权重时保存的原始配置，一般与权重同目录。
- 原有特征、数据集及对应的预处理缓存（可用 `--dataset-cache` 精确指定）。

支持当前主代码中的 Charades/CharadesAM I3D、CLIP+SF、InternVideo2，以及
ActivityNet I3D。模型结构根据配置选择 IMGNet / IMGNet4VLM，严格加载权重。
请使用训练对应的原始配置，不要混用不同特征骨干或词表。

```bash
cd /data/IMG_rebuild
git switch gaussian-cdlv2
git pull --ff-only origin gaussian-cdlv2

# 请换成你的实际权重文件
CKPT=/path/to/your/IMG_checkpoint.t7
CFG=/path/to/your/configs.json
OUT=outputs/bmcl_gaussian_cdl
mkdir -p "$OUT"
```

如果 configs.json 与 checkpoint 同目录，可以省略所有命令的
`--config "$CFG"`。可使用 `--batch-size 16`、`--device cuda:0` 或 CPU；
特征路径沿用原项目。如果缓存不是默认路径，添加
`--dataset-cache /path/to/exact_dataset.pkl`。

### 第一步：不训练，先做 Oracle

```bash
python bmcl.py --mode oracle \
  --checkpoint "$CKPT" --config "$CFG" \
  --device cuda:0 --seed 515 --split val \
  --report "$OUT/oracle_val.json"
```

输出包含四条路由、均匀混合、same-branch Oracle（V-V 与 AV-AV 中择优）
以及 four-route Oracle（四种组合中择优）。都使用 R1@0.3/0.5/0.7 和 mIoU，
另外报告混合边界严格优于同分支 Oracle 的样本比例。
Oracle 仅是对这四个已解码候选的诊断，不是任意混合分布的严格性能上界，
也不是可部署性能。

### 第二步：冻结原权重，训练路由器

```bash
python bmcl.py --mode train \
  --checkpoint "$CKPT" --config "$CFG" \
  --device cuda:0 --seed 515 \
  --epochs 20 --lr 0.001 --hidden-dim 64 --temperature 0.1 \
  --router "$OUT/router.pt" --report "$OUT/train_val.json"
```

先缓存一次 train 和 val 的冻结 IMG 预测，再训练路由器。
仅保存验证集 R1@0.7 最优的路由器（并以 mIoU 打破平局）。
不会重写原始 .t7，也不会在每个 epoch 重跑 IMG。
训练不使用 test 集选择路由器或超参数。重复实验需使用新的输出路径，
或显式提供 `--overwrite`。路由 checkpoint 存储原权重 SHA-256，避免误用
不同 checkpoint。

当前 IMG 数据如果没有官方验证集（如 Charades），会按 video ID 把原训练集
确定性划分为路由 train/val，默认 10% 验证，避免同一视频的不同 query 同时
出现在路由训练与验证。注意：原来的 IMG 权重可能已经见过这些验证视频，
这只是路由器的独立验证，而非原 IMG 的完全独立验证。最终泛化结果应回到
未用于路由器选参的官方 test split。建议后续实验使用固定 seed 和同一划分。

### 第三步：评估 BMCL

```bash
python bmcl.py --mode test \
  --checkpoint "$CKPT" --config "$CFG" \
  --device cuda:0 --router "$OUT/router.pt" \
  --split test --report "$OUT/test.json"
```

输出基线 V-V/AV-AV、混合路由、均匀融合与 BMCL 的指标；Oracle 只用于
事后诊断。另输出平均 route 权重。测试默认沿用路由权重中的 seed、
验证划分比例和 IMG batch size。IMG 的 SlotAttention 在 eval 时仍会随机采样；
实现对每次 split 缓存前重置随机种子。比较实验应保持相同 seed、batch size
和环境，同一次评估的全部方法共享同一份基础预测。

## 3. 单元测试

```bash
python -m unittest tests.test_bmcl -v
python -m unittest tests.test_uniform_cdl -v
```

覆盖四条路由顺序、mask/padding、非法区间、单 clip、极端 logits、真实连续
时间 IoU、质量监督、路由器梯度、联合解码、Oracle 统计和按视频拆分。
真实数据的接口检查仍需在原训练服务器进行，尤其需要保证 checkpoint 配置、
预处理缓存及实际视频长度一致。遇到 cache/feature 长度不一致时程序报错，
不会悄悄改变时间坐标或丢弃样本。

## 4. 研究消融建议

1. 固定同一个旧 checkpoint，比对 AV-AV、均匀融合、BMCL。
2. 固定数据划分和 seed，对比同分支 Oracle 和四路 Oracle，验证跨模态组合的空间。
3. 分别在原 IMG 与 Gaussian-CDL checkpoint 上训练各自 BMCL，组成 2x2 消融：
   IMG、IMG+BMCL、IMG+Gaussian-CDL、IMG+Gaussian-CDL+BMCL。
4. 用训练/验证划分选择温度、隐藏维度等；不要在 test 上选择超参数。
5. 由于 V 与 AV 的 head 参数不同，这里度量的是跨分支互补，不是严格的音频
   因果效应。更强的因果消融（同一 AV head 静音）属于后续实验。

本版本没有声称 BMCL 已经改善测试集指标，也没有改变原始 Gaussian-CDL
梯度或网络结构。
