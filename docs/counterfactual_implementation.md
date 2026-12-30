# Gaussian-v3 多粒度反事实融合：实现细节

## 1. 目标、约束与范围

本实现保留 Gaussian-v3 已有 PPModule、IA 监督、Gaussian/Uniform CDL、音视频/单模态定位、显著性与 KD 损失。新增的是模型内部的反事实干预：对于同一个视频–文本查询，保持输入、编码特征、三个融合粒度的音视频变换及共享 AV 预测器参数不变，只干预三个融合系数，并选择一组联合最优候选。

- 原始事实为 P0 = (p0, p0, p0)，其中 p0 是原始 PPModule 的标量输出；不新增三个独立的 PPModule。
- 事实之外的干预按局部 (local)、事件 (event)、全局 (global) 三个维度联合枚举。训练时依据真实定位误差评价全部候选，推理时由学习的评价器选择；禁止把测试标签传给选择器。
- 优先最优联合组合，不是分别选择三个粒度的局部最优。不对最佳候选和原始 p0 做动量平均。
- “动量”仅用于随 epoch 更新反事实扰动半径，不需要额外梯度计算、跨样本收益缓存或动量教师。数学上是指数调度，不是基于优化梯度的动量；不能据此声称实现了现实世界的因果识别。
- 默认关闭（不传 `--enable_cf`），保持旧实验、旧 checkpoint 与原始十元素 forward 返回格式兼容。以下为新增功能开启后的行为。

## 2. 事实学习与三阶段调度

### 2.1 原始事实学习

`model/layers.py::ParameterPredictor` 原样保留。设 p0 = sigmoid(PP(Fv, Fa))，实际融合参数为：

```text
ap = 0.5 * (1 - p_warm) + p_warm * p0
p_warm = 1 - cos(pi * epoch / (2 * 10))  (0 <= epoch <= 10)
p_warm = 1                              (epoch > 10)
```

原始代码 `ExpUp(num_loops=10)` 的函数是上述余弦形式（不改变该实现）。`o_ap` 始终为未 warm-up 的 p0；返回给原有 `compute_ga_loss` 的是 p0 而不是 ap 或最佳三元组。PPModule 在第一阶段仍通过原有 IA BCE 训练；原始融合损失的梯度随着 p_warm 增强。所有原始模块参与训练，不冻结 PPModule。

### 2.2 Epoch 感知的反事实构造粒度

`warm_up.py::counterfactual_delta` 使用零基 epoch 索引 e。设启动 epoch 为 E0 >= 10，动量系数 beta ∈ [0,1)，上界 D ∈ (0,1]，扩大阶段长度 R（默认 20）：

```text
e < E0:  delta(e) = 0
e >= E0:
    t = e - E0 + 1
    u = min(t, R) if R > 0 else t
    delta(e) = D * (1 - beta ** u)
```

展开期等价于 delta(t) = beta * delta(t-1) + (1-beta) * D，delta(0)=0；R>0 时在第 R 次反事实 epoch 后连续冻结半径（不跳变到 D）。R=0 时一直按指数调度趋近 D，beta=0 时直接使用 D，是固定半径消融。该半径**只用于构造反事实候选**，三个粒度共享同一半径，但独立选择干预方向。启动时训练强制 p_warm=1，故 ap=p0。

默认 E0=10、beta=0.9、D=0.5、R=20：

| 零基 epoch | 训练阶段 | p_warm | delta | 候选 |
|---:|---|---:|---:|---|
| 0 | 事实学习 | 0 | 0 | 仅事实 |
| 5 | 事实学习 | 0.292893 | 0 | 仅事实 |
| 9 | 事实学习 | 0.843566 | 0 | 仅事实 |
| 10 | 反事实展开 | 1 | 0.050000 | 1+26 |
| 14 | 反事实展开 | 1 | 0.204755 | 1+26 |
| 19 | 反事实展开 | 1 | 0.325661 | 1+26 |
| 29 | 展开末轮 | 1 | 0.439212 | 1+26 |
| >=30 | 固定半径 | 1 | 0.439212 | 1+26 |

D 是上界，不是 R>0 时的最终数值。当前 delta 存在评价器持久化 buffer `cf_evaluator.active_delta` 中；测试直接读取被选 checkpoint 的实际半径，而不是人为使用最后一个 epoch 的理论值。这对最佳 checkpoint 出现在展开期的情况尤为重要。

## 3. 26 个反事实的构造

对同一个样本，定义三种相对干预：

```text
p_minus = p0 - delta * p0
p_same  = p0
p_plus  = p0 + delta * (1 - p0)
S(p0)   = { p_minus, p_same, p_plus }
P       = S(p0) x S(p0) x S(p0)
```

等价的方向编码 d_j ∈ {-1, 0, +1}，j ∈ {l,e,g}：

```text
p_j(d_j) = p0 + delta * [max(d_j,0)*(1-p0) + min(d_j,0)*p0]
```

此构造无需逐点 clamp；p0∈[0,1] 且 delta∈[0,1] 时所有 p_j 均在 [0,1]。使用相对距离可以避免绝对加减步长在边界裁剪所产生的不必要重复。若 p0 恰好饱和至 0 或 1，仍可能出现等价的候选（26 个**方向**不保证为 26 个不同数值）；与事实数值完全相同的候选不会被当作干预选择；当 delta=0 时直接走原模型，不枚举重复候选。

`model/counterfactual.py::DIRECTIONS` 的索引 0 固定为 (0,0,0)，之后是 `itertools.product((-1,0,1), repeat=3)` 字典序，跳过 (0,0,0)。各轴顺序固定为 local/event/global。候选形状 [B,27,3]。其中 6 个仅改变一个粒度，12 个改变两个粒度，8 个改变三个粒度。

例：p0=0.4、delta=0.5，三个候选水平为 [0.2,0.4,0.7]；(+,0,-) 对应 (0.7,0.4,0.2)。选中时直接使用该三元组。

## 4. 受控反事实预测

### 4.1 保持不变的量

同一个训练/推理 forward 内，文本、视觉、音频编码和查询交互只执行一次。原始 `LocalAudioFusion`、`EventAudioFusion`、`GlobalAudioFusion` 分别暴露 `modalities(v,a,mask)` 以获取原始融合前的视觉、音频张量。对应 `ParameterFusion.normalized_modalities` 对两支执行原有 LayerNorm。无新可学习的融合权重、无额外 AV 定位头。

三个粒度的变换和 LayerNorm 各执行一次并缓存。特别是 EventAudioFusion 内 SlotAttention 含随机初始化，所以不能针对 27 组候选分别重新执行该变换。编码器和粒度变换中的随机状态在所有候选间共享这一次实现。

### 4.2 干预与共享预测器

令 V_j、A_j 为上述已归一化的端点（B × T × D）。对于第 k 组候选：

```text
F_j^k = (1 - p_j^k) * V_j + p_j^k * A_j
Z^k = MultiScaleFusion(F_l^k, F_e^k, F_g^k, video_mask)
s^k, e^k = predictor_av(Z^k, mask=video_mask)
saliency^k = saliency_proj_av(Z^k)
```

MultiScaleFusion 原有的三组双向 GRU 及整体融合 GRU 不变。候选搜索只对下游 `down_sample` 与 `predictor_av` 的显式 Dropout 暂时设置 eval 行为，随后逐层恢复原训练状态；下游 GRU 的内部 dropout=0，**保留 GRU 的 train/eval 状态**。这是为了在 CUDA/cuDNN 训练时仍能对选中路径反向传播（不允许把有梯度的 GRU 前向置于 eval）。所有候选使用同一 padding mask 和同一套预测参数。搜索阶段不产生 27 张反向传播图。

在不同独立 forward 之间，原模型 SlotAttention 仍有随机性；这里保证的是一次搜索内的受控比较，而不是跨运行完全确定性。

### 4.3 计算与张量形状

| 张量 | 形状 |
|---|---|
| p0 / ap | [B,1,1] |
| P | [B,27,3] |
| 单粒度缓存 V,A | [B,T,D]，每粒度两份 |
| 单个候选 chunk 的有效批量 | K_chunk × B |
| start/end/saliency 候选预测 | 各 [B,27,T] |
| 评价器特征 H | [B,27,D] |
| 真实/预测收益 | [B,27] |
| 最佳候选索引 | [B] |
| 最终 p_l,p_e,p_g | [B,3] |

`search_candidates` 默认一次解码 3 组候选，保持候选优先顺序，将视频 mask 与端点复制/展开到 K_chunk×B。使用 `torch.no_grad()` 搜索；保存 logits、saliency 和 mask 后池化的摘要，不保留全部候选的序列隐藏层或梯度。全部 27 组都有实际 AV 预测，chunk_size 只影响计算批量/显存，不改变候选集合和选择规则（浮点数舍入误差除外）。较小 chunk 降低峰值显存但增加循环次数。

## 5. 反事实评价与最终三元组

### 5.1 训练期：真实定位收益作为监督

对样本 i 的 27 组预测计算未约简 CE：

```text
R_ik = CE(start_logits_ik, s_label_i) + CE(end_logits_ik, e_label_i)
G_ik = R_i0 - R_ik
```

原始定位头已经 mask 掉 padded positions。计算使用每样本而非 batch mean，并转换为 float32 计算 CE。index=0 的收益恒为 0。标签只在训练 forward 内使用；eval 模式传入 `cf_labels` 会报错。

默认目标直接最大化定位收益（等价于共同最小化定位损失）。可选最小干预约束：

```text
U_ik = G_ik - cf_l1 * sum_j |p_ijk - p0_i|
k_best = argmax_k U_ik   (k=0,...,26)
if U_i,k_best <= cf_margin: k_best = 0
P_final_i = P_i,k_best
```

原始事实 index=0 收益强制为 0，默认 cf_l1=cf_margin=0，只接受严格正收益的修正；平局保留事实，其他最大值的平局按固定方向顺序选首个。不存在“所有 26 个反事实更差仍强制选一个”的错误。若设置正 margin 或 L1，含义是选择净收益最优的干预，不是无约束的最小 CE。

### 5.2 无标签推理：学习反事实收益评价器

真实定位损失仅训练可用。不能在 test 上以真实起止标签选择模型内部候选，否则属于 oracle 标签泄露。

对每组实际预测的融合特征 Z 做 masked mean：

```text
h_ik = sum_t(mask_it * Z_ikt) / max(sum_t mask_it, 1)
x_ik = concat(h_ik, h_i0, P_ik, p0_i)      # 2D+4
q_ik = MLP(x_ik)                           # Linear -> LayerNorm -> GELU -> Linear
Ghat_ik = q_ik - q_i0
L_evaluator = SmoothL1(Ghat[:,1:], stop_gradient(G[:,1:]))
```

预测事实收益恒为 0。MLP 最后一层权重零初始化，所以未更新的评价器不会贸然修正事实。输入特征、候选参数 detach：评价器回归不通过特征或候选影响 PPModule 或主网络。最终推理依然执行 27 组预测，以预测收益 Ghat 替代 G，执行完全相同的联合 argmax 与回退规则，返回所选候选的实际 start/end/saliency，不再插值或额外预测一组三元组。

预测收益不等于真实收益，因此测试时可能选择非 oracle 最优候选或发生性能下降，需要实证评价。oracle 上界仅适合在独立验证集上的诊断，不用于正式测试推理；当前 CLI 默认没有测试 oracle 模式。

## 6. 端到端训练目标与梯度

训练前十轮（或配置延迟阶段）原代码和损失保持不变。启用后：

1. 共享端点、无梯度搜索全部候选，计算真实收益并硬选择。
2. 使用相同端点、原始训练态 Dropout 对事实分支计算有梯度的原始 AV 输出。原始 V、A 预测也按原逻辑执行一次。
3. 若 batch 存在被接受的干预，使用各样本同一 selected p 和同一确定性下游预测方式对选中组合整体重解码，保留梯度；反事实被拒绝的样本使用原事实输出并屏蔽修正损失，不增加重复定位监督。
4. 在 `main.py` 中由 `cf_info['factual_av']` 还原原始损失输入，既有 IA、KD、saliency、boola、CDL 监督不改为反事实监督；对改动样本额外加入选中 AV 定位 CE。

```text
L_IMG = 原始定位 CE + IA + saliency + KD + w_cdl * CDL
L_refine = sum_i 1[k_i != 0] * R_selected_i / max(sum_i 1[k_i != 0], 1)
L_total = L_IMG + cf_eval_lamb * L_evaluator + cf_refine_lamb * L_refine
```

- L_refine 的 R_selected 来自有梯度的重解码；它只加给接受修正的样本。如果整批无修正，直接返回零，不再解码。
- 训练中搜索使用关闭下游 Dropout 的事实与反事实收益，而原始 L_IMG 保留有 Dropout 的真实训练分支。这是刻意区分“可比的干预评价”和“原始训练正则化”。
- argmax 不可微，选择索引不传梯度。L_refine 仍通过已选中的 p_j 对 p0 的解析依赖、V/A 端点及共享 AV 头回传。预测收益学习的 targets 和 features 均 detach，仅更新评价器。
- 原 IA 仍监督 p0，boola 仍由原始音频/视觉定位损失决定；Gaussian/Uniform CDL 仍覆盖三个原始定位头，不引入额外 CF-CDL。这里故意用定位 CE 单独定义反事实收益，避免复合目标混淆。
- `--cf_refine_lamb 0` 可仅学习评价与选择（原 L_IMG 保留），但 `--enable_cf` 下训练要求 cf_eval_lamb>0，否则测试评价器无监督。
- CF 开启但 delta=0 时没有 CF 搜索、回归或修正损失；评价器初始化保持 CPU RNG 状态，原模块与旧基线权重名不变。

## 7. 训练、checkpoint 和测试接口

- 两种模型 `IMGNet` 和 `IMGNet4VLM` 都混入 `CounterfactualMixin`。原始 forward 十元素元组不变；`return_cf=True` 时外层返回 `(outputs, cf_info)`，warm-up 或关闭 CF 时 cf_info=None。
- 启用 CF 时训练 forward 的 AV 输出是被选分支的输出，cf_info 同时包含 factual_av、evaluator_loss、refine_loss、oracle_gain、selected_p、index、p0、predicted_gain、delta。测试 forward 不接收 cf_labels，不计算 oracle_gain/evaluator_loss/refine_loss。
- CF 开启后每个完整 epoch 结束评估一次，默认 `--cf_checkpoint_selection test`，恢复原始 IMG 的测试集 R@1 IoU=0.7 最优 checkpoint 选择（相同分数时保留更新的权重，原比较为 >=），但仅 CF 已启用的阶段参与最佳值竞争；warm-up 仍记录测试指标，不保存为最佳 CF checkpoint。可选择 `val`（必须有验证集，按验证集成绩选择）、`auto`（有验证集选 val-best，否则保存最新 active checkpoint）、`latest`（只保存最新 active checkpoint，评估仅监控）。`--cf_no_test_monitor` 禁止训练期间测试并将 test 策略覆盖为 auto。关闭 CF 时保留原基线评估间隔和 test-best 选择。注意默认 test-best 是复现原实验协议的选择，不是独立测试集上的无偏最终指标；正式泛化评估建议使用独立验证集或固定训练轮数。
- checkpoint 持久化当前 active_delta 与评价器权重；独立测试加载保存的 configs.json 与 checkpoint。旧 checkpoint 默认仍能 strict 加载，但不能把无评价器的旧权重当成已训练的 CF checkpoint。
- 测试模式依据实际文本特征选择 IMGNet 或 IMGNet4VLM，修正原测试模式总实例化 IMGNet 的问题。
- 选择器在测试时完全不读取起止位置标签；`eval_test` 的 GT 时间戳仅用于计算最终指标。保存预测时记录 cf_p0、cf_p_local、cf_p_event、cf_p_global、cf_index、cf_predicted_gain、cf_delta；评价日志报告 CF correction rate。
- 每个 epoch 独立记录终端损失与 checkpoint 目录内的 `train_losses.csv`，含原始 AV/V/A、IA、KL、CDL、saliency、total loss、CF evaluator/refine、oracle gain、change rate、p_warm、delta、cf_active。训练 loss 均为 batch 均值；total loss 为实际加权目标，分项为原始统计量。TensorBoard 保留原 loss tag，新增 total/saliency loss 和 cf/delta、cf/evaluator_loss、cf/refine_loss、cf/oracle_gain、cf/change_rate；warm-up 阶段 CF 分项为 0，评估指标单独使用 val/test-monitor/test 命名。原 eval_results.txt、eval_resultsa.txt、eval_resultsv.txt 持续记录评估结果并标明 split。

## 8. 使用方法

| 参数 | 默认 | 含义 |
|---|---:|---|
| `--enable_cf` | false | 新功能显式开启 |
| `--cf_checkpoint_selection` | test | test-best（恢复原协议）、val-best、auto（有 val 则 val-best 否则 latest）、latest |
| `--cf_no_test_monitor` | false | CF 训练禁止测试监控；test-best 覆盖为 auto |
| `--cf_start_epoch` | 10 | 零基索引，必须 >=10，训练 epochs 必须大于此值 |
| `--cf_beta` | 0.9 | 指数调度系数，0 <= beta <1 |
| `--cf_delta_max` | 0.5 | 相对扰动上界，(0,1] |
| `--cf_ramp_epochs` | 20 | 展开轮数，之后固定；0 表示不固定 |
| `--cf_chunk_size` | 3 | 每个无梯度解码 chunk 的候选数 |
| `--cf_margin` | 0 | 必须超过的净收益 |
| `--cf_l1` | 0 | 干预 L1 惩罚权重 |
| `--cf_eval_lamb` | 1 | 收益评价器损失权重，训练时需 >0 |
| `--cf_refine_lamb` | 1 | 选中反事实定位损失权重 |

示例 Charades + I3D（沿用该分支相应 Gaussian CDL 配置作为示例，而不是实验最优结论）：

```bash
python main.py --task charades --mode train --visual_features i3d \
  --gpu_idx 0 --seed 515 --epochs 100 --batch_size 16 \
  --w_cdl 2.0 --cdl_type gaussian --gaussian_sigma 0.3 \
  --enable_cf --cf_start_epoch 10 --cf_beta 0.9 \
  --cf_delta_max 0.5 --cf_ramp_epochs 20 --cf_chunk_size 3 \
  --cf_eval_lamb 1.0 --cf_refine_lamb 1.0 --suffix gaussian_cf_seed0515
```

不传 --enable_cf 即原训练。启用 CF 又未指定 suffix 时默认 cf，避免覆盖无 suffix 的主实验配置；已有 .t7 的 CF 训练目录拒绝复用。每个新实验建议使用唯一 suffix；CF 的 TensorBoard 日志也使用该 suffix。原有 bash 运行脚本未改默认行为；若要使用它们批量跑 CF，需要给 main.py 调用附加上面参数及不同的 suffix。

独立测试（使用同一 task、visual_features、确定 checkpoint 路径所需的 suffix）：

```bash
python main.py --task charades --mode test --visual_features i3d \
  --gpu_idx 0 --enable_cf --suffix gaussian_cf_seed0515 \
  --save_predictions cf_predictions.pkl
```

测试会从 configs.json 恢复训练配置，并从 checkpoint buffer 恢复真正的 delta。如果 OOM，先减小 `--cf_chunk_size`（最小 1）或 batch_size；27 个候选的下游解码仍有真实成本。

## 9. 测试与可复现实验

在 IMG 的 PyTorch / Transformers 环境、仓库根目录执行：

```bash
python -m unittest discover -s tests -p 'test_counterfactual.py' -v
python -m compileall -q main.py model warm_up.py util/runner_utils.py tests/test_counterfactual.py
```

测试覆盖：
1. warm-up 分界、指数调度、固定阶段、异常参数；
2. 候选数量、方向、三轴次序、相对步长、边界与事实索引；
3. 每样本联合选择、margin/L1 和事实回退；
4. chunk 等价性、padding mask 与每样本 CE；
5. 评价器初始事实回退、输入梯度隔离和 checkpoint 半径持久化；
6. Dropout 状态恢复及 GRU 反向传播；
7. 三粒度缓存端点与原融合计算一致（固定随机种子）；
8. 带标签的训练 oracle 与无标签推理、所选 p 的梯度、训练/测试拒绝标签；
9. 两个完整模型的合成输入、padding、旧 checkpoint 参数名称/关闭 CF 的兼容性、warm-up 等价性、训练反向传播与推理接口。

提交前在当前工作环境执行 Python 编译检查及 12 项测试发现：4 个无 PyTorch 依赖的调度测试通过，其余 8 个张量/模型测试因环境未安装 PyTorch 被跳过，因此不能声称完成 PyTorch 前向、反向、GPU 或数据集实测。完整模型 smoke test 还需原 IMG 的 Transformers/IPython 等依赖。应在实际训练环境以以上命令复验，确保测试没有 skip，再运行小批量真实特征及至少 11 epoch 的检查（或用合成输入直接激活半径）。未提交任何虚构指标或实验结果。

建议独立消融：
- 原 Gaussian-v3（不传 --enable_cf）。
- 固定半径 CF（--cf_beta 0，其余相同）。
- Epoch 渐进 CF（--cf_beta 0.9，比较不同 ramp_epochs/max）。
- 仅评价器/搜索（--cf_refine_lamb 0）与完整 CF。
- margin、L1 和训练期 CF 修正率；验证集 oracle 最优收益与学习评价器收益之间的差距。
- 若要证明增益来自反事实推理而非增加粒度自由度，还应额外实现直接预测三个 p、单粒度干预（6组）和联合干预（26组）对照；这些额外对照不在本次默认实现中。

注意事项：多候选搜索增加运行时间；学习评价器在测试时不保证找到真实最佳候选。较大的半径可能破坏本来良好的音频融合，较小半径可能没有足够可辨识收益。评价器只输入融合摘要及候选参数，可能缺少充分的定位上下文。严格实验应使用预先固定的独立验证划分确定所有超参数和 checkpoint、最后一次测试，不应依赖测试集选择半径。以上均为设计说明和实现验证范围，不是已证实的性能提升。

## 10. 文件索引

| 文件 | 职责 |
|---|---|
| `model/counterfactual.py` | 27组候选构造、分块搜索、收益、硬选择、无标签评价器及两模型共用 mixin |
| `model/layers.py` | 三个融合模块可缓存的端点接口；旧融合行为不变 |
| `model/IMGNet.py` | IMGNet、IMGNet4VLM 接入 CF，原返回接口兼容 |
| `warm_up.py` | Epoch 动量式反事实半径调度 |
| `main.py` | CLI、phase gate、原训练损失及 CF 损失、checkpoint 策略 |
| `util/runner_utils.py` | 无标签推理与输出选择诊断 |
| `tests/test_counterfactual.py` | 调度、搜索、梯度、数据形状和完整模型消融相关测试 |


