# Gaussian-v3 多粒度反事实融合：实现细节

> 本文记录 **历史 learned/search 模式**（495dbdd）的完整实现细节。
> 当前默认 simple 模式取消收益评价器、独立损失权重和半径冻结，详见
> [三超参数反事实融合与12组消融](counterfactual_simple_ablation.md)。
> 本文中的默认值/命令请仅用于显式旧模式，不用于新 simple 训练。

## 1. 目标、约束与范围

本实现保留 Gaussian-v3 已有 PPModule、IA 监督、Gaussian/Uniform CDL、音视频/单模态定位、显著性与 KD 损失。新增的是模型内部的反事实干预：对于同一个视频–文本查询，保持输入、编码特征、三个融合粒度的音视频变换及共享 AV 预测器参数不变，只干预三个融合系数，并选择一组联合最优候选。

- 原始事实为 P0 = (p0, p0, p0)，其中 p0 是原始 PPModule 的标量输出；原 IA 监督保持不变。默认 learned 模式新增三个独立的可学习样本级残差修正头，而不是三个全局常数或直接替换 PPModule。
- 事实之外的干预按局部 (local)、事件 (event)、全局 (global) 三个维度联合枚举。训练时依据真实定位误差评价全部候选，最优三元组作为修正头的监督；默认推理直接输出学习到的连续三元组，无需 27 次搜索。保留原 search 模式和可选精确候选推理作为对照；禁止把测试标签传给模型。
- oracle 优先最优联合组合，不是分别选择三个粒度的局部最优。不对最佳候选和原始 p0 做动量平均。learned 模式的实际融合系数由修正头产生，不保证恰好等于任何离散候选；需要严格选取候选时使用 search 推理。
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

例：p0=0.4、delta=0.5，三个候选水平为 [0.2,0.4,0.7]；(+,0,-) 对应 (0.7,0.4,0.2)。选中时作为 learned 修正头的联合监督目标，search 模式则直接使用该三元组。

## 4. 受控反事实预测

### 4.1 保持不变的量

同一个训练/推理 forward 内，文本、视觉、音频编码和查询交互只执行一次。原始 `LocalAudioFusion`、`EventAudioFusion`、`GlobalAudioFusion` 分别暴露 `modalities(v,a,mask)` 以获取原始融合前的视觉、音频张量。对应 `ParameterFusion.normalized_modalities` 对两支执行原有 LayerNorm。融合操作及 AV 定位头不变；learned 模式新增三粒度系数预测头，不新增 AV 定位头。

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
| oracle 最佳候选索引 | [B] |
| oracle P* / 实际预测 P_hat | 各 [B,3] |
| 修正头输入（每个粒度） | [B,2D+1] |
| 修正头 signed residual | [B,3] |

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
P_oracle_i = P_i,k_best
```

原始事实 index=0 收益强制为 0，默认 cf_l1=cf_margin=0，只接受严格正收益的修正；平局保留事实，其他最大值的平局按固定方向顺序选首个。不存在“所有 26 个反事实更差仍强制选一个”的错误。若设置正 margin 或 L1，含义是选择净收益最优的干预，不是无约束的最小 CE。

### 5.2 可学习的三粒度参数修正头（默认 learned）

旧版本只有一个可学习的 PPModule 标量 p0；反事实搜索/硬选取本身不可微，旧 L_refine 的三个梯度通过同一个 p0 汇聚。虽有收益评价器可学习，它不直接预测三个独立的参与度。本版本新增 `CounterfactualCorrector`，训练时将 P_oracle 作为显式伪标签（包括回退至 P0 的样本）。

对于每个粒度 j ∈ {l,e,g}，复用 §4 的归一化端点 V_j,A_j，对时间采用相同 mask 池化，输入与参数为：

```text
x_j = concat(masked_mean(V_j.detach()), masked_mean(A_j.detach()), p0.detach())  # [B,2D+1]
r_j = MLP_j(x_j)                         # 三组独立参数: Linear -> LayerNorm -> GELU -> Linear(1)
u_j = tanh(r_j)                          # [-1,1]
p_hat_j = p0 + delta * [max(u_j,0)*(1-p0) + min(u_j,0)*p0]  # p0 此处 detach
P_hat = (p_hat_l,p_hat_e,p_hat_g)
```

三组 MLP 最后一层权重和 bias 均初始化为 0，故初始 u_j=0、P_hat=P0，不是随机覆盖原事实。用有界相对残差而非无界 logit 残差，是为了严格保留已设定的 epoch 动量干预范围：

```text
p0*(1-delta) <= p_hat_j <= p0+delta*(1-p0)
```

u_j=-1/0/+1 对应原离散候选（tanh 有限输入时端点通常只能近似）。各粒度可以独立变化，P_hat 不需要等于 P_oracle 或任一候选。

以每个样本的**联合最优三元组**为监督，用当前半径归一化误差，避免展开初期 delta 很小导致伪标签损失/梯度过小：

```text
E = (P_hat - stop_gradient(P_oracle)) / max(delta, 1e-6)
L_parameter = SmoothL1(E, zeros_like(E))
MAE = mean(abs(P_hat - P_oracle))            # 无归一化的诊断，不加入 loss
```

所有样本（包括 oracle 认为应保持 P0 的样本）都参加 L_parameter。oracle 目标、输入摘要和 p0 锚点 detach，因此该显式参数监督只更新三个新修正头；它们不是直接登记为 nn.Parameter 的相同全局 p，而是三个随样本变化的预测函数。CF 选中定位损失也会更新修正头（见 §6），原 PPModule 仍由原始 IMG/IA 路径训练。

### 5.3 收益评价器与两种无标签推理

原收益评价器保留，使同一 learned checkpoint 也能进行精确离散搜索的对照实验。对每组实际预测融合特征 Z：

```text
h_ik = sum_t(mask_it * Z_ikt) / max(sum_t mask_it, 1)
x_ik = concat(h_ik, h_i0, P_ik, p0_i)      # 2D+4
q_ik = MLP(x_ik)                           # Linear -> LayerNorm -> GELU -> Linear
Ghat_ik = q_ik - q_i0
L_evaluator = SmoothL1(Ghat[:,1:], stop_gradient(G[:,1:]))
```

预测事实收益恒为 0，最后一层权重零初始化。输入摘要和候选参数 detach，评价器只通过收益回归更新自身。

- **learned（默认）**：直接预测 P_hat，经原 MultiScaleFusion + AV 定位头，编码、端点和有效 AV 解码各只执行一次。不运行 27 组候选、不使用 GT、不使用收益评价器选择。这是通过反事实监督习得参数生成，而不再是推理时重新搜索。预测值不一定是某个离散候选，也不保证是真实收益最优。
- **search（可选）**：执行全部 27 组预测，以 Ghat 替代真实 G，沿用联合 argmax 与事实回退规则，并返回实际选中的候选预测。该路径仍是离散候选，可在 learned checkpoint 上用 --cf_inference search 测试。
- **旧 search-only 训练对照**：--cf_mode search 不创建修正头，行为为旧版，只训练收益评价器和选中 oracle 的定位损失；用于与 learned 参数学习比较。

真实定位损失只在训练用作 oracle；无论哪条测试路径，都不能访问起止标签。预测收益/学习修正均不保证真实改进，需要实验验证。

## 6. 端到端训练目标与梯度

前十轮（或配置延迟阶段）保留原代码损失；delta=0 不搜索、不调用修正头。启用后：

1. 共享端点、无梯度搜索全部候选，计算真实收益并硬选择 P_oracle。
2. 使用相同端点、原始训练态 Dropout 对事实分支重新计算有梯度的原始 AV 输出。原 V、A 预测仍执行一次。
3. learned 模式由三个可学习的修正头预测 P_hat，L_parameter 比较 P_hat 和 P_oracle；使用 P_hat（而非 oracle）重解码实际 AV 输出，参与定位梯度计算。搜索和定位修正路径均暂时关闭下游显式 Dropout，保持 GRU 模式、共享特征不变。
4. `main.py` 使用 cf_info['factual_av'] 保持旧 IA/KD/saliency/boola/CDL 和事实定位损失；额外定位 CE 仍只对 oracle 接受干预的样本求平均。即使整批没有改进样本，L_parameter 仍学习回到 P0；learned AV 输出仍与实际修正头预测一致。

```text
R_learned_i = CE(start(P_hat_i), s_label_i) + CE(end(P_hat_i), e_label_i)
L_IMG = 原始定位 CE + IA + saliency + KD + w_cdl * CDL
L_refine = sum_i 1[k_i != 0] * R_learned_i / max(sum_i 1[k_i != 0], 1)
L_total = L_IMG + cf_eval_lamb * L_evaluator
                + cf_refine_lamb * L_refine
                + cf_param_lamb * L_parameter
```

| 梯度源 | 原 PPModule | 三修正头 | 共享端点/AV 头 | evaluator |
|---|---|---|---|---|
| 原 L_IMG | 是 | 否 | 是 | 否 |
| L_parameter | 否（锚点 detach） | 是 | 否（输入摘要 detach） | 否 |
| L_refine（learned） | 否（直接锚点 detach） | 是 | 是 | 否 |
| L_evaluator | 否 | 否 | 否 | 是 |

L_refine 的有梯度混合仍使用未 detach 的 V/A 端点，因此可训练共享编码/融合及预测器；只将修正头的输入摘要和 p0 分支 detach。原有事实路径对 PPModule 的监督未改变。oracle argmax 不可微，保留无梯度是刻意设计，而不是停止所有 CF 参数学习。模型构建时通过 nn.ModuleList 注册三头，先于原 optimizer 构建，因此其参数包含在 model.named_parameters() 与 AdamW 中。

在 search-only 模式，L_parameter=0，L_refine 仍使用旧的选中 oracle p 并回传至 p0 和端点；该模式没有三个独立的修正头。--cf_refine_lamb 0 可仅学习 P 监督与评价器；--cf_param_lamb 0 可消融显式反事实参数监督，仅用修正定位 CE 训练头，二者在 learned 训练中不能同时为 0。评价器回归权重仍需为正以保留 search 推理可用性。

新诊断：cf/parameter_loss 是归一化 P 监督损失；cf/parameter_mae 是实际 p 误差；cf/change_rate 是历史 oracle 接受比率（不是实际预测）；cf/applied_change_rate 是实际三元组相对 p0 的变化比例（任一维差异 >1e-6）；cf/corrector_grad_norm 是 total_loss.backward() 后、梯度裁剪前所有修正头参数的 L2 梯度范数，按 batch 平均到 epoch。warm-up/search-only 无修正头梯度，记录 0；active 训练中个别 batch 的零梯度仍可能是 oracle 全退回且预测正确，不必然是 bug。可使用单元测试中的 optimizer.step 前后比较直接验证参数更新。

## 7. 训练、checkpoint 和测试接口

- 两种模型 `IMGNet` 和 `IMGNet4VLM` 都混入 `CounterfactualMixin`。原始 forward 十元素元组不变；`return_cf=True` 时外层返回 `(outputs, cf_info)`，warm-up 或关闭 CF 时 cf_info=None。
- 启用 CF 时训练 forward 的 AV 输出是实际使用的三元组预测（learned 模式 P_hat，search 模式 P_oracle），cf_info 除 factual_av/evaluator_loss/refine_loss/selected_p/p0/delta 外，还包含 parameter_loss、parameter_mae、oracle_index、oracle_p、oracle_gain、changed、method。learned 模式实际输出没有离散 index 或 predicted_gain，设为 None。测试 forward 不接收 cf_labels，不计算 oracle 目标和训练损失。
- CF 开启后每个完整 epoch 结束评估一次，默认 `--cf_checkpoint_selection test`，恢复原始 IMG 的测试集 R@1 IoU=0.7 最优 checkpoint 选择（相同分数时保留更新的权重，原比较为 >=），但仅 CF 已启用的阶段参与最佳值竞争；warm-up 仍记录测试指标，不保存为最佳 CF checkpoint。可选择 `val`（必须有验证集，按验证集成绩选择）、`auto`（有验证集选 val-best，否则保存最新 active checkpoint）、`latest`（只保存最新 active checkpoint，评估仅监控）。`--cf_no_test_monitor` 禁止训练期间测试并将 test 策略覆盖为 auto。关闭 CF 时保留原基线评估间隔和 test-best 选择。注意默认 test-best 是复现原实验协议的选择，不是独立测试集上的无偏最终指标；正式泛化评估建议使用独立验证集或固定训练轮数。
- checkpoint 持久化当前 active_delta、评价器权重、learned 模式的 cf_corrector 三头权重；独立测试加载保存的 configs.json 与 checkpoint。旧 CF configs.json 未包含 cf_mode 时自动使用 search 架构，维持 strict 加载，不能把无修正头的旧 checkpoint 当作已训练 learned 模型。测试新 checkpoint 不应改 cf_mode（架构），如需对照只改 --cf_inference search。
- 测试模式依据实际文本特征选择 IMGNet 或 IMGNet4VLM，修正原测试模式总实例化 IMGNet 的问题。
- 选择器在测试时完全不读取起止位置标签；`eval_test` 的 GT 时间戳仅用于计算最终指标。保存预测时记录 cf_p0、cf_p_local、cf_p_event、cf_p_global、cf_index、cf_predicted_gain、cf_delta、cf_method；learned 推理无离散 index/gain，保存 None。评价日志报告实际 CF correction rate（实际 p 相对 p0 变化比例）。
- 每个 epoch 独立记录终端损失与 checkpoint 目录内的 `train_losses.csv`，含原始 AV/V/A、IA、KL、CDL、saliency、total loss、CF evaluator/refine/parameter loss、parameter MAE、corrector gradient norm、oracle gain、oracle/applied change rate、p_warm、delta、cf_active。训练 loss 均为 batch 均值；total loss 为实际加权目标，分项为原始统计量。TensorBoard 保留原 loss tag，新增 total/saliency loss 和 cf/delta、cf/evaluator_loss、cf/refine_loss、cf/oracle_gain、cf/change_rate、cf/parameter_loss、cf/parameter_mae、cf/applied_change_rate、cf/corrector_grad_norm；warm-up 阶段 CF 分项为 0，评估指标单独使用 val/test-monitor/test 命名。原 eval_results.txt、eval_resultsa.txt、eval_resultsv.txt 持续记录评估结果并标明 split。

## 8. 使用方法

| 参数 | 默认 | 含义 |
|---|---:|---|
| `--enable_cf` | false | 新功能显式开启 |
| `--cf_mode` | learned | learned 三修正头参数学习；search 为旧反事实选择对照 |
| `--cf_inference` | auto | auto 有修正头则 learned、否则 search；可显式选择 search 精确候选 |
| `--cf_param_lamb` | 1.0 | 半径归一化的 P_oracle 监督权重 |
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
| `--cf_refine_lamb` | 1 | 实际 learned p（或 legacy oracle p）的额外定位损失权重 |

示例 Charades + I3D（沿用该分支相应 Gaussian CDL 配置作为示例，而不是实验最优结论）：

```bash
python main.py --task charades --mode train --visual_features i3d \
  --gpu_idx 0 --seed 515 --epochs 100 --batch_size 16 \
  --w_cdl 2.0 --cdl_type gaussian --gaussian_sigma 0.3 \
  --enable_cf --cf_mode learned --cf_start_epoch 10 --cf_beta 0.9 \
  --cf_delta_max 0.5 --cf_ramp_epochs 20 --cf_chunk_size 3 \
  --cf_eval_lamb 1.0 --cf_refine_lamb 1.0 --cf_param_lamb 1.0 --suffix gaussian_cf_learned_seed0515
```

不传 --enable_cf 即原训练。启用 CF 又未指定 suffix 时默认 cf，避免覆盖无 suffix 的主实验配置；已有 .t7 的 CF 训练目录拒绝复用。每个新实验建议使用唯一 suffix；CF 的 TensorBoard 日志也使用该 suffix。原有 bash 运行脚本未改默认行为；若要使用它们批量跑 CF，需要给 main.py 调用附加上面参数及不同的 suffix。

独立测试（使用同一 task、visual_features、确定 checkpoint 路径所需的 suffix）：

```bash
python main.py --task charades --mode test --visual_features i3d \
  --gpu_idx 0 --enable_cf --suffix gaussian_cf_learned_seed0515 \
  --save_predictions cf_predictions.pkl
```

测试会从 configs.json 恢复训练配置，并从 checkpoint buffer 恢复真正的 delta；默认 learned 推理不搜索，如果希望在同一 checkpoint 上精确选择 27 组候选，加 --cf_inference search。训练以及 search 推理的 27 个候选有实际成本，OOM 时先减小 --cf_chunk_size（最小 1）或 batch_size。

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

新增测试包括三头相反方向的梯度、真实 SGD step 后权重与参与度变化、半径边界、oracle 目标/原 p0 梯度隔离、L_refine 对三头的梯度及 learned 无搜索推理；完整两个 IMG 模型测试覆盖新修正头。提交前在当前工作环境执行 Python 编译检查及 13 项测试发现：4 个无 PyTorch 依赖的调度测试通过，其余 9 个张量/模型测试因环境未安装 PyTorch 被跳过，因此不能声称已完成实际 PyTorch 参数更新、前向、反向、GPU 或数据集实测。完整模型 smoke test 还需原 IMG 的 Transformers/IPython 等依赖。应在实际训练环境以以上命令复验，确保测试没有 skip，再运行小批量真实特征及至少 11 epoch 的检查（或用合成输入直接激活半径）。未提交任何虚构指标或实验结果。

建议独立消融：
- 原 Gaussian-v3（不传 --enable_cf）。
- 固定半径 CF（--cf_beta 0，其余相同）。
- Epoch 渐进 CF（--cf_beta 0.9，比较不同 ramp_epochs/max）。
- 原 search-only（--cf_mode search）与 learned 参数学习；同一 learned checkpoint 的 --cf_inference auto/search 对比。
- 仅 oracle P 监督（--cf_refine_lamb 0）、仅 learned CE（--cf_param_lamb 0）与完整双损失。
- margin、L1 和训练期 CF 修正率；验证集 oracle 最优收益与学习评价器收益之间的差距。
- 若要证明增益来自反事实监督而非增加粒度自由度，应比较同样修正头的 --cf_param_lamb 0（仍以 oracle 接受样本控制额外 CE）与完整模型，并进一步加入不依赖 oracle 门控的直接三 p 预测、单粒度干预（6组）和联合干预（26组）等严格对照。后两类额外实验未在本次实现。

注意事项：多候选搜索增加训练及 search 推理时间；默认 learned 推理不需要搜索，但其连续预测和可选评价器均不保证真实最优。较大的半径可能破坏本来良好的音频融合，较小半径可能没有足够可辨识收益。评价器只输入融合摘要及候选参数，可能缺少充分的定位上下文。严格实验应使用预先固定的独立验证划分确定所有超参数和 checkpoint、最后一次测试，不应依赖测试集选择半径。以上均为设计说明和实现验证范围，不是已证实的性能提升。

## 10. 文件索引

| 文件 | 职责 |
|---|---|
| `model/counterfactual.py` | 27组候选构造、分块搜索、收益、硬选择、三可学习修正头、无标签评价器及两模型共用 mixin |
| `model/layers.py` | 三个融合模块可缓存的端点接口；旧融合行为不变 |
| `model/IMGNet.py` | IMGNet、IMGNet4VLM 接入 CF，原返回接口兼容 |
| `warm_up.py` | Epoch 动量式反事实半径调度 |
| `main.py` | CLI、phase gate、原训练损失及 CF 损失、checkpoint 策略 |
| `util/runner_utils.py` | 无标签推理与输出选择诊断 |
| `tests/test_counterfactual.py` | 调度、搜索、梯度、数据形状和完整模型消融相关测试 |



