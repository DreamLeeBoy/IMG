# E1：TiRex-2 启发的时序 Slot Attention 改造

## 1. 实现目标

E1 在 IMG 原有 EventAudioFusion 分支中加入两个相互配合的模块：

1. **双向时序混合（Bidirectional Temporal Mixing）**：在 Slot Attention 提取事件槽之前，分别对视频和音频时间序列建模。
2. **非对称模态分组 Slot Attention（Asymmetric Modality-Grouped Slot Mixing）**：把视频槽和音频槽拼接后做跨槽注意力，但限制信息流方向。

E1 不替换 IMG 的定位头、推理过程或 Gaussian-CDL。原有 AV/V/A 三个定位分支、Start/End 监督、音频重要性预测以及 Gaussian-CDL 均保持原样。

## 2. TiRex-2 参考依据与迁移边界

本实现参考 TiRex-2 的以下设计：

- 时间混合器沿时间轴处理每个变量；其双向分支对同一序列做正向与反向建模，并将两个方向的结果融合。
- 变量混合器在每个时间位置沿变量轴做多头注意力。
- 非对称注意力允许目标查询读取协变量键，但禁止协变量查询读取目标键。
- 注意力模块采用预归一化、残差连接和 FFN。

参考代码位置：

- NX-AI/tirex-2/src/tirex2/model/component/variate_mixing_block.py
- NX-AI/tirex-2/src/tirex2/model/component/attention_block.py
- NX-AI/tirex-2/src/tirex2/model/component/bi_xlstm.py
- NX-AI/tirex-2/src/tirex2/model/component/slstm_block.py

**重要区别：** TiRex-2 面向流式预测。它对目标和过去协变量使用前向 xLSTM，只对未来已知协变量使用权重共享的反向分支，并通过非对称 Mask 保证目标因果性。IMG 是离线视频时刻定位，完整视频和音频片段在推理时均可见，因此 E1 对视频、音频两路都使用双向时序建模；这里的非对称 Mask 不再声称保证预测因果性，而是用于保持音频槽的模态纯度。

为了避免把 TiRex-2 的 xLSTM/Triton 内核及其依赖整体引入 IMG，E1 使用一个**正反向共享权重的单向 GRU**实现双向时序混合。这是结构思想迁移，不是 TiRex-2 xLSTM 的逐层复刻。

## 3. E1 的数据流

输入：

- 视频时序特征 v：形状 [B, T, D]
- 音频时序特征 a：形状 [B, T, D]
- 有效时间掩码 va_mask：形状 [B, T]
- 音频重要性权重 ap

### Stage 1：双向时间混合

分别处理视频和音频。先做 LayerNorm，再使用同一 GRU 权重分别运行正向与反向序列：

- 正向分支读取从序列开头到当前位置的上下文；
- 反向分支读取从序列末尾到当前位置的上下文；
- 拼接两个方向的输出，线性映射回 D 维；
- 使用残差连接和预归一化 FFN。

变长视频通过 pack_padded_sequence 处理；反向分支只反转每个样本的有效前缀，不会把 Padding 混入有效时间区域。

### Stage 2：时序条件化的事件槽提取

沿用 IMG 原有的两个 Slot Attention：

- 视频槽：SlotAttention_v(v_time, va_mask)
- 音频槽：SlotAttention_a(a_time, va_mask)

每个槽的形状为 [B, K, D]。与原始实现相比，槽从包含前后文信息的特征序列中提取。

### Stage 3：非对称模态分组槽混合

将槽按 [Video slots, Audio slots] 的顺序拼接。定义注意力 Mask，行表示 Query，列表示 Key：

| Query \ Key | Video slots | Audio slots |
|---|---:|---:|
| Video slots | 允许 | 允许 |
| Audio slots | 禁止 | 允许 |

等价地，块 Mask 为：

    [[1, 1],
     [0, 1]]

因此：

- 视频槽可以读取视频槽和音频槽；
- 音频槽只能读取音频槽；
- 音频信息可以流向视频定位表征；
- 视频信息不会反向污染音频槽。

注意力输出经过残差连接和 FFN，再拆分为更新后的视频槽和音频槽。

**设计解释：** 视频是最终时刻定位的目标模态，音频是辅助模态。允许视频槽读取音频槽，可以让音频事件线索帮助视频定位；禁止音频槽读取视频槽，则使音频槽仍然表达音频自身的信息。这样，音频槽不会因为已经吸收视频语义而失去模态可解释性。

这只是 E1 的结构性归纳偏置，不等价于证明音频包含有效语义，也不保证性能必然提升。

### Stage 4：回写时间序列并融合

沿用 IMG 的 CrossMultiHeadAttentionBlock：

- 音频时间特征查询更新后的音频槽；
- 视频时间特征查询更新后的视频槽；
- 最后沿用 IMG 原有的音频重要性门控：
  F_event = (1 - ap) * LN(v_tilde) + ap * LN(a_tilde)

Padding 位置在输出处再次清零。

## 4. 代码修改清单

| 文件 | 修改 | 作用 |
|---|---|---|
| model/layers.py | 新增 SharedBiGRUTimeMixer | 正反向共享权重的双向时序混合 |
| model/layers.py | 新增 AsymmetricGroupSlotMixer | 视频/音频槽的非对称分组注意力 |
| model/layers.py | 新增 EventAudioFusionE1 | 将两个模块接入事件槽融合路径 |
| model/IMGNet.py | 修改两个模型类的 EventAudioFusion 构建逻辑 | 根据 slot_arch 选择 baseline 或 E1 |
| main.py | 新增 --slot_arch 参数 | 控制实验结构，默认保持 baseline |
| tests/test_e1_slot_mixer.py | 新增 | 检查 Padding、梯度、非对称信息流和输出形状 |

## 5. 启动方式

默认仍使用原始 Slot Attention：

~~~bash
python main.py --task charades --mode train --gpu_idx 0 --slot_arch baseline
~~~

仅启用双向时序混合（E1-T）：

~~~bash
python main.py --task charades --mode train --gpu_idx 0 --slot_arch e1_t
~~~

启用完整 E1（双向时序混合 + 非对称槽交互）：

~~~bash
python main.py --task charades --mode train --gpu_idx 0 --slot_arch e1
~~~

Gaussian-CDL 的数据集/特征默认参数逻辑不变。也可以显式传入现有实验参数，例如：

~~~bash
python main.py --task charades --mode train --gpu_idx 0 \
    --visual_features i3d \
    --slot_arch e1 \
    --cdl_type gaussian \
    --w_cdl 2.0 \
    --gaussian_sigma 0.3 \
    --seed 515
~~~

训练日志会打印 [SLOT CONFIG] slot_arch=e1。configs.json 会保存该配置，测试时沿用 checkpoint 中的 slot_arch。

## 6. 兼容性与实验约束

1. slot_arch 默认值为 baseline，不改变原有实验结构。
2. --slot_arch e1_t 启用双向时序混合但关闭非对称槽交互；--slot_arch e1 启用完整 E1。
3. E1 新增了时序 GRU、方向融合层和槽注意力参数，不能直接用 baseline checkpoint 进行 strict=True 加载；E1 应从头训练。
4. Gaussian-CDL 的损失定义、权重、带宽和 Start/End 接入位置均未改动。
5. 推理接口没有改动；训练和测试必须使用同一 slot_arch。
6. 该提交只加入代码与单元测试。单元测试和真实 Charades 训练仍需在项目运行环境中执行，不能将代码提交等同于实验有效性证明。

## 7. 验收测试

在项目环境中运行：

~~~bash
python -m unittest tests.test_e1_slot_mixer
python -m unittest tests.test_uniform_cdl
~~~

重点检查：

- 变长序列的 Padding 不参与反向时序建模；
- GRU 正反向共用同一组参数，且梯度有限；
- 改变视频槽不会改变非对称注意力输出的音频槽；
- 改变音频槽能够影响视频槽；
- E1 输出维度与原 EventAudioFusion 相同；
- Gaussian-CDL 的原有测试仍然通过。

## 8. 建议的有效性实验

至少对比以下三组，其他设置、随机种子和训练预算保持一致：

| 实验 | Slot 结构 | CDL |
|---|---|---|
| Baseline | 原始 EventAudioFusion | Gaussian-CDL |
| E1-T | 双向时序混合 + 原始独立槽 | Gaussian-CDL |
| E1-T+A | 双向时序混合 + 非对称槽混合 | Gaussian-CDL |

其中 E1-T 是必要的消融：它可以区分收益来自双向时序建模，还是来自跨模态非对称槽交互。建议至少使用 3 个随机种子，并同时报告 R@1 IoU=0.3/0.5/0.7、mIoU、参数量和推理耗时。只有多种子结果稳定改善，才能支持 E1 有效的结论。
