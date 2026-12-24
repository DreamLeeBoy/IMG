# IMG-CDDS 第一阶段 · 双路径解耦

本页说明 [CDDS 第 3.1 节图 2 与式 (1)–(4)](https://arxiv.org/pdf/2603.05566#page=3) 对应的双路径解耦模块。完整训练默认同时启用[第二阶段的分布对齐](CDDS_STAGE2.md)。

## 接入位置

`model/IMGNet.py` 的 `vt_at_interact` 供 `IMGNet` 和 `IMGNet4VLM` 共用。四路输入均取自原 IMG 模态内编码之后、首次跨模态注意力之前。每个视频或音频时间步对应一个 token，查询沿用原来的词或预提取文本 token。输入已经包含位置信息，保持长度，不加入 CLS，不再做空间切块。解耦不接收 GT 或音频相关性标签。

| 对应项 | 代码中的运算 |
| --- | --- |
| 式 (1) | `TokenEncoder` 沿时间或词序列做两层 ViT 编码。每路编码一次，保存各层输出，末层为 H。 |
| 式 (2) | 训练时生成 z 组与 H 同形的独立高斯噪声。每组先通过共享的单层 ViT 噪声编码器，再计算 `H_hat = H + E_n(delta)`。 |
| 式 (3) | 同一组 H_hat 分别送入语义和私有解码器。每层执行 ViT，将结果与对应的干净编码层输出拼接，再经线性层从 2D 投影回 D。由深到浅逐层跳连。 |
| 式 (4) | 对各组解码结果分别求算术平均，得到语义和私有组件。padding 在注意力中被排除，输出的无效位置置零。 |

### 复现边界

- [原文第 4.2 节](https://arxiv.org/pdf/2603.05566#page=6) 使用 D=512，编码器和每个解码器各两层。为兼容 IMG 保持 `--dim 128` 的默认值，以下训练命令显式选 512。该参数控制整个 IMG 隐藏维度。两种宽度默认写入不同目录。
- 原文未指定 z、噪声方差、跳连合并方式、推理时是否保留随机扰动。沿用分支初值 z=2、标准差 0.05，标准差作用于噪声编码前的输入。采用拼接跳连与线性投影，评估时解耦模块只执行一次无噪声前向。原 IMG 事件槽的独立随机初始化保持原状。
- 采用 pre-LN、GELU、4D 前馈层，头数和 dropout 沿用 IMG 配置。每路各自编码，语义和私有解码器共享该路的编码结果。四路共用一个噪声编码器。默认视觉与 Query-V 共用语义解码器，音频与 Query-A 另用一个。两路文本共用文本私有解码器。用 `--cdds_semantic_sharing independent` 可切换到四个独立语义解码器。
- 仅运行第一阶段时，设置 `VARIANT=stage1` 关闭语义采样与交叉重建。保留重建、分离、私有分量一致性、定位、显著性、蒸馏及音频重要性损失。

## 运行与验证

在仓库根目录运行测试。

```bash
python -m unittest discover -s tests -p "test_cdds*.py" -v
```

使用论文宽度和深度在 Charades-STA 上启动训练，需事先具备原项目所需的特征文件。批量大小根据显存调整。

```bash
python main.py --mode train --task charades --visual_features i3d --gpu_idx 0 --seed 515 --dim 512 --cdds_arch unet --cdds_depth 2 --cdds_noise_samples 2 --cdds_noise_std 0.05 --cdds_align_weight 0 --cdds_xrec_weight 0
```

- 改用预提取的 CLIP+SlowFast 文本和视频特征时传入 `--visual_features clip+sf`。评估时保持训练命令的结构和目录选项，并改用 `--mode test`。
- `--cdds_arch mlp` 复现旧版双 MLP 与原采样损失默认权重。`--no_cdds` 复现不带解耦的 IMG。评估旧权重时使用原来的 `--model_name`，缺少架构字段的旧 CDDS 配置按 MLP 加载。两种模型的权重结构不同。
- 若要在新解耦结构上复测旧的采样模块，显式设置 `--cdds_contrast legacy --cdds_align_weight 0.1 --cdds_xrec_weight 0.05`。
- 当前分支训练时沿用测试集选模逻辑。正式报告指标前宜独立划出验证集。此实现的合成测试只验证数值、梯度、保存和加载，不代表检索精度。

## 后续对齐接口

训练时使用已有的 `return_aux=True`，第 11 个输出为解耦字典。未开启此选项时，推理仍返回原有的 10 项预测。

```python
aux = outputs[-1]            # outputs 来自 model(..., return_aux=True)
v0,  vs,  vm  = aux["v"]    # [B, T, D]
a0,  a_s, am  = aux["a"]    # [B, T, D]
tv0, tvs, tvm = aux["tv"]   # [B, L, D]
ta0, tas, tam = aux["ta"]   # [B, L, D]

# 仅计算当前解耦模块的辅助损失，不需要起止标签
losses = model.cdds.compute_losses(aux, video_mask, cdds_q_mask,
                                   sample_alignment=False)
```

每个三元组的第一项是停止梯度的原嵌入，用作重建目标。第二、三项保留梯度。后续 VT 对齐读取 `vs, tvs`，AT 对齐读取 `a_s, tas`。使用对应的有效时间和词掩码，不能把 padding 当成有效候选。
