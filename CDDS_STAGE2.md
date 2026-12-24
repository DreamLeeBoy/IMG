# IMG-CDDS 第二阶段 · 同视频时刻对比

默认训练把[双路径解耦](CDDS_STAGE1.md)与语义分布采样联合优化。这里的阶段表示模块顺序，无需先训练或加载第一阶段的权重。对应 [CDDS 第 3.2 节](https://arxiv.org/pdf/2603.05566#page=4)，负样本设计针对视频时刻检索。

## 从一个例子理解损失

视频有 10 个有效时刻，编号 0 到 9，GT 是闭区间 [3, 5]，边界缓冲为 1。取映射后的时刻 4 作为锚点。

| 位置 | 在该锚点的 InfoNCE 中如何使用 |
| --- | --- |
| 4 | 原语义向量为唯一正例 |
| 3、5 | 属于同一 GT，忽略 |
| 2、6 | 位于缓冲区，忽略 |
| 0、1、7、8、9 | 同视频背景负例 |
| 其他样本和 padding | 不进入分母 |

若同一视频中这条查询还标注了 [8, 9]，则 7、8、9 一起排除。训练索引按视频 ID 和完整分词序列匹配，缺失分词时回退到查询 ID。IV2 额外读取训练 JSONL 的后续时间窗，原来的第一个窗口继续用于定位。无法识别未标注的重复事件和所有语义近义句。

## 数据流和梯度

1. `model/IMGNet.py` 在跨模态交互前解耦视频 V、音频 A 及两路文本。前向网络使用完整有效序列。GT 只在训练损失中定义前景、背景和排除区。
2. `model/cdds.py` 的 `DistributionSampler` 分别处理 V–文本、A–文本。每个方向用当前批次有效 GT 和词的通道均值及方差近似高斯 KL。每个源通道按 KL 取最小的 K 个目标通道，再按相似度、可学习软阈值和 KL 加权。K 控制通道数，与时刻数无关。
3. `_paired_map` 在每个配对样本内部计算源值的经验分位数，到目标通道的有序值中线性插值，再按通道权重组合。同值使用平均秩。排名与通道选择是离散操作，选中的目标值、通道权重和作为对比键的原语义向量可接收梯度。跨样本共享通道统计，采样值和对比候选都来自当前样本。
4. 时间方向对每个有效 GT 锚点计算 `-log(exp(s_pos) / (exp(s_pos) + sum(exp(s_bg))))`。分数是余弦相似度除以温度。先按掩码筛选，再对有效锚点平均。无背景时跳过时间方向。反向用映射词对比同一查询中的原词，同位置为正，其余有效词为负。只有一个有效词或 GT 只有一个时刻时，跳过词方向。无有效配对的行不参与对齐。
5. 映射语义与对应位置的私有组件拼接，重建停止梯度的原嵌入。GT 外背景仅作为时间对比的负例，仍参与整段视频的常规解耦、重建和 IMG 训练。
6. 每路对齐损失取时间和词方向的算术平均，跳过的方向按零计。音频按 IMG 的相关性判断筛选，音频对齐与交叉重建再乘批次有效音频比例。推理不需要 GT、采样器或对比损失。

默认 `L = L_IMG + warm * (0.1 * align + 0.05 * text_modal + 0.01 * within_modal + 0.1 * reconstruction + 0.05 * x_reconstruction + 0.01 * separation)`。其中 `align = vt + audio_fraction * at`，前 5 轮线性升至全权重。默认宽度 128，深度 2，K 为 8，温度 0.1，GT 两侧各留 1 个时间步。以上取值是实验起点。

## 实验与复测

在仓库根目录运行。编号 01 为 Charades-STA I3D，02 为 Charades-STA CLIP + SlowFast，03 为 Charades-STA InternVideo2，04 为 ActivityNet I3D。脚本固定种子 515，默认依次训练四组，每组 100 轮、批大小 16。先用 `DRY_RUN=1` 预览可跳过数据检查。

```bash
DRY_RUN=1 bash run_img_main_experiments_seed0515.sh
EXPERIMENT=01 GPU_IDX=0 bash run_img_main_experiments_seed0515.sh
EXPERIMENT=01 VARIANT=stage1 bash run_img_main_experiments_seed0515.sh
EXPERIMENT=01 VARIANT=legacy CDDS_ARCH=unet bash run_img_main_experiments_seed0515.sh
EXPERIMENT=01 VARIANT=img bash run_img_main_experiments_seed0515.sh
```

- `temporal` 默认开启双路解耦和时刻对比。设置 `CDDS_XREC_WEIGHT=0` 可单独观察对比学习的增益，设置 `CDDS_BG_MARGIN=0` 可去掉缓冲区。
- `stage1` 将对齐与交叉重建权重同时置零，直接跳过分布采样。
- `legacy` 默认使用原 MLP 和批次采样。指定 `CDDS_ARCH=unet` 可固定解耦结构，对比两套采样及损失策略。
- `img` 关闭整个 CDDS 模块。

每次运行在 `experiments/` 下独立保存 `run_manifest.csv`、`summary_main_results.csv` 和分组训练日志及检查点。TensorBoard 的 `cdds/vt_time`、`vt_word`、`at_time`、`at_word` 分别记录两个方向的损失。`cdds/bg_coverage` 表示批次中同时存在有效 GT、查询和可用背景的样本比例。该值偏低时可检查片段长度和缓冲区。

复测时将训练命令的 `--mode train` 改成 `--mode test`，保留任务、特征、模型名称及目录。例如，设 `RUN` 为某次默认实验的输出目录，可运行以下命令。

```bash
python main.py --mode test --task charades --visual_features i3d --gpu_idx 0 \
  --model_dir "$RUN/01" --model_name IMG_temporal --seed 515
```

原分支训练期间按测试集 R@1、IoU=0.7 选检查点。汇总表取同一步的四项指标。正式比较建议使用独立验证集选模。原 IMG 事件槽在评估时仍有随机初始化，复测数值可能有波动。
