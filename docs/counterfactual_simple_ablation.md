# Gaussian-v3：三超参数反事实融合与 12 组全因子消融

## 1. 新版本范围

启用 `--enable_cf` 后默认使用 `--cf_mode simple`。该模式只引入三个需要研究的超参数，保留原始 PPModule、原 IA/定位/KD/saliency/Gaussian CDL 目标，以及独立的局部、事件、全局可学习残差修正头。训练仍比较原始事实和 26 组联合反事实；测试直接预测三个连续参与度。旧实现保留为显式历史模式，避免破坏旧模型及 checkpoint。

| 新模式超参数 | 默认 | 本实验水平 |
|---|---:|---|
| `cf_delta_max`：相对干预半径上界 D | 0.3 | 0.2、0.3、0.5 |
| `cf_beta`：Epoch 指数更新系数 β | 0.9 | 0（固定）、0.9（渐进） |
| `cf_lamb`：统一反事实目标权重 λ | 1.0 | 0.5、1.0 |

固定 PPModule warm-up 为前 10 个 Epoch（零基 e=0…9），不设置独立 plateau/ramp 结束时间；不引入 margin、L1 干预惩罚或收益评价器。原 `--cf_start_epoch`、`--cf_ramp_epochs`、`--cf_margin`、`--cf_l1`、`--cf_eval_lamb`、`--cf_param_lamb`、`--cf_refine_lamb` 仅用于历史模式或兼容固定值；simple 下修改固定值会报错。实现管理参数（chunk、GPU、日志、checkpoint 策略等）不属于方法的科学超参数。

## 2. Epoch 动量构造

设 e 是零基 Epoch 索引：

```text
e < 10:  δ(e) = 0
e >= 10: t = e - 10 + 1
         δ_t = D * (1 - β^t)
```

等价更新 δ_t = β δ_(t−1) + (1−β) D，δ_0=0。不再在固定 Epoch 冻结半径。β=0 直接使用 D；β=0.9 渐进扩大、90 个 active Epoch 后达到 D 的约 99.9924%。两种调度共享同一个理论上界；最佳 checkpoint 可能早于收敛，因此记录实际半径并不能假定两个选中 checkpoint 的半径严格相同。该实验比较的是调度路径（包括早期半径），不是同一有限半径轨迹下的单独速度变化。

D ∈ (0,1]，β ∈ [0,1)，λ > 0。Epoch 1–10 不执行 CF 搜索或附加损失，原始 PPModule 仍学习；第 11 个 Epoch 开始强制 p_warm=1，原 p0 作为事实锚点。不是基于梯度的 momentum optimizer，也不是对候选收益做 EMA。

## 3. 反事实构造、选择与监督

每个样本计算原始 p0，PPModule 的监督不变。设三个轴 j ∈ {local,event,global}，方向 d_j ∈ {-1,0,+1}：

```text
p_j(d_j) = p0 + δ_t [max(d_j,0)(1-p0) + min(d_j,0)p0]
P0 = (p0,p0,p0)
P_k = (p_local(d_l), p_event(d_e), p_global(d_g))
```

27 组候选（1 事实 + 26 反事实方向），其中单粒度 6、双粒度 12、三粒度 8。p0 饱和时可能存在数值等价方向，不保证 26 个不同数值。共享一次编码、三个融合端点及预测器参数；逐 chunk 批量调用原 AV decoder，no_grad，暂时关闭下游显式 Dropout（GRU 保持原模式，内部 dropout 为零）。未引入新的预测器。simple 不计算 evaluator 所需的池化摘要。

```text
F_j(P_k) = (1 - p_j^k) V_j + p_j^k A_j
R_k = CE(start_k,s_true) + CE(end_k,e_true)
G_k = R_0 - R_k
k* = argmax_k G_k,  k ∈ {0,…,26}
P* = P_(k*)
```

事实索引固定为 0；它的收益固定为 0。如果所有非事实候选收益 <=0（包括相同数值/平局），选择事实；非事实之间同一最大值采用固定方向排序。没有额外 margin/L1 权重。训练用真实标签，只搜索不反传；测试绝不传入真实标签。

## 4. 可学习参数与统一反事实目标

每个修正头的输入是对应粒度的 masked mean(V_j)、masked mean(A_j) 和 p0，三者 detach。独立的 Linear(2dim+1,dim) → LayerNorm → GELU → Linear(dim,1)，末层零初始化。输出为：

```text
u_j = tanh(MLP_j(features_j))
p_hat_j = detach(p0) + δ_t [max(u_j,0)(1-detach(p0)) + min(u_j,0)detach(p0)]
P_hat = (p_hat_local, p_hat_event, p_hat_global)
```

p_hat_j 在 [p0(1−δ_t), p0+δ_t(1−p0)] 内，初始恰好为 p0。实际学习到的连续值不一定属于离散候选。P* 是按当前模型和标签得到的动态 oracle 伪标签，并非真实参与度标签。

```text
L_parameter = SmoothL1((P_hat - stop_gradient(P*)) / max(δ_t,1e-6), 0)
R_hat_i = CE(start(P_hat_i),s_i) + CE(end(P_hat_i),e_i)
L_refine = sum_i 1[k*_i != 0] R_hat_i / max(sum_i 1[k*_i != 0], 1)
L_CF = L_parameter + L_refine
L_total = L_IMG + λ * L_CF
```

L_parameter 对全 batch 求平均（包括回退事实）；L_refine 对 oracle 严格改善样本求平均，整批没有接受时为零。L_IMG 始终使用原事实 AV 预测，原 PPModule、boola、Gaussian CDL、单模态定位、KD、saliency 不变。搜索的 CE 仅用于比较，真正训练三个修正头的是 L_parameter 和实际 P_hat 的重解码 CE。

| 梯度来源 | 三修正头 | 原 PPModule | 共享编码/AV |
|---|---|---|---|
| L_IMG | 否 | 是 | 是 |
| L_parameter | 是 | 否（detach） | 否（输入 detach） |
| L_refine | 是 | 否（直接锚点 detach） | 是 |

原优化器遍历 model.named_parameters()，在构造优化器前注册三个 MLP。simple 不创建收益评价器，checkpoint 的实际扰动半径保存在 `cf_active_delta` buffer；推理仅使用已训练修正头，不再搜索 27 组。旧 `learned`（修正头+评价器）及 `search`（评价器+离散搜索）仍可运行，且原 checkpoint 的 `cf_evaluator.active_delta` 和参数名称保持不变。simple 不支持 `--cf_inference search`，因为不存在评价器。未启用 CF 的基线不新增参数或 buffer。

## 5. 12 组全因子实验

统一脚本 `run_img_gaussian_cf_ablation.py` 固定 Charades、I3D、seed=515、100 epochs、batch_size=16、w_cdl=2.0、gaussian_sigma=0.3，按以下顺序串行运行（单卡）。没有额外 baseline 或重复 seed 混入 12 组。

| 编号 | D | β | λ |
|---:|---:|---:|---:|
| 01 | 0.2 | 0.0 | 0.5 |
| 02 | 0.2 | 0.0 | 1.0 |
| 03 | 0.2 | 0.9 | 0.5 |
| 04 | 0.2 | 0.9 | 1.0 |
| 05 | 0.3 | 0.0 | 0.5 |
| 06 | 0.3 | 0.0 | 1.0 |
| 07 | 0.3 | 0.9 | 0.5 |
| 08 | 0.3 | 0.9 | 1.0 |
| 09 | 0.5 | 0.0 | 0.5 |
| 10 | 0.5 | 0.0 | 1.0 |
| 11 | 0.5 | 0.9 | 0.5 |
| 12 | 0.5 | 0.9 | 1.0 |

比较同一 D、λ 下 β=0/0.9，估计渐进调度相对于固定半径的效果；其他主效应同理。全因子允许检查交互，但每组仅一个 seed，因此不能据此声称统计显著性或稳健的最优设置。若用于完整论文，还需独立 CF-off baseline、重复 seed 和验证集选择。

```bash
# 先预览12个实际命令，不创建文件、不训练
python run_img_gaussian_cf_ablation.py --dry-run

# 启动全部12组，以下不需要再手动拼接 main.py 参数
python -u run_img_gaussian_cf_ablation.py --gpu-idx 0 --run-tag cf12_seed0515

# GPU 显存不足时只调节 chunk（不改变科学参数或候选集合）
python -u run_img_gaussian_cf_ablation.py --gpu-idx 0 --chunk-size 1 --run-tag cf12_smallchunk

# 可按编号重新执行部分实验；必须使用新 run-tag，不复用旧模型目录
python -u run_img_gaussian_cf_ablation.py --gpu-idx 0 --only 7 8 --run-tag retry_0708
```

脚本默认 `--checkpoint-selection test`，遵循此前用户要求的历史 test-best 协议：每个 epoch 都测试，仅 CF 激活后按 R@1 IoU=0.7 选择 checkpoint（平分取后轮）。测试集调参/选模型会产生信息泄漏，不能把这种结果称为独立泛化结果。现有 Charades 数据处理没有独立 val split；严格论文实验需另建训练/验证划分后用 `--checkpoint-selection val`（若无 val 会报错），或用预先固定的 latest 训练策略并避免根据测试表现选超参数。脚本的 latest 仍遵循历史监控设置，可报告 test-monitor，但不按该指标保存模型。

## 6. 输出与复现

- 默认每个脚本批次唯一 run-tag（时间戳+PID），也可手动指定；同一目录拒绝复用。
- `--dataset_cache_suffix` 是存储复用参数，不是方法超参。该批次12组共享同一预处理缓存 key；各训练重新加载特征，首轮建缓存后和后续命中缓存均在 loader/model 初始化前重新设定 RNG。脚本子进程设置同一个 PYTHONHASHSEED。独立 GPU/CUDA 操作不保证跨硬件逐位确定性。
- 每组 checkpoint 名由 D、β、λ、run-tag、seed 唯一确定，保留独立 TensorBoard、原始 eval_results.txt、训练 CSV。
- `logs/gaussian_cf_ablation/<run-tag>/commands.txt`：计划命令清单；各组 `.log`：完整训练 stdout/stderr；`summary.csv`：已完成组的 checkpoint 对应 epoch、split、cf_delta、R1@0.3/0.5/0.7、mIoU、状态、exit code、日志与 checkpoint 路径。训练失败立即停止，记录失败行，不伪造指标；使用新 run-tag 和 --only 恢复所需组合。
- 前台运行时，训练子进程的 stdout/stderr（包括 tqdm 的逐批进度）同步输出到终端和独立 .log 文件；长时间没有输出时每 30 秒打印 PID 和运行时长，不设置自动超时。Ctrl+C 终止本脚本启动的训练进程组，保留日志和 interrupted 状态。不应根据有心跳就认定 GPU 正在训练，实际进度以子进程日志为准。
- 若训练异常，终端显示具体 traceback（如果子进程有输出）及退出码/信号，summary.csv 的 failure_reason 保留失败说明。SIGKILL 仅表明被强制终止，可能是系统 RAM OOM 或外部终止，需结合系统日志确认；CUDA out of memory 应检查显存，必要时用 --chunk-size 1 而不改变候选集合。脚本不会吞掉错误或自动继续错误实验。使用新 run-tag 与 --only 重跑所需组合，避免覆盖旧结果。
- 新 `eval_metrics.csv` 逐次记录实际评估及是否保存 checkpoint；脚本读取最新一条实际保存的 active checkpoint 记录，并验证对应 .t7 存在，而非各指标分别取最大值。
- 新训练日志 `cf_loss` = L_parameter+L_refine，`cf_weighted_loss` =实际加入总损失的辅助项；simple 的后者等于 λ·前者，`cf_evaluator_loss=0`（历史日志列兼容）。保留 cf_parameter_mae、cf_oracle_gain、cf_change_rate、cf_applied_change_rate、cf_corrector_grad_norm、cf_delta。warm-up 的这些 CF 损失/梯度为零是正常现象。
- 单独测试某一 checkpoint（训练配置和共享 dataset cache key 会恢复；实际半径从 checkpoint buffer 加载）：

```bash
python main.py --task charades --mode test --visual_features i3d --gpu_idx 0 \
    --suffix gaussian_cf_simple_cf12_seed0515_d0p3_b0p9_l1p0_seed0515
```

## 7. 验证范围

```bash
python -m unittest discover -s tests -p 'test_cf_ablation.py' -v
python -m unittest discover -s tests -p 'test_counterfactual.py' -v
python run_img_gaussian_cf_ablation.py --dry-run
```

提交前：Python 编译通过；11 个脚本/配置纯 Python 测试（含真实轻量子进程实时输出、心跳、信号退出和失败汇总）通过；此前 4 个原调度测试通过；dry-run 验证恰好 12 个唯一组合，mock subprocess 测试验证 12 条结果、日志、命令落盘。当前工作环境未安装 PyTorch，9 个张量/模型测试跳过，无法运行真实参数更新、GPU 或 Charades 训练。张量测试已覆盖 simple 无评价器、strict checkpoint 半径、实际优化器 step、训练标签隔离、无搜索推理和两种完整模型接口。务必在 IMG 环境复验再执行全部 12 组。没有任何真实实验结果被提前生成。

历史机制及详细端点/张量形状见 [旧版实现文档](counterfactual_implementation.md)。
