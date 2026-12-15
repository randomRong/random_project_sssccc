# AWM + score centering（G6）

在官方 AWM 代码（[scxue/advantage_weighted_matching](https://github.com/scxue/advantage_weighted_matching)，commit `5513aef`）上加 score centering。所有改动都用环境变量控制，**不设环境变量时行为和官方代码完全一样**。

## 文件

| 文件 | 说明 |
|---|---|
| `score_center_awm.py` | 后验、分组、GHuber 权重、中心化（约 90 行）。复制到 AWM 仓库的 `advantage_weighted_matching/flow_grpo/` |
| `train_sd3_awm.patch` | 对 `advantage_weighted_matching/scripts/train_sd3_awm.py` 的补丁 |
| `test_score_center_awm.py` | CPU 单元测试 |

## 安装

```bash
cd advantage_weighted_matching            # AWM 仓库根目录, commit 5513aef
cp <this_dir>/score_center_awm.py advantage_weighted_matching/flow_grpo/
git apply <this_dir>/train_sd3_awm.patch
python <this_dir>/test_score_center_awm.py $PWD/advantage_weighted_matching   # -> ALL TESTS PASSED
```

## 环境变量

score centering：

| 变量 | 默认 | 含义 |
|---|---|---|
| `AWM_SC` | `0` | `1` 打开 score centering |
| `AWM_SC_MODE` | `plain` | `plain`：方案 (c)；`ghuber`：方案 (a)，见下 |
| `AWM_SC_ALPHA` | `0.1` | 温度 T = alpha · D，D = `x_t[0].numel()`（512² 时为 16·64·64 = 65536） |

补丁里还有几项和 score centering 无关、为 8×A100-40GB 加的开关，同样默认关闭：

| 变量 | 作用 |
|---|---|
| `AWM_GRAD_CKPT=1` | 对 transformer 开梯度检查点（40G 卡上 CFG 4.5 训练需要） |
| `AWM_EVAL_EMPTY_CACHE=1` | 评测前后 `torch.cuda.empty_cache()` |
| `AWM_EVAL_ONLY=1` | 只跑一次评测就退出 |
| `AWM_LORA_PATH=...` | 评测时加载的 LoRA（ml_collections 不能从命令行覆盖值为 `None` 的字段） |
| `AWM_REWARD_WORKERS=N` | reward 线程数（默认 8；PaddleOCR 不是线程安全的，OCR 任务要设成 1） |

## 实现

后验和 `sd35/baselines/score_center/score_center.py` 的写法完全一样（距离对所有元素**求和**，分母 2Tt²，自身留在 bank 里，m̂ 停止梯度）：

```
rho_j(z) = softmax_j( -||x_t - (1-t) X_j||^2 / (2 T t^2) ),   T = alpha * D
```

- **bank**：每个 epoch 把所有 GPU 上 rollout 的最终 clean latent `next_latents[:, -1]` 收集到一起（logical rank 下按 canonical 顺序），按 prompt 文本分组。同一个 prompt 的全部 rollout（默认 24 个，含自身）构成该 prompt 的 bank。
- **A 的口径**：m̂ 用官方训练里实际使用的 advantage，即先截断到 ±`adv_clip_max`(5)，再乘 `advantage_max / adv_clip_max`(1/5)。bank 里每个样本的 A_j 也是这个口径。
- **逐行计算**：每个训练行（样本 × 训练时间步）用它自己的 (x_t, t) 算 ρ 和 m̂，然后 A → A − sg(m̂)。中心化之后**不再截断**。
- **其余不变**：两项 KL（对预训练模型 CFG 4.5 速度的 KL，β = 0.003；对 EMA 的 KL，系数 1）、GHuber、时间步采样都不变。官方配置下 `num_inner_epochs=1`、`off_policy=False`，ratio 的值恒为 1，PPO 截断（`clip_range=1`，区间 [0, 2]）不起作用，所以直接替换 A 即可。
- **要求**：`per_prompt_stat_tracking=True`，`loss_type='exp_first'`（官方 GenEval / OCR / PickScore 配置都满足）。

### 两种模式

AWM 的匹配项是 GHuber（`weighting='ghuber'`, `ghuber_power=p=0.5`）：

```
mse_i   = mean((v_theta - u_i)^2)
log pi_i = -(t/p) (mse_i^p - eps^p)
grad    = A_i * g_i * grad mse_i,   g_i = t * mse_i^(p-1)
```

所以有效权重是 A_i·g_i，g_i 依赖 u_i。

- **`plain`（方案 c）**：m̂ = Σ_j ρ_j A_j。在 GHuber 下"匹配 rollout 分布"那一项只是近似消掉。
- **`ghuber`（方案 a）**：m̂ = Σ_j ρ_j A_j g_j / Σ_j ρ_j g_j。满足 Σ_j ρ_j g_j (A_j − m̂) = 0，在 GHuber 下也能严格消掉。g_j 用当前模型输出（停止梯度）和 bank 样本的隐含目标 u_j = (x_t − X_j)/t 计算（AWM 的目标是 noise − clean）；公共因子 t 在比值中约掉。`weighting` 不是 `ghuber` 时，g_j 为常数，自动退化成 `plain`。

### 日志

新增 `sc_ess_mean`、`sc_ess_collapsed_fraction`（ESS < 1.5 的比例）、`sc_m_hat_abs_mean`、`sc_centered_adv_abs_mean`。每个 epoch 的第一个 batch 会检查 bank 里自身那一项与本地 clean latent 完全一致，不一致直接报错。

## 温度

`AWM_SC_ALPHA` 就是 τ。在上面的公式下：

| T = τ·D | τ（`AWM_SC_ALPHA`，D = 65536） |
|---|---|
| 10 | 1.526e-4 |
| 1000 | 0.01526 |
| 6553.6 | 0.1（NFT + SC 在 OCR 上的 O3 用的值） |

参考：O3（NFT + SC，OCR，CFG 4.5，T = 6553.6，组大小 24）200 次更新的后验诊断（`sd35/analysis/centering_diagnostics.py`）：

| t 区间 | <0.37 | 0.37–0.53 | 0.53–0.65 | 0.65–0.75 | >0.75 |
|---|---|---|---|---|---|
| ESS | 1.0 | 1.25 | 4.6 | 17.7 | 23–24 |
| g（Ã 对 A 的回归斜率） | 0.00 | 0.06 | 0.42 | 0.86 | 0.97–1.0 |

后验 logit 差约为 ((1−t)/t)²·‖X_i − X_j‖²/(2T)。按上表反推 ‖X_i − X_j‖² ≈ 0.9·D，若 T = 10，过渡点会移到 t ≈ 0.97 附近。

## 状态

- CPU 单元测试通过（分组、ρ 归一化、常数 advantage 中心化后为 0、隐含目标等于 AWM 目标、g 与 autograd 一致、方案 (a) 的零均值性质、非 GHuber 时退化为 plain）。
- 补丁已在 8×A100-40GB 上用于 AWM 基线（`AWM_SC` 未打开）；**打开 `AWM_SC` 的 GPU 训练还没跑过**。

## 请核对

1. 你的 (c) 版本里 m̂ 用的 A 是哪个口径（原始的 per-prompt 标准化 advantage，还是截断、缩放后的）？中心化后有没有再截断？
2. 温度：T = 10 时，距离是对所有元素求和还是取平均？分母是不是 2Tt²？
3. bank 是否只包含同一个 prompt、同一个 epoch 的 rollout，并包含自身？
4. 两项 KL 是否保持官方设置不变？
