# Stage3 DMD 蒸馏实验日志

## 项目背景

基于 Causal-Forcing (a093ca5) 的 I2V（Image-to-Video）DMD 蒸馏训练。目标是将多步 ODE 模型蒸馏为 4 步生成模型。

- **Generator**: Wan2.1-Fun-1.3B-InP（1.3B I2V 模型）
- **Stage2 基线**: ODE 训练 3000 步得到的 chunk-wise I2V 模型
- **训练框架**: DMD (Distribution Matching Distillation)
- **代码基线**: Causal-Forcing commit a093ca5

---

## 实验总览

| 轮次 | 核心探究问题 | 关键发现 |
|------|-------------|---------|
| R1-R3 | I2V DMD 基础可行性 | 1.3B I2V 教师+判别器效果不佳，200步后退化 |
| R4 | I2V 条件传递方式 | 多种条件路由方式均未解决问题 |
| R5 | 模型容量差异 | 14B I2V 教师+1.3B 判别器在 200 步效果正常，但 400/600 步退化 |
| R6 | 超参数调优 | guidance_scale、critic lr 等调整未根本解决问题 |
| R7 | **EMA 机制验证** | **确认 EMA 是所有退化问题的根本原因** |

---

## R7 实验详情（关键轮次）

### 实验设计

| 实验 | 教师模型 | 判别器 | 学习率 | EMA 设置 | 目的 |
|------|---------|--------|--------|----------|------|
| exp1 | 14B I2V | 1.3B I2V | lr=2e-6, lr_critic=4e-7 | ema_start_step=0 | 基线（细粒度步数） |
| exp2 | 14B I2V | 1.3B I2V | lr=5e-7, lr_critic=1e-7 | ema_start_step=0 | 低学习率验证 |
| exp3 | 1.3B I2V | 1.3B I2V | lr=2e-6, lr_critic=4e-7 | ema_start_step=0 | 模型规模影响 |
| exp4 | 14B I2V | 1.3B I2V | lr=2e-6, lr_critic=4e-7 | **ema_start_step=999999（禁用）** | **EMA 对照实验** |

所有实验共同配置：
- 每 50 步保存一次 checkpoint（log_iters=50）
- 训练 500 步（max_iters=500）
- 每个 checkpoint 同时保存 generator 和 generator_ema 权重
- 8 卡训练（total_batch_size=8）

### 实验结果

**关键发现：exp4（禁用 EMA）训练到 500 步仍然正常，没有出现之前任何实验中观察到的退化现象。**

对比分析：
- exp1（有 EMA）：generator 原始权重效果正常，但 EMA 权重随步数增加逐渐退化
- exp4（无 EMA）：500 步全程正常，`_ema` 和 `_gen` 推理结果完全一致（因为 fallback 到同一个 generator 权重）

---

## 根因分析：EMA 为什么导致退化

### 1. EMA 在 DMD 训练中的角色

在当前代码中，EMA **不参与训练过程本身**（不参与 loss 计算、不参与 backward simulation、不影响梯度）。EMA 的唯一作用是：

```
每次 generator 梯度更新后 → EMA 做一次滑动平均 → 保存 checkpoint 时写入 EMA 权重
```

EMA 更新公式（`ema_weight = 0.99`）：
```
EMA_weight = 0.99 × EMA_weight + 0.01 × generator_weight
```

### 2. 问题机制

DMD 训练的特点：
- `dfake_gen_update_ratio = 5`：每 5 步才更新 1 次 generator
- generator loss 波动范围：0.14 ~ 0.84（极大波动）
- 训练步数极短（100-500 步，generator 实际只更新 20-100 次）

在这种场景下：

**(a) EMA 的"记忆惯性"与稀疏更新冲突**
- `decay=0.99` 的有效记忆窗口约 100 步
- 但 generator 每 5 步才更新 1 次，100 步中 generator 只更新了 20 次
- EMA 权重严重偏向早期的、还没充分训练的权重

**(b) 高噪声梯度 + EMA = 稀释有效信号**
- DMD 的 generator loss 波动极大
- Generator 原始权重虽有波动但整体方向正确
- EMA 把好的和坏的更新都平滑在一起，稀释了有效训练信号

**(c) 短训练中的数学问题**
```
step 50:  EMA ≈ 90% 初始权重（generator 只更新了 10 次）
step 100: EMA ≈ 82% 初始权重
step 200: EMA ≈ 67% 初始权重
step 500: EMA ≈ 37% 初始权重
```
即使到 500 步，EMA 中仍有 37% 是初始权重（Stage2 权重），实际上是在做 Stage2 和 DMD 训练后权重的加权混合。

### 3. 历史实验中的 EMA 影响回溯

| 实验 | ema_start_step | 200步效果 | 400步效果 | 原因 |
|------|---------------|-----------|-----------|------|
| R5-exp2 | 200 | ✅ 正常（保存的是 generator 权重） | ❌ 退化（保存的是 EMA 权重） | 200步 checkpoint 判断 `200 < 200` 为 False，保存 generator |
| R4 所有实验 | 200 | ✅ 可接受 | ❌ 退化 | 同上 |
| R7-exp4 | 999999（禁用） | ✅ 正常 | ✅ 正常 | 始终保存 generator 权重 |

**结论：之前所有"200步效果好、400步退化"的现象，根本原因都是 EMA，而非 DMD 训练本身的问题。**

---

## 关于 a093ca5 代码正确性的评估

### 结论：a093ca5 的训练代码逻辑是正确的，问题出在 EMA 配置和保存策略上

详细分析：

### 1. 训练逻辑（✅ 正确）

a093ca5 中的 DMD 训练核心逻辑（`model/dmd.py`、`trainer/distillation.py` 的训练循环）是正确的：
- generator_loss 计算正确
- critic_loss 计算正确
- I2V 条件编码和传递正确
- 梯度更新逻辑正确

**证据**：R7-exp4 禁用 EMA 后，使用完全相同的训练代码，500 步全程效果正常。

### 2. EMA 配置（⚠️ 不适合短训练场景）

上游原始配置 `ema_start_step: 200` + `ema_weight: 0.99` 是为 **大规模训练**（8节点×8卡=64卡，训练 100-200 步，有效 batch 远大于我们的配置）设计的。在我们的小规模训练中（4-8卡，训练 200-600 步），这个配置不合适。

**但这不是代码 bug**，而是配置不匹配。上游 README 推荐训练 100-200 步，在 64 卡环境下 `ema_start_step=200` 意味着 EMA 在训练末期才启用，影响很小。

### 3. Checkpoint 保存策略（⚠️ 上游设计缺陷）

a093ca5 原始的 `save()` 函数存在一个**设计缺陷**（这是上游原始代码就有的）：

```python
# 原始代码（a093ca5 和上游 8e1ef8f 完全一致）
def save(self):
    if self.config.ema_start_step < self.step:
        state_dict = {"generator_ema": self.generator_ema.state_dict()}
    else:
        state_dict = {"generator": generator_state_dict}
```

问题：当 `ema_start_step < step` 时，**只保存 EMA 权重，丢弃了 generator 原始权重**。这意味着一旦超过 ema_start_step，就无法回退到 generator 原始权重进行推理。

**我们的修复**（当前版本）：始终同时保存 generator 和 generator_ema：
```python
state_dict = {"generator": generator_state_dict}
if self.generator_ema is not None and self.config.ema_start_step < self.step:
    state_dict["generator_ema"] = self.generator_ema.state_dict()
```

### 4. 我们添加的代码修改（✅ 对训练无影响）

在 a093ca5 基础上我们添加的修改（DMD 诊断日志、条件路由实验标记等）在 R7-exp4 中均处于默认/关闭状态，**对训练逻辑无任何影响**。

### 总结

| 组件 | 状态 | 说明 |
|------|------|------|
| DMD 训练核心逻辑 | ✅ 正确 | generator_loss、critic_loss、I2V 条件处理均正确 |
| EMA 实现代码 | ✅ 正确 | EMA_FSDP 的初始化、更新逻辑本身没有 bug |
| EMA 配置参数 | ⚠️ 不适配 | `ema_weight=0.99` + `ema_start_step=200` 不适合短训练 |
| Checkpoint 保存策略 | ⚠️ 上游缺陷 | 超过 ema_start_step 后只保存 EMA，丢弃 generator（上游原始代码就是如此） |
| 我们的代码修改 | ✅ 无影响 | 所有实验控制标记在默认配置下不生效 |

---

## 后续建议

1. **所有 DMD 训练禁用 EMA**：设置 `ema_start_step: 999999`，直接使用 generator 原始权重
2. **如果未来需要 EMA**：
   - 大幅降低 decay（如 0.9 或 0.8）
   - 或等训练步数足够多（>5000 步）再启用
3. **保持修复后的 save 逻辑**：始终同时保存 generator 和 generator_ema，方便对比
4. **基于 R7-exp4 的成功配置**，进一步探索最优训练步数和超参数

---

## 代码修正记录

基于 R7 实验结论，对代码进行了以下修正：

### 1. 修复所有 trainer 的 save() 函数

**问题**：上游原始代码在 `ema_start_step < step` 时，部分 trainer 只保存 EMA 权重，丢弃 generator 原始权重。

**修复**：统一为始终保存 generator 原始权重，可选保存 EMA 权重。

| 文件 | 修复前 | 修复后 |
|------|--------|--------|
| `trainer/distillation.py` | EMA 启用后只保存 EMA | ✅ 始终保存 generator + 可选 EMA |
| `trainer/diffusion.py` | EMA 启用后同时保存，但逻辑不统一 | ✅ 统一为始终保存 generator + 可选 EMA |
| `trainer/naive_cd.py` | EMA 启用后只保存 EMA，丢弃 generator | ✅ 始终保存 generator + 可选 EMA |
| `trainer/gan.py` | 已始终保存 generator + critic | ✅ 无需修改 |
| `long_video/trainer/distillation.py` | EMA 启用后同时保存，但逻辑不统一 | ✅ 统一为始终保存 generator + 可选 EMA |
| `long_video/trainer/diffusion.py` | EMA 启用后同时保存，但逻辑不统一 | ✅ 统一为始终保存 generator + 可选 EMA |
| `long_video/trainer/gan.py` | 已始终保存 generator + critic | ✅ 无需修改 |

统一后的 save 逻辑模板：
```python
# 始终保存 generator 原始权重
state_dict = {"generator": generator_state_dict}
# 如果 EMA 已初始化且达到启用步数，同时保存 EMA 权重
if self.generator_ema is not None and self.config.ema_start_step < self.step:
    state_dict["generator_ema"] = self.generator_ema.state_dict()
```

### 2. 修改 I2V DMD 基线配置

**文件**：`configs/causal_forcing_dmd_framewise_i2v.yaml`

**修改**：`ema_start_step: 200` → `ema_start_step: 999999`（禁用 EMA）

### 3. 修改推理脚本默认行为

**文件**：`scripts/infer_exp.sh`

**修改**：移除 `--use_ema` 参数，默认使用 generator 原始权重进行推理。

### 4. 推理代码的 fallback 机制（已有）

`inference.py` 中已有自动 fallback 逻辑：如果 checkpoint 中没有指定的 key（`generator` 或 `generator_ema`），会自动尝试另一个 key。这确保了旧 checkpoint 的兼容性。
