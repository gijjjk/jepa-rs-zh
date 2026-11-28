# Causal-JEPA（C-JEPA）— 功能规格说明

> **状态**：已实现（全部 5 个阶段）
> **日期**：2026-03-14
> **论文**：[Causal-JEPA: Learning World Models through Object-Level Latent Interventions](https://arxiv.org/abs/2602.11389)
> **作者**：Nam、Le Lidec、Maes、LeCun、Balestriero（2025）
> **参考实现**：<https://github.com/galilai-group/cjepa>

---

## 1. 论文摘要

C-JEPA 将 JEPA 扩展到**以对象为中心的表示**。它不掩码空间图块（I-JEPA）或时空管（V-JEPA），而是掩码整个*对象* — 迫使预测器推理对象间的交互。作者证明这会生成"潜空间干预"，从而引入因果归纳偏置，实现反事实推理与高效规划。

### 主要结果

| 基准测试 | 结果 |
|-----------|--------|
| CLEVRER 反事实问答 | 相比基线提升约 20% |
| Push-T 机器人操作 | 与基于图块的世界模型相当 |
| 相对 DINO-WM 的 token 效率 | **减少 98%**（为图块 token 的 1.02%） |
| 相对图块模型的规划速度 | **快 8 倍** |

---

## 2. 架构

C-JEPA 包含三个组件，偏离了标准 JEPA 的双编码器模式：

```text
┌─────────────────────────────────────────────────────────┐
│                       C-JEPA                            │
│                                                         │
│  ┌──────────────────┐                                   │
│  │  Frozen Object   │   Video frames                    │
│  │  Encoder          │──────────► Per-object slots       │
│  │  (VideoSAUR on   │           z_i ∈ R^128             │
│  │   DINOv2 ViT-S)  │           N slots per frame       │
│  └──────────────────┘                                   │
│           │                                             │
│           ▼                                             │
│  ┌──────────────────┐   ┌──────────────────────┐        │
│  │  Object-Level    │   │  Auxiliary Encoders   │        │
│  │  Masking         │   │  (actions, proprio)   │        │
│  │                  │   │  1D convolutions       │        │
│  │  Mask whole      │   └──────────┬───────────┘        │
│  │  object slots    │              │                    │
│  └────────┬─────────┘              │                    │
│           │                        │                    │
│           ▼                        ▼                    │
│  ┌──────────────────────────────────────────────┐       │
│  │  ViT-Style Masked Predictor                  │       │
│  │  6 layers, 16 heads, head_dim=64, MLP=2048   │       │
│  │                                              │       │
│  │  Input: visible slots + action/proprio tokens│       │
│  │  Output: predicted masked object states      │       │
│  └──────────────────────────────────────────────┘       │
│                        │                                │
│                        ▼                                │
│               MSE loss (history + future)               │
└─────────────────────────────────────────────────────────┘
```

### 与 I-JEPA / V-JEPA 的主要区别

| 方面 | I-JEPA / V-JEPA | C-JEPA |
|--------|-----------------|--------|
| 掩码单元 | 空间图块 / 时空管 | 整个对象 |
| 编码器训练 | EMA 自监督 | 冻结的预训练骨干 |
| 目标编码器 | 上下文编码器的 EMA 副本 | 同一个冻结编码器 |
| 输入粒度 | 图块 token（每帧约 196-1568 个） | 对象槽位（每帧约 4-7 个） |
| 动作条件 | 无 | 通过辅助编码器注入动作 + 本体感觉 |
| 训练目标 | 预测被掩码的图块表示 | 预测被掩码的对象状态（历史 + 未来） |
| 因果推理 | 非显式 | 通过潜空间干预形式化引入 |

---

## 3. 与 jepa-rs 的关联

### 3.1 高度契合

| jepa-rs 组件 | C-JEPA 映射 | 契合度 |
|-------------------|----------------|-----|
| `MaskingStrategy` trait | 对象级掩码变体 | **直接** — `MaskSpec` 已支持任意索引划分 |
| `ActionConditionedPredictor<B>` | 动作条件预测 | **直接** — 该 trait 已存在于 `jepa-world` |
| `RandomShootingPlanner` (CEM) | 基于 CEM 的 MPC 规划 | **直接** — C-JEPA 使用相同算法 |
| `CostFunction<B>` / `L2Cost` | 目标条件规划代价 | **直接** |
| `WorldModel<B, D, C>` | 用于推演（rollout）的潜空间世界模型 | **直接** |
| `Predictor<B>` trait | 掩码预测器 | **直接** — 由上下文 + 位置预测目标 |

### 3.2 中等契合

| jepa-rs 组件 | C-JEPA 映射 | 差距 |
|-------------------|----------------|-----|
| `HierarchicalJepa` | C-JEPA 是单层的 | 可作为分层结构中的一层 |
| `Encoder<B>` trait | 冻结的槽位注意力编码器 | 需要 `SlotAttentionEncoder` 实现 |
| `Ema` | 未使用（冻结编码器） | 训练循环需要 `FrozenEncoder` 路径 |
| `VitEncoder` | DINOv2 骨干（冻结，来自上游） | 不是标准的 ViT 训练目标 |

### 3.3 低契合 / 需要新的原语

| 原语 | 说明 |
|-----------|-------|
| 槽位注意力模块 | 核心新组件；代码库与 burn 生态中均不存在 |
| 对象身份锚定 | 被掩码的 token 携带来自第一时刻的身份：`z̃ = φ(z_t0) + e_t` |
| 联合历史 + 未来损失 | `L = L_history + L_future`；不同于单目标 JEPA 损失 |
| 冻结编码器训练循环 | 无 EMA，无通过编码器的梯度；不同于 `JepaComponents::forward_step` |
| 辅助 1D 卷积编码器 | 小型动作/本体感觉编码器 |

---

## 4. 实现计划

### 阶段 1：对象级掩码（低工作量，高价值）

**Crate**：`jepa-core`
**受门控**：是 — 涉及 `masking.rs` 公共 API

向 `MaskingStrategy` trait 生态添加 `ObjectMasking` 变体：

```rust
/// Masks entire object slots rather than spatial patches.
///
/// Given N object slots per frame, randomly partitions them into
/// context (visible) and target (masked) subsets.
pub struct ObjectMasking {
    /// Total number of object slots per frame.
    pub num_slots: usize,
    /// Range of objects to mask per frame [min, max].
    pub mask_range: (usize, usize),
}
```

这很直接，因为 `MaskSpec` 已支持任意的上下文/目标索引向量 — 未内置任何空间网格假设。

**测试**：确保互斥性、覆盖性与范围边界的属性测试。

### 阶段 2：动作条件预测接线（低工作量）

**Crate**：`jepa-world`

`ActionConditionedPredictor` trait 已存在。将其接入以接受对象级表示并产生下一状态预测。添加一个具体的 `ObjectDynamicsPredictor<B>`，用一个带动作/本体感觉 token 注入的 Transformer 预测器进行封装。

**测试**：使用模拟对象表示的前向传播形状测试。

### 阶段 3：槽位注意力编码器（中高工作量）

**Crate**：`jepa-vision`

将 `SlotAttention<B>` 实现为 burn 模块：

```text
SlotAttention
├── slot_init: LearnableSlotInitializer (N slots × D)
├── k_proj, v_proj, q_proj: Linear layers
├── gru: GRUCell (iterative slot refinement)
├── mlp: FFN (post-attention slot update)
└── iterations: usize (typically 2-3)
```

然后与冻结的 `VitEncoder` 骨干组合：

```text
VideoSAUREncoder<B>
├── backbone: VitEncoder<B>  (frozen DINOv2 weights)
├── slot_attention: SlotAttention<B>
└── forward(): [B, C, H, W] → [B, N_slots, slot_dim]
```

这是最大的新原语。槽位注意力已有充分文档（Locatello 等，2020），但此前尚未在 burn 中实现。

**测试**：形状测试、槽位数量验证、在玩具场景上的收敛性。

### 阶段 4：C-JEPA 训练循环（中等工作量）

**Crate**：`jepa-train`（或 `jepa-world`）

一个不同于标准 JEPA 循环的 `CausalJepaTrainer`：

1. 冻结编码器 — 无 EMA 更新，无通过骨干的梯度
2. 带身份锚定的对象级掩码
3. 联合历史 + 未来 MSE 损失
4. 动作/本体感觉 token 注入

可作为现有训练基础设施的配置变体实现，而非完全独立的系统。

**测试**：在合成的对象轨迹上的损失下降冒烟测试。

### 阶段 5：CEM 规划集成（低工作量）

**Crate**：`jepa-world`

`RandomShootingPlanner` 已实现 CEM。将其连接到 C-JEPA 动力学模型，以在对象表示空间中进行规划。约 98% 的 token 减少使这比基于图块的规划便宜得多。

**测试**：在已知最优轨迹的玩具环境上进行规划。

---

## 5. 工作量估算

| 阶段 | 范围 | 工作量 | 优先级 |
|-------|-------|--------|----------|
| 1. 对象级掩码 | `jepa-core` | 小 | **高** — 开启该范式 |
| 2. 动作条件接线 | `jepa-world` | 小 | **高** — 验证现有抽象 |
| 3. 槽位注意力编码器 | `jepa-vision` | 中-大 | **中** — 最大的新原语 |
| 4. C-JEPA 训练循环 | `jepa-train`/`jepa-world` | 中 | **中** — 在槽位注意力之后 |
| 5. CEM 规划集成 | `jepa-world` | 小 | **低** — 主要是接线 |

---

## 6. 依赖与门控

### 新模块（自主区）

- `jepa-vision/src/slot_attention.rs` — 新文件
- `jepa-world/src/object_dynamics.rs` — 新文件

### 受门控的改动（需要批准）

- `jepa-core/src/masking.rs` — 添加 `ObjectMasking`
- 若槽位注意力需要新依赖，任何 `Cargo.toml` 改动
- `jepa-core/src/types.rs` — 若 `Representation<B>` 需要对象感知的元数据

### 预计无新增外部依赖

槽位注意力仅使用线性层、softmax 与 GRU — 均已在 burn 0.20.1 中可用。预计不需要新的 crate 依赖。

---

## 7. 风险

| 风险 | 可能性 | 缓解措施 |
|------|-----------|------------|
| burn 中槽位注意力的收敛问题 | 中 | 从参考 PyTorch 实现的一致性测试开始 |
| burn 中无 GRU | 低 | 使用现有原语手动实现门控方程 |
| 对象身份锚定增加 `MaskSpec` 的复杂度 | 低 | 将身份锚定保留在掩码模块中，而非 `MaskSpec` 中 |
| 冻结编码器范式与现有 EMA 循环冲突 | 低 | 使用独立的训练配置变体；不修改现有循环 |
| 测试所需的视频专用数据加载 | 中 | 使用合成的多对象轨迹（彩色圆点） |

---

## 8. 待定问题

1. **`ObjectMasking` 应放在 `jepa-core` 还是 `jepa-world`？**
   核心掩码策略位于 `jepa-core`，但对象级掩码在语义上与世界模型相关。建议：放在 `jepa-core`，以与 `BlockMasking` 和 `SpatiotemporalMasking` 保持一致。

2. **冻结编码器模式是否应成为一等训练模式？**
   C-JEPA 的冻结编码器是一次有意义的偏离。它可以是 `TrainConfig::encoder_mode: EncoderMode::Frozen | Ema { momentum }` 标志。

3. **与 DINOv2 的耦合应有多紧？**
   C-JEPA 使用 DINOv2 作为骨干。jepa-rs 可支持任意冻结的 `Encoder<B>`（包括通过 `jepa-compat` 加载的 ONNX 模型），从而保持架构模块化。

4. **槽位注意力是否应为独立 crate？**
   它超越 JEPA 的范畴，具有普遍用途。然而，添加工作区成员需要批准。作为 `jepa-vision` 中的模块起步更为简单。

---

## 9. 参考文献

- Nam et al. (2025). *Causal-JEPA: Learning World Models through Object-Level
  Latent Interventions*. arXiv:2602.11389.
- Locatello et al. (2020). *Object-Centric Learning with Slot Attention*.
  NeurIPS 2020.
- Zadaianchuk et al. (2023). *VideoSAUR: Self-supervised Video Object
  Discovery with Slot Attention*. NeurIPS 2023.
- Assran et al. (2023). *Self-Supervised Learning from Images with a
  Joint-Embedding Predictive Architecture*. CVPR 2023.
- Bardes et al. (2024). *V-JEPA: Latent Video Prediction for Visual
  Representation Learning*.
- LeCun (2022). *A Path Towards Autonomous Machine Intelligence*.
  OpenReview.
