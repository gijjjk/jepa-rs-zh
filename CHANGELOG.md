# 变更日志

本项目所有值得注意的变更都记录在此文件中。

格式基于 [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)，
并且本项目遵循[语义化版本](https://semver.org/spec/v2.0.0.html)。

## [未发布]

### 变更
- **jepa-web**：浏览器会话创建现在会校验配置不变量，推理会显式拒绝形状不匹配，step API 会拒绝超出已配置总步数的调用
- README、CONTRIBUTING 和 `CLAUDE.md` 现在描述真实的 7 个 crate 工作区、当前浏览器演示状态以及新增的运维操作手册
- **jepa-core**：`Representation::gather` 现在使用索引选择，并保留表示掩码，而不是静默丢弃它们
- **jepa-train**：`JepaComponents::forward_step` 现在会校验生成的掩码，并将真实的目标索引传给预测器
- **jepa-train**：通用 `JepaComponents::forward_step` 文档现在明确指出其近似的掩码语义，并指引调用方使用严格的视觉辅助函数
- **jepa-vision**：`TransformerPredictor` 现在让预测 token 以目标位置为条件，而不是忽略它们
- **jepa-compat**：ONNX 支持现在会解析真实的 `ModelProto` 文件，并将初始化器加载到检查点抽象中
- `scripts/run_parity_suite.sh` 现在默认运行每个已签入的严格图像夹具，并可显式指定单个夹具或夹具目录
- 文档与 agent 上下文文件现在将项目描述为 alpha 阶段，并明确指出当前训练器与 ONNX 的局限
- 新增仓库内规划文档，涵盖生产差距、里程碑路线图与实现工作包

### 新增
- **jepa-core**：`ObjectMasking` 策略，用于掩码整个对象槽位而非空间图块（支持 C-JEPA）
- **jepa-vision**：`SlotAttention<B>` 模块，采用基于 GRU 的迭代槽位细化；以及 `SlotEncoder<B>`，将冻结的 ViT 骨干与槽位注意力组合起来
- **jepa-train**：面向 C-JEPA 的 `CausalJepaComponents` 训练循环 — 冻结编码器、带身份锚定的对象级掩码、联合历史 + 未来 MSE 损失
- **jepa-world**：`ObjectDynamicsPredictor<B>`，基于 Transformer 的动力学预测器，用于对象表示空间中的 CEM 规划
- **jepa-compat**：`ModelFamily` 注册表枚举中的 `CJepa` 变体
- **jepa**：用于 C-JEPA 工作流的 `--masking object` CLI 标志与 `--family cjepa` 模型过滤器
- **jepa**：包含 6 个子命令的 CLI 二进制（`models`、`inspect`、`checkpoint`、`train`、`encode`、`tui`）
- **jepa**：交互式 TUI 仪表盘，包含 6 个标签页（Dashboard、Models、Training、Inference、Checkpoint、About），使用 ratatui 与 Catppuccin Mocha 主题
- **jepa-vision**：严格的掩码图像与视频前向传播路径，并带有无泄漏回归覆盖
- **jepa-vision**：在维护的视觉基准测试面中，为严格的 `IJepa::forward_step_strict` 提供 Criterion 覆盖
- **jepa-world**：面向调用方可触发失败模式的 `try_new`、`try_push`、`try_total_cost` 与 `try_plan` 运行时校验辅助函数
- **jepa-compat**：基于解析器的 ONNX 元数据检查与初始化器加载
- 两个额外的、由 Python 导出的规范化严格 I-JEPA 图像夹具，覆盖非方形网格与 RGB 非对称图块
- `docs/` 下面向外部的运维、候选发布与性能预算操作手册
- 针对掩码、gather、能量与检查点解析的模糊测试目标
- 覆盖率、模糊测试与基准测试冒烟的持续集成（CI）任务
- 针对严格掩码编码器语义的 ADR-0001
- `docs/` 下的质量门与发布流程操作手册
- `docs/` 下的架构、路线图与生产差距操作手册
- **jepa-core**：核心 trait（`Encoder`、`Predictor`、`EnergyFn`、`MaskingStrategy`、`CollapseRegularizer`）— RFC-001 至 RFC-007
- **jepa-core**：能量函数：`L2Energy`、`CosineEnergy`、`SmoothL1Energy` — RFC-004
- **jepa-core**：掩码策略：`BlockMasking`、`SpatiotemporalMasking`、`MultiBlockMasking` — RFC-005
- **jepa-core**：坍缩预防：`VICReg`、`BarlowTwins` — RFC-006
- **jepa-core**：使用 `CosineMomentumSchedule` 的 EMA，用于目标编码器更新 — RFC-007
- **jepa-core**：带校验与预设的 `JepaConfig` 构建器
- **jepa-vision**：包含 `TransformerBlock`、`MHSA`、`MLP` 的 `VitEncoder` — RFC-002
- **jepa-vision**：用于图像图块化的 `PatchEmbedding` — RFC-002
- **jepa-vision**：用于空间感知的 `RotaryPositionEncoding2D` — RFC-002
- **jepa-vision**：`TransformerPredictor` 与 `IJepa` 模型 — RFC-003
- **jepa-vision**：`VitVideoEncoder`、`TubeletEmbedding`、3D RoPE、`VJepa` — RFC-003
- **jepa-world**：`Action`、`ActionConditionedPredictor` trait — RFC-009
- **jepa-world**：`WorldModel`、`RandomShootingPlanner`（CEM）、`L2Cost` — RFC-009
- **jepa-world**：`HierarchicalJepa`（H-JEPA）— RFC-010
- **jepa-world**：`ShortTermMemory` 环形缓冲区 — RFC-010
- **jepa-train**：`JepaComponents` 前向步骤编排 — RFC-008
- **jepa-train**：`WarmupCosineSchedule` 学习率调度器 — RFC-008
- **jepa-train**：`CheckpointMeta` 序列化 — RFC-008
- **jepa-train**：`TrainConfig`、`TrainMetrics`、`TrainStepOutput` — RFC-008
- **jepa-compat**：Safetensors 检查点加载与转换 — RFC-011
- **jepa-compat**：I-JEPA/V-JEPA 键映射模式 — RFC-011
- 包含检查、测试、clippy、fmt 与文档任务的持续集成（CI）工作流
- 所有 crate 合计 365 个单元测试/集成测试 + 文档测试
- 使用 proptest 针对数值不变量的属性测试
- 针对核心与视觉 crate 的 Criterion 基准测试
- 3 个可运行示例（I-JEPA 演示、训练循环、世界模型规划）
