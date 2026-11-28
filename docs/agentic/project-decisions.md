# 项目决策

用于记录长期架构与工作流决策的持续更新文档。

条目格式：
- `YYYY-MM-DD`：决策 — 理由 — 备选方案或非目标

条目：
- `2026-03-13`：将 `IJepa::forward_step_strict` 与 `VJepa::forward_step_strict` 保留为语义参考路径 — `Encoder::Input` 是不透明的，因此通用训练器无法忠实预掩码 token — 不要把 `jepa_train::JepaComponents::forward_step` 视为严格参考实现。
- `2026-03-13`：将检查点与 ONNX 逻辑保留在 `jepa-compat` 内 — 格式相关代码与核心模型 crate 隔离，CLI 保持为轻量消费者 — 避免把加载与运行时关注点分散到各模型 crate。
- `2026-03-13`：在库 crate 中使用带类型的 `thiserror` 错误，仅在 CLI 与 TUI 边界保留 `anyhow` — 库代码中的调用方需要结构化的失败模式，而面向用户的命令需要带上下文的错误报告 — 不要将库错误坍缩为不透明的 CLI 风格错误。
- `2026-03-13`：让严格一致性由夹具驱动 — Python 导出工具是可选的维护支持，而非构建依赖 — 不要让参考 Python 环境成为常规 Rust 验证的必需条件。
- `2026-03-14`：C-JEPA 是增量式且基于配置的 — 现有 I-JEPA/V-JEPA 流水线保持不变；C-JEPA 使用用户可选用的独立结构体（`ObjectMasking`、`SlotAttention`、`CausalJepaComponents`、`ObjectDynamicsPredictor`）— 不要修改现有 JEPA 行为。
- `2026-03-14`：`ObjectMasking` 与 `BlockMasking`、`SpatiotemporalMasking` 一同位于 `jepa-core` — 对象级掩码是掩码策略的一个变体，而非仅属于世界模型的关注点 — 保持 trait 生态的一致性。
- `2026-03-14`：槽位注意力作为模块位于 `jepa-vision` 中，而非独立 crate — 避免工作区成员频繁变动，同时保持组件模块化 — 若复用需求增长，后续可抽出。
- `2026-03-14`：C-JEPA 训练采用冻结编码器范式（不使用 EMA）— 这是 `jepa-train` 中独立的 `CausalJepaComponents`，而非现有 `JepaComponents` 上的模式标志 — 保持两个训练循环相互独立且可组合。
- `2026-03-16`：在运行时 WebGPU 选择经过端到端验证之前，将导出的 `jepa-web` 演示保留在基于 CPU 的 WASM 路径上 — 确定性测试与诚实的浏览器行为比过早宣称 GPU 支持更有价值 — 将 `burn-wgpu` 脚手架保持为内部，而不要将其作为已发布的接口呈现。
