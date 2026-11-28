---
name: strict-vision-models
description: Activate when a task touches `jepa-vision`, masked token semantics, patch or tubelet indexing, target positions, or burn tensor shape logic. Use this for any image or video JEPA change where strict reference behavior versus generic training semantics matters.
prerequisites: cargo, python3
---

# 严格视觉模型

<purpose>
保护严格的图像与视频参考路径，保持掩码与 token 索引语义，并确保 burn 张量形状正确。
</purpose>

<context>
- `crates/jepa-vision/src/image.rs` 中的 `IJepa::forward_step_strict` 与 `crates/jepa-vision/src/video.rs` 中的 `VJepa::forward_step_strict` 是语义参考路径。
- `jepa_train::JepaComponents::forward_step` 是有意近似的，因为它无法预掩码不透明的 `Encoder::Input`。
- `TransformerPredictor` 消费真实扁平的 `target_positions`。
- `Representation::gather` 保留掩码，应继续作为参考 gather 原语。
- 严格图像一致性位于 `crates/jepa-vision/tests/integration.rs` 与 `specs/differential/*_fixture.json`。
</context>

<procedure>
1. 确定任务属于严格路径还是近似的通用训练器。若需求中出现 `reference`、`faithful` 或 `parity`，使用严格路径。
2. 从所属模块开始：I-JEPA 用 `image.rs`，V-JEPA 用 `video.rs`，共享编码器行为用 `vit.rs`，共享 token 工具用 `token_ops.rs`。
3. 保持 `mask -> context or target indices -> target_positions -> gather -> predictor` 的序列。若任一步骤发生变化，在进一步重构之前先添加回归测试。
4. 在每次 `reshape`、`slice`、`sum` 或 `squeeze` 之后检查张量秩。大多数 burn 形状 bug 源自静默的秩变化。
5. 运行 `cargo test -p jepa-vision`。若严格图像行为发生变化，还需运行 `scripts/run_parity_suite.sh`。
6. 若修复需要修改 `jepa-core` 包装类型或 trait，停下并获取批准。
</procedure>

<patterns>
<do>
- 从配置或 `InputShape` 推导图块网格维度；不要重复魔数。
- 保持公共 API 对 `B: Backend` 泛型化。
- 使用回归测试证明隐藏的图块或 tubelet 不会泄漏到严格上下文编码中。
</do>
<dont>
- 不要把 `JepaComponents::forward_step` 视为语义参考实现。
- 不要在 `Representation::gather` 之后手工重建掩码；保持包装语义完整。
- 在未理解数值差异的情况下，不要放宽一致性容差。
</dont>
</patterns>

<examples>
示例：验证严格图像路径改动。
```bash
cargo test -p jepa-vision
scripts/run_parity_suite.sh
```
</examples>

<troubleshooting>
| 症状 | 原因 | 修复 |
|---------|-------|-----|
| 预测器拒绝目标位置 | 位置不是真实扁平的 token 索引 | 原样传递 `mask.target_indices`，或从同一索引方案推导 |
| 隐藏图块影响严格上下文输出 | 全 token 编码器行为泄漏到严格流程中 | 重新检查 `image.rs` 或 `video.rs` 中的掩码编码与 gather 路径 |
| `expected Tensor<_, 3> found Tensor<_, 2>` | reshape、squeeze 或归约改变了秩 | 检查中间维度并恢复预期的 `[B, S, D]` 形状 |
</troubleshooting>

<references>
- `crates/jepa-vision/src/image.rs`：严格 I-JEPA 路径与预测器
- `crates/jepa-vision/src/video.rs`：严格 V-JEPA 路径
- `crates/jepa-vision/tests/integration.rs`：严格路径与端到端集成测试
- `specs/differential/README.md`：一致性夹具流程
</references>
