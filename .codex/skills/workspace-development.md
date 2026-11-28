---
name: workspace-development
description: Activate when a task changes workspace structure, crate boundaries, shared types, or code that may ripple across multiple crates. Use this for most new features, refactors, and bug fixes so work lands in the right crate and public API churn stays contained.
prerequisites: cargo, rustfmt, clippy
---

# 工作区开发

<purpose>
将工作路由到最小的所属 crate，对共享契约改动保持门控，并以适用于此 Cargo 工作区的正确验证范围收尾。
</purpose>

<context>
- 根 `Cargo.toml` 定义了 6 个工作区成员。`fuzz/` 是独立的嵌套工作区。
- `jepa-core` 是共享契约层。所有其他库 crate 都依赖它；`crates/jepa` 依赖每个库 crate。
- 公共重新导出位于每个 crate 的 `src/lib.rs`。遗漏重新导出是常见的下游失败。
- `Cargo.toml` 文件、`Cargo.lock`、`.github/workflows/`、`scripts/` 与 `specs/differential/` 是受门控的路径。
</context>

<procedure>
1. 将任务映射到所属 crate：共享契约 -> `jepa-core`；视觉模型 -> `jepa-vision`；训练编排 -> `jepa-train`；规划/记忆 -> `jepa-world`；检查点或 ONNX -> `jepa-compat`；CLI/TUI -> `jepa`。
2. 将修复保留在单个 crate 内，除非测试或公共接口强制跨 crate 改动。
3. 若改动需要 `Cargo.toml`、`Cargo.lock` 或受门控的 `jepa-core` 公共契约文件，在编辑前停下并获取批准。
4. 先在所属 crate 中添加或更新测试。对于跨 crate 行为，先更新生产者测试，再改消费者代码。
5. 运行能证明改动的最窄命令：`cargo test -p jepa-core`、`cargo test -p jepa-vision`、`cargo test -p jepa-compat` 或 `cargo test -p jepa`。
6. 交接前，运行 `cargo check --workspace --all-targets`、`cargo test --workspace`、`cargo clippy --workspace --all-targets -- -D warnings` 与 `cargo fmt -- --check`。
</procedure>

<patterns>
<do>
- 在发明新的辅助模块之前，先复用现有的 crate 局部模式。
- 保持跨 crate 导入显式：crate 内使用 `use crate::...`，跨 crate 使用 `use jepa_core::...`。
- 每当添加新的公共类型或模块时，检查所属 crate 的 `src/lib.rs`。
</do>
<dont>
- 不要仅因为可能有不止一个 crate 使用，就把逻辑移入 `jepa-core`；仅当确实需要稳定的共享契约时才上报。
- 未经批准，不要更改工作区清单、依赖集或特性列表。
- 除非 CLI 或 TUI 接口确实需要改变，否则不要把改动扩展到 `crates/jepa`。
</dont>
</patterns>

<examples>
示例：在 `jepa-world` 内添加辅助函数而不更改共享契约。
```rust
impl RandomShootingConfig {
    pub fn capped(self, max_horizon: usize) -> Self {
        Self {
            horizon: self.horizon.min(max_horizon),
            ..self
        }
    }
}
```
</examples>

<troubleshooting>
| 症状 | 原因 | 修复 |
|---------|-------|-----|
| 添加类型后出现 `unresolved import` | 该项未从 `src/lib.rs` 重新导出 | 更新所属 crate 的 `src/lib.rs`，或改为从具体模块导入 |
| 小幅核心改动后下游 crate 出错 | 共享契约发生变化 | 重新检查 `jepa-core` 公共类型，然后运行工作区测试 |
| Cargo 等待文件锁 | 多个 cargo 任务在使用同一检出 | 串行执行 cargo 命令，或等待另一进程结束 |
</troubleshooting>

<references>
- `Cargo.toml`：工作区成员与共享依赖版本
- `crates/jepa-core/src/lib.rs`：共享公共接口
- `crates/jepa/src/lib.rs`：CLI/TUI 入口
</references>
