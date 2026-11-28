---
name: cli-and-demos
description: Activate when a task changes clap arguments, command behavior, demo data flow, or the ratatui dashboard in `crates/jepa`. Use this skill for `train`, `encode`, TUI tabs, and reporter-driven demo work so CLI help, tests, and background event handling stay aligned.
prerequisites: cargo
---

# CLI 与演示

<purpose>
让 CLI、演示与 TUI 与实际命令行为保持一致，并具有确定性的冒烟路径与显式的 reporter 更新。
</purpose>

<context>
- `crates/jepa/src/cli.rs` 定义 clap 参数与解析器测试。
- `crates/jepa/src/commands/train.rs` 在 CPU 上使用 `Autodiff<NdArray<f32>>`、AdamW 与 reporter 钩子运行真实的严格图像训练。
- `crates/jepa/src/commands/encode.rs` 在 ONNX、safetensors 与确定性演示推理之间分派。
- `crates/jepa/src/tui/app.rs` 使用通道驱动的后台工作与各标签页专属的状态机。
- 演示图像数据生成在 `target/example-data/` 下；不要把大型数据集签入仓库。
</context>

<procedure>
1. 确定改动仅涉及解析器、命令执行，还是 TUI 状态/渲染。
2. 保持 `cli.rs` 的帮助文本、默认值与解析器测试与实现同步。
3. 让长时间运行的演示工作经由现有 reporter trait 与事件通道处理，而不是从工作线程直接打印。
4. 保持演示运行小规模且确定。它们是冒烟路径，而非基准测试。
5. 运行 `cargo test -p jepa`。若改动影响共享库行为，还需运行该 crate 的测试。
</procedure>

<patterns>
<do>
- 每当标志、默认值或别名发生变化时，更新 clap 解析器测试。
- 在 `crates/jepa` 中，对面向用户的命令失败使用 `anyhow::Context`。
- 保持训练与推理摘要足够小，以便 TUI 流式传输并显示。
</do>
<dont>
- 不要为演示目的向仓库引入新数据集或重型资源。
- 不要在后台任务中绕过 reporter 钩子；TUI 依赖这些事件。
- 不要让命令帮助文本与实际默认值脱节。
</dont>
</patterns>

<examples>
示例：针对互斥 train 输入的解析器防护。
```rust
let cli = Cli::try_parse_from([
    "jepa",
    "train",
    "--dataset",
    "train.safetensors",
    "--dataset-dir",
    "./images",
]);
assert!(cli.is_err());
```
</examples>

<troubleshooting>
| 症状 | 原因 | 修复 |
|---------|-------|-----|
| 新标志解析不正确 | `cli.rs` 与命令实现发生偏移 | 一并更新 clap 定义与解析器测试 |
| TUI 运行看似卡在 `Running` | 未发送完成或失败事件 | 检查 `tui/app.rs` 中的工作线程路径，确保 reporter 发出终止事件 |
| 预设更改后 safetensors encode 失败 | 模型权重不再匹配预设维度 | 重新检查预设选择与检查点加载路径 |
</troubleshooting>

<references>
- `crates/jepa/src/cli.rs`：clap 接口与解析器测试
- `crates/jepa/src/commands/train.rs`：真实训练命令与 reporter
- `crates/jepa/src/commands/encode.rs`：ONNX、safetensors 与演示 encode 路径
- `crates/jepa/src/tui/app.rs`：TUI 状态与事件处理
</references>
