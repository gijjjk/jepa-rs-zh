---
name: checkpoint-and-onnx
description: Activate when a task touches safetensors, key remapping, ONNX metadata, ONNX runtime execution, exported encoder models, or `jepa encode`. Use this skill for interop work because the error modes and verification steps differ from the rest of the workspace.
prerequisites: cargo, python3 for export tooling, optional PyTorch stack for ONNX export
---

# 检查点与 ONNX

<purpose>
将检查点加载、键映射与 ONNX 运行时行为隔离在 `jepa-compat` 内，并提供诚实的错误处理与形状校验。
</purpose>

<context>
- `crates/jepa-compat/src/safetensors.rs` 处理检查点加载与 dtype 拓宽。
- `crates/jepa-compat/src/keymap.rs` 将参考 Python 权重名称映射到 burn 原生名称。
- `crates/jepa-compat/src/onnx.rs` 检查 ONNX 元数据与初始化器。
- `crates/jepa-compat/src/runtime.rs` 通过 tract 运行 ONNX 图并暴露 `OnnxEncoder`。
- `crates/jepa/src/commands/encode.rs` 是 `.onnx` 与 `.safetensors` 模型的用户入口。
- `scripts/export_ijepa_onnx.py` 是外部工具。常规 cargo 构建不需要它。
</context>

<procedure>
1. 确定你正在改动哪条路径：原始 safetensors 加载、键重映射、ONNX 元数据、ONNX 运行时，还是 CLI encode 行为。
2. 将格式相关逻辑保留在 `jepa-compat` 内。仅当面向用户的命令或输出发生变化时，才改动 `crates/jepa`。
3. 清晰区分错误类别：文件缺失、格式无效、输入形状不匹配与运行时失败不应坍缩为同一条消息。
4. 对于具有动态维度的 ONNX 模型，优先使用 `OnnxEncoder::from_path_with_input_shape(...)`。
5. 运行 `cargo test -p jepa-compat`。若 CLI encode 输出或分派发生变化，还需运行 `cargo test -p jepa`。
6. 若导出假设发生变化，检查 `scripts/export_ijepa_onnx.py`，并记录外部 Python 需求，而不要假定它们已存在。
</procedure>

<patterns>
<do>
- 在呈现未映射条目或调试数据时，保留原始检查点键。
- 将 burn 原生权重加载到模型时，使用匹配的 `VitConfig` 预设。
- 当 ONNX 输出名与输入名是 Rust 运行时假设的一部分时，保持其稳定。
</do>
<dont>
- 除非测试了确切的模型与输入绑定路径，否则不要声称任意动态形状的 ONNX 执行可用。
- 不要将文件缺失与模型无效混为一谈。
- 未经批准，不要添加或更新 ONNX 依赖。
</dont>
</patterns>

<examples>
示例：当模型需要显式输入形状时加载 ONNX 编码器。
```rust
use jepa_compat::runtime::OnnxEncoder;

let encoder = OnnxEncoder::from_path_with_input_shape("model.onnx", &[1, 3, 224, 224])?;
```
</examples>

<troubleshooting>
| 症状 | 原因 | 修复 |
|---------|-------|-----|
| `input shape mismatch: expected ... got ...` | 调用方形状与优化后的 ONNX 计划不匹配 | 显式绑定预期形状，或更改调用方输入 |
| `failed to inject weights from ...` | 预设维度与检查点张量不匹配 | 选择正确的预设，或检查未映射的键 |
| 无效的 ONNX 字节表现为加载失败 | 文件不是有效的 ONNX 模型 | 用 `cargo test -p jepa-compat` 复现，并保持该类型化错误独立 |
</troubleshooting>

<references>
- `crates/jepa-compat/src/safetensors.rs`：检查点加载与校验
- `crates/jepa-compat/src/keymap.rs`：键重映射规则
- `crates/jepa-compat/src/onnx.rs`：元数据与初始化器检查
- `crates/jepa-compat/src/runtime.rs`：tract 运行时与 `OnnxEncoder`
- `crates/jepa/src/commands/encode.rs`：CLI encode 入口
- `scripts/export_ijepa_onnx.py`：导出假设与外部依赖
</references>
