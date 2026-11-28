# 为 jepa-rs 贡献

感谢你有兴趣为 jepa-rs 做贡献！

## 快速开始

```bash
git clone https://github.com/AbdelStark/jepa-rs
cd jepa-rs
cargo build
cargo test
```

## 开发工作流

1. **构建**：`cargo build`
2. **工作区检查**：`cargo check --workspace --all-targets`
3. **测试**：`cargo test --workspace`
4. **针对性浏览器演示测试**：改动 `crates/jepa-web` 时运行 `cargo test -p jepa-web`
5. **代码检查**：`cargo clippy --workspace --all-targets -- -D warnings`
6. **格式化**：`cargo fmt`（用 `cargo fmt -- --check` 检查）
7. **文档**：`cargo doc --workspace --no-deps`
8. **覆盖率**：`cargo llvm-cov --workspace --all-features --fail-under-lines 80`
9. **模糊测试冒烟**：运行 [`docs/QUALITY_GATES.md`](./docs/QUALITY_GATES.md) 中的命令
10. **基准测试冒烟**：`cargo bench --workspace --no-run`

提交 PR 前，所有会阻塞发布的检查都必须通过。

## 架构

项目以 Cargo 工作区组织，包含 7 个 crate：

| Crate | 用途 |
|-------|---------|
| `jepa-core` | 核心 trait 与类型：`Encoder`、`Predictor`、`EnergyFn`、`MaskingStrategy`、`EMA` |
| `jepa-vision` | ViT（视觉 Transformer）、图块（patch）嵌入、RoPE、I-JEPA、V-JEPA |
| `jepa-world` | 世界模型、动作条件、CEM 规划器、H-JEPA、记忆 |
| `jepa-train` | 训练循环、学习率调度器、检查点 |
| `jepa-compat` | PyTorch/safetensors 权重加载、ONNX 元数据检查 |
| `jepa` | 命令行界面（CLI）二进制与交互式终端用户界面（TUI）仪表盘 |
| `jepa-web` | 浏览器演示 crate；当前导出的 WASM 路径使用 CPU 后端 |

所有 crate 都依赖 `jepa-core`。不存在循环依赖。

## 关键设计原则

- **后端无关**：所有机器学习类型都对 `B: Backend`（burn 的后端 trait）泛型化
- **语义类型**：使用 `Representation<B>`、`Energy<B>` 包装类型 — 公共 API 中绝不使用原始张量
- **尽早校验**：所有输入在构造时即完成校验
- **优先使用带类型的误用路径**：对调用方可触发的失败，使用 `Result<T, E>` 配合 `thiserror` 错误枚举
- **确定性**：使用 `rand_chacha` 播种随机数生成器以保证可复现性

## 编写测试

- 将测试放在源文件底部的 `#[cfg(test)] mod tests` 中
- 所有测试使用 `type TestBackend = burn_ndarray::NdArray<f32>;`
- 使用 `proptest` 进行数值不变量与属性测试
- 标准 f32 比较使用 `1e-6` 容差，链式运算使用 `1e-4`

## 提交约定

格式：`type(scope): description`

- **类型**：`feat`、`fix`、`refactor`、`test`、`docs`、`chore`
- **范围**：`core`、`vision`、`world`、`train`、`compat`、`cli`、`web`、`docs`、`specs`
- 示例：`feat(core): implement EnergyFn trait with L2 and cosine variants`

## 参考

- [CHANGELOG.md](./CHANGELOG.md) — 版本历史
- [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md) — 系统布局、不变量与边界
- [docs/QUALITY_GATES.md](./docs/QUALITY_GATES.md) — 验证操作手册
- [docs/RELEASE.md](./docs/RELEASE.md) — 发布检查清单与策略
- [docs/ROADMAP.md](./docs/ROADMAP.md) — 后续里程碑与退出标准
- [docs/PRODUCTION_GAPS.md](./docs/PRODUCTION_GAPS.md) — 剩余阻塞项与风险
- [docs/agentic/project-decisions.md](./docs/agentic/project-decisions.md) — 长期架构决策
