---
name: testing-and-parity
description: Activate when the task mentions tests, regressions, CI, parity, coverage, property tests, or fuzzing. Use this skill for any bug fix or behavior change that needs proof, especially around masking, strict image parity, or checkpoint parsing.
prerequisites: cargo, cargo-fuzz (nightly for fuzz smoke)
---

# 测试与一致性

<purpose>
选择能证明改动的最小测试面，然后扩展到仓库要求的所有质量门，同时在重要时不要跳过严格一致性。
</purpose>

<context>
- 单元测试与各 crate 的代码并排放置。跨领域的视觉检查位于 `crates/jepa-vision/tests/integration.rs`。
- `cargo test --workspace` 运行此仓库的单元测试、集成测试与文档测试。
- 严格图像一致性由夹具驱动。运行器为 `scripts/run_parity_suite.sh`。
- 模糊测试位于嵌套的 `fuzz/` 工作区，目标为 `masking`、`gather`、`energy` 与 `checkpoint_parsing`。
- `.github/workflows/ci.yml` 中的持续集成（CI）门为：check、test、clippy、fmt、doc、coverage、bench smoke、parity、package smoke、fuzz smoke 与 security audit。
</context>

<procedure>
1. 从最窄的有用命令开始：`cargo test -p jepa-core`、`cargo test -p jepa-vision`、`cargo test -p jepa-compat` 或 `cargo test -p jepa`。
2. 将回归测试添加到与被改动代码相同的文件中，除非行为是跨 crate 的或特定于一致性。
3. 对于严格图像语义，在针对性 crate 测试通过后运行 `scripts/run_parity_suite.sh`。
4. 若改动影响公共行为或共享类型，运行完整工作区门：`cargo check --workspace --all-targets`、`cargo test --workspace`、`cargo clippy --workspace --all-targets -- -D warnings`、`cargo fmt -- --check`。
5. 仅在解析器、检查点、掩码或 gather 逻辑中考虑 `fuzz/`。将其视为独立的、仅限 nightly 的验证层。
</procedure>

<patterns>
<do>
- 在 CPU 上使用 `burn_ndarray::NdArray<f32>` 进行确定性测试，除非行为需要其他后端。
- 保持浮点容差足够紧以捕获回归。仅当能合理解释累积数值误差时，才使用更宽的容差。
- 保持被忽略的一致性测试处于忽略状态，并通过脚本运行器运行它们。
</do>
<dont>
- 不要为了消除失败而删除 `proptest-regressions/` 产物。
- 在更改共享契约或 CLI 行为后，不要跳过工作区范围的验证。
- 未经批准，不要重写一致性夹具或其容差。
</dont>
</patterns>

<examples>
示例：严格图像路径修复的标准验证序列。
```bash
cargo test -p jepa-vision
scripts/run_parity_suite.sh
cargo test --workspace
```
</examples>

<troubleshooting>
| 症状 | 原因 | 修复 |
|---------|-------|-----|
| `test_ijepa_strict_fixture_parity` 显示为被忽略 | 一致性测试由脚本驱动 | 运行 `scripts/run_parity_suite.sh` |
| `no parity fixtures found` | 运行器指向了错误的目录，或仓库根目录不正确 | 从仓库根目录运行脚本，或传入有效的夹具路径 |
| Cargo 因文件锁阻塞 | 一个检出中有多个 cargo 任务在运行 | 串行执行这些任务并重试 |
</troubleshooting>

<references>
- `.github/workflows/ci.yml`：确切的 CI 门
- `crates/jepa-vision/tests/integration.rs`：严格一致性集成点
- `specs/differential/README.md`：夹具流程与容差策略
- `fuzz/Cargo.toml`：模糊测试目标与 nightly 工具链
</references>
