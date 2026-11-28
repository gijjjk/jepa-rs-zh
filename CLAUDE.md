<identity>
jepa-rs 是一个 Rust Cargo 工作区，提供 JEPA 基础原语、严格的图像与视频参考路径、检查点与 ONNX 互操作，以及基于 burn 构建的 CLI/TUI 与浏览器演示界面。
</identity>

<stack>

| 层 | 技术 | 版本 | 说明 |
|-------|------------|---------|-------|
| 运行时 | Rust 工具链 | stable，MSRV 1.85 | CI 使用 stable；仅 `fuzz/` 使用 nightly |
| 语言 | Rust | 2021 edition | 工作区清单中 `rust-version = 1.85` |
| 工作区 | Cargo 工作区 | resolver 2 | 7 个成员 crate，外加嵌套的 fuzz 工作区 |
| 机器学习框架 | burn | 0.20.1 | 整个工作区启用 `autodiff` |
| CPU 后端 | burn-ndarray | 0.20.1 | 默认的测试与演示后端 |
| GPU/WebGPU 后端 | burn-wgpu | 0.20.1 | 作为工作区依赖存在 |
| 序列化 | serde、serde_json | 1.x | 配置与元数据 |
| 错误处理 | thiserror | 2.x | 库 crate |
| 检查点格式 | safetensors | 0.7.0 | `jepa-compat` |
| ONNX 运行时 | tract-onnx | 0.23.0-dev.2 | `jepa-compat` 运行时路径 |
| CLI | clap | 4.x | `crates/jepa` |
| TUI | ratatui、crossterm | 0.29、0.28 | `crates/jepa` |
| 测试 | cargo test、proptest | 1.x | 单元、集成、文档与属性测试 |
| 基准测试 | criterion | 0.8.2 | 各 crate 的基准测试 |
| 模糊测试 | cargo-fuzz、libfuzzer-sys | nightly、0.4.12 | 独立的 `fuzz/` 工作区 |

</stack>

<structure>
```text
crates/
├── jepa-core/      # 共享契约、语义化张量封装、掩码、能量与配置 [agent: 公共 API 文件需审批]
├── jepa-vision/    # ViT、I-JEPA、V-JEPA、严格的图像/视频参考路径 [agent: 可创建/修改]
├── jepa-train/     # 通用训练编排与调度 [agent: 可创建/修改]
├── jepa-world/     # 规划、记忆与分层世界模型辅助组件 [agent: 可创建/修改]
├── jepa-compat/    # safetensors、键映射、ONNX 元数据/运行时 [agent: 可创建/修改]
├── jepa/           # CLI 二进制、演示与 ratatui 仪表盘 [agent: 可创建/修改]
└── jepa-web/       # 含 JS 资源与 WASM 导出的浏览器演示 crate [agent: 可创建/修改]
.github/workflows/  # CI 门禁与发布冒烟检查 [agent: 需审批]
docs/               # 项目文档 [agent: 可创建/修改]
docs/agentic/       # 动态代理记忆：决策与经验教训 [agent: 可创建/修改]
fuzz/               # 独立的 cargo-fuzz 工作区与模糊测试目标 [agent: 谨慎修改]
scripts/            # 一致性与导出脚本 [agent: 需审批]
specs/differential/ # 严格的 I-JEPA 一致性测试夹具与夹具工具 [agent: 需审批]
target/             # 生成的构建产物与演示产物 [agent: 禁止编辑]
README.md           # 项目公开概览 [agent: 可创建/修改]
CONTRIBUTING.md     # 开发流程与提交约定 [agent: 可创建/修改]
CHANGELOG.md        # 发布历史 [agent: 可创建/修改]
docs/ARCHITECTURE.md    # 架构图、不变量与边界说明 [agent: 可创建/修改]
docs/QUALITY_GATES.md   # 精确验证命令与上报说明 [agent: 可创建/修改]
docs/RELEASE.md         # 发布检查清单与当前发布约束 [agent: 可创建/修改]
docs/ROADMAP.md         # 近期里程碑与退出标准 [agent: 可创建/修改]
docs/PRODUCTION_GAPS.md # 生产就绪度的诚实阻塞项登记表 [agent: 可创建/修改]
Cargo.toml          # 工作区成员与共享依赖版本 [agent: 需审批]
Cargo.lock          # 锁定的依赖图 [agent: 需审批]
```

模块边界：
- `jepa-core` 是契约层。所有库 crate 都依赖它。
- `jepa-vision`、`jepa-train`、`jepa-world` 和 `jepa-compat` 是构建在 `jepa-core` 之上的库层。
- `crates/jepa` 是唯一的二进制 crate，依赖工作区中所有其他 crate。
- `crates/jepa-web` 是复用模型 crate 的浏览器演示 crate；其导出路径目前运行在基于 CPU 的 WASM 后端上，WebGPU 路径仍保持在内部。
- `fuzz/` 不是普通的工作区成员。应将其视为独立的、仅限 nightly 的验证面。
</structure>

<commands>

| 任务 | 命令 | 说明 |
|------|---------|-------|
| 工作区检查 | `cargo check --workspace --all-targets` | 最快的全仓库编译门禁 |
| 工作区测试 | `cargo test --workspace` | 运行单元、集成与文档测试 |
| 仅核心测试 | `cargo test -p jepa-core` | 在运行更大范围的工作区测试前使用 |
| 视觉测试 | `cargo test -p jepa-vision` | 包含严格路径的单元测试 |
| 兼容性测试 | `cargo test -p jepa-compat` | 覆盖 safetensors、ONNX、键映射 |
| CLI/TUI 测试 | `cargo test -p jepa` | clap 解析与演示辅助函数 |
| 浏览器演示测试 | `cargo test -p jepa-web` | 覆盖面向 WASM 的配置与推理边界 |
| Clippy | `cargo clippy --workspace --all-targets -- -D warnings` | CI 中警告即错误 |
| 格式检查 | `cargo fmt -- --check` | 仅用 `cargo fmt` 来应用格式 |
| 严格一致性 | `scripts/run_parity_suite.sh` | 运行所有内置的严格图像基准夹具 |

CI 还会从 `.github/workflows/ci.yml` 运行额外的门禁：`cargo doc --no-deps --all-features`、`cargo llvm-cov --workspace --all-features --fail-under-lines 80 --summary-only`、`cargo bench --workspace --no-run`、crate 打包冒烟检查、nightly 模糊测试冒烟，以及 `rustsec` 审计。
</commands>

<conventions>
  <code_style>
    文件与模块使用 `snake_case`。类型使用 `PascalCase`。常量使用 `SCREAMING_SNAKE_CASE`。
    让公共的、涉及张量的 API 对 `B: Backend` 保持泛型。
    当已有包装类型存在时，优先使用 `Representation<B>`、`Energy<B>` 和 `Action<B>` 等语义包装类型，而非直接暴露原始 `Tensor` 类型。
    库 crate 使用带类型的 `thiserror` 枚举。`crates/jepa` 中的 CLI 与 TUI 代码使用 `anyhow::Result` 配合 `.context(...)`。`crates/jepa-web` 通过带类型的内部错误进行校验，并在 WASM 边界处将其映射为字符串错误。
    测试位于所属文件底部的 `#[cfg(test)] mod tests` 中，除非测试另有说明，否则在 CPU 上使用 `burn_ndarray::NdArray<f32>`。
    导入顺序交由 `rustfmt` 管理。crate 内部优先使用 `use crate::...`，跨 crate 时使用显式的 crate 名称。
  </code_style>

  <patterns>
    <do>
      - 在信任用户提供或合成得到的值之前，对配置调用 `.validate()`。
      - 在 gather 与切片操作中保留掩码元数据；`Representation::gather` 是参考行为。
      - 在注释、文档与代码评审记录中，明确区分严格与近似的训练语义。
      - 为行为修复添加回归测试，尤其是涉及掩码、目标位置与检查点加载的部分。
      - 让演示与冒烟测试保持小巧、确定性强且对 CPU 友好。
    </do>
    <dont>
      - 不要在库代码中使用 `unwrap()` 或 `expect()`。应返回带类型的错误。
      - 不要将 `jepa_train::JepaComponents::forward_step` 视为严格掩码的语义参考路径。
      - 不要为了让测试通过而放宽一致性容差或删除回归产物。
      - 未经批准，不要添加依赖、特性或修改清单。
      - 更新 CLI 标志时，必须同步更新 `crates/jepa/src/cli.rs` 中的 clap 测试。
    </dont>
  </patterns>

  <commit_conventions>
    提交信息格式为 `type(scope): description`。
    `CONTRIBUTING.md` 中允许的 scope：`core`、`vision`、`world`、`train`、`compat`、`cli`、`web`、`docs`、`specs`。
  </commit_conventions>
</conventions>

<workflows>
  <new_feature>
    1. 将任务路由到最小的所属 crate。
    2. 如果改动涉及 `Cargo.toml`、`Cargo.lock`、CI 文件、脚本、一致性夹具或 `jepa-core` 公共契约文件，则停止并请求批准。
    3. 先在所属 crate 中添加或更新最窄范围且有用的测试。
    4. 在引入新的辅助函数之前，先使用现有的 crate 内模式实现该特性。
    5. 运行所属 crate 的测试，然后运行 `cargo check --workspace --all-targets`。
    6. 运行 `cargo test --workspace`、`cargo clippy --workspace --all-targets -- -D warnings` 和 `cargo fmt -- --check`。
    7. 如果严格图像语义发生了变化，请运行 `scripts/run_parity_suite.sh`。
  </new_feature>

  <bug_fix>
    1. 用一个失败的单元测试、集成测试或一致性测试复现该问题。
    2. 修复能够承载该行为的最小层。
    3. 反复运行目标 crate 的测试命令，直至通过。
    4. 扩展到全工作区验证。
    5. 检查该修复是否改变了公共行为，如有需要则在 `README.md` 或 `CHANGELOG.md` 中记录。
  </bug_fix>

  <checkpoint_or_onnx_change>
    1. 确定任务是 safetensors 加载、键重映射、ONNX 元数据、ONNX 运行时执行，还是 CLI encode 行为。
    2. 将特定格式的逻辑保留在 `jepa-compat` 内部。
    3. 优先使用能区分文件缺失、格式无效与形状不匹配的带类型错误。
    4. 当 CLI encode 行为发生变化时，运行 `cargo test -p jepa-compat` 和 `cargo test -p jepa`。
    5. 如果 ONNX 运行时或导出假设发生变化，请检查 `scripts/export_ijepa_onnx.py` 并记录任何外部 Python 依赖要求。
  </checkpoint_or_onnx_change>
</workflows>

<boundaries>
  <zone_map>

| 区域 | 路径 | 规则 |
|------|-------|------|
| 自主 | `crates/jepa-vision/src/`, `crates/jepa-train/src/`, `crates/jepa-world/src/`, `crates/jepa-compat/src/`, `crates/jepa/src/`, `crates/jepa-web/src/`, `crates/jepa-web/js/`, `crates/jepa-web/assets/`, `crates/jepa-web/index.html`, `crates/*/examples/`, `crates/*/benches/`, `docs/`, `README.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, `fuzz/fuzz_targets/`, `.codex/skills/` | 代理可自由创建与修改，然后运行本地验证 |
| 受限 | `Cargo.toml`, `Cargo.lock`, `crates/*/Cargo.toml`, `fuzz/Cargo.toml`, `.github/workflows/`, `scripts/`, `specs/differential/`, `crates/jepa-core/src/lib.rs`, `crates/jepa-core/src/encoder.rs`, `crates/jepa-core/src/predictor.rs`, `crates/jepa-core/src/energy.rs`, `crates/jepa-core/src/masking.rs`, `crates/jepa-core/src/collapse.rs`, `crates/jepa-core/src/types.rs` | 可自由读取。编辑前须征得同意 |
| 禁止 | `.env`, `.env.*`, `.git/`, `target/`, `fuzz/target/` | 绝不要读取或修改密钥或生成的内部产物 |

  </zone_map>

  <safety_checks>
    在执行任何破坏性操作、重写夹具或覆盖受限路径之前：
    1. 说明确切的文件或命令。
    2. 说明失败模式。
    3. 等待确认。
  </safety_checks>
</boundaries>

<troubleshooting>
  <known_issues>

| 现象 | 原因 | 修复 |
|---------|-------|-----|
| `input shape mismatch: expected ... got ...` | ONNX 模型的输入维度是静态的或绑定方式不同 | 使用 `OnnxEncoder::from_path_with_input_shape(...)`，或对齐调用方的形状 |
| `WarmupExceedsTotal` 或无效的 train CLI 配置 | `warmup` 大于 `steps`，或其他配置不变量校验失败 | 修正 CLI 参数并重新运行配置校验 |
| `test_ijepa_strict_fixture_parity` 显示为被忽略 | 该一致性测试有意设于夹具运行器之后 | 从仓库根目录运行 `scripts/run_parity_suite.sh` |
| `failed to inject weights from ...` | safetensors 检查点的形状或键映射与所选预设不匹配 | 使用匹配的 `VitConfig` 预设与 `ijepa_vit_keymap()` 路径 |
| `expected Tensor<_, 3> found Tensor<_, 2>` | 某个 `reshape`、`sum` 或 `squeeze` 意外改变了秩 | 检查各中间维度并恢复 `[batch, seq, embed]` 形状 |
| `jepa-web` 中出现 `input shape [...] does not match model expectation [...]` | 浏览器推理的像素被缩放或重塑为错误的模型尺寸 | 在调用 `run_inference_on_data` 之前，将尺寸调整为当前启用的 `tiny_test` 模型形状（`1x8x8`） |
| `jepa-web` 中出现 `training already completed at step ...` | 在配置的运行结束后，UI 或调用方仍在继续调用 step API | 在继续之前创建或重置训练会话 |
| `Blocking waiting for file lock on build directory` | 多个 cargo 任务共享同一份检出 | 串行执行 cargo 命令，或等待竞争任务结束 |

  </known_issues>

  <recovery_patterns>
    1. 先阅读第一个编译器或运行时错误，再看级联失败。
    2. 运行能复现该问题的最小 crate 命令。
    3. 如果改动涉及严格图像行为，请运行 `scripts/run_parity_suite.sh`。
    4. 在假定仓库干净之前，先用 `git status --short` 检查是否存在重叠的进行中改动。
    5. 如果怀疑共享契约出现回归，请检查 `crates/jepa-core/src/lib.rs` 及相关公共类型文件。
  </recovery_patterns>
</troubleshooting>

<environment>
  运行环境（harness）：读取 `CLAUDE.md` 与 `.codex/skills/*.md` 的终端代理
  文件系统范围：完整仓库根目录，包括嵌套的 `fuzz/` 工作区
  网络访问：可选 [verify]。下载外部模型与执行 Python 导出流程时必需
  工具访问：`git`、`cargo`、`rustfmt`、`clippy`、`python3` 及 shell 工具
  人机交互模式：同步聊天。受限编辑与破坏性操作前须询问
</environment>

<skills>
  仓库本地技能位于 `.codex/skills/`，并在 `.claude/skills/` 与 `.agents/skills/` 处有符号链接。
  仅加载与当前领域匹配的文件。

  可用技能：
  - `workspace-development.md`：将工作路由到正确的 crate，并将共享契约变更限定在局部
  - `strict-vision-models.md`：严格图像与视频语义、burn 张量形状规范、对一致性敏感的变更
  - `testing-and-parity.md`：单元、集成、属性、模糊测试以及严格一致性工作流
  - `checkpoint-and-onnx.md`：safetensors、键映射、ONNX 元数据、运行时与导出假设
  - `cli-and-demos.md`：clap 接口面、命令报告器、演示流程与 TUI 事件处理
</skills>

<memory>
  <project_decisions>
    唯一事实来源：`docs/agentic/project-decisions.md`
    当任务引入或确认了持久的架构或工作流决策时，更新该文件。
  </project_decisions>

  <lessons_learned>
    唯一事实来源：`docs/agentic/lessons-learned.md`
    当某种失败模式、调试捷径或验证规则被证明可多次复用时，追加简短、可复用的条目。
  </lessons_learned>
</memory>
