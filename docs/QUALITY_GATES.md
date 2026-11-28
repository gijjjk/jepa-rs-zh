# 质量门禁

本文档是本地验证与发布候选检查的真值来源。

## 快速本地门禁

使用能证明该改动的最小命令：

- `cargo test -p jepa-core`
- `cargo test -p jepa-vision`
- `cargo test -p jepa-world`
- `cargo test -p jepa-train`
- `cargo test -p jepa-compat`
- `cargo test -p jepa`
- `cargo test -p jepa-web`

## 共享行为门禁

当改动跨越 crate 边界、改变公开行为，或涉及描述当前行为的文档时，运行以下
命令集：

```bash
cargo check --workspace --all-targets
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt -- --check
```

## 特定接口的补充检查

运行与改动相匹配的额外验证：

- 严格图像语义：`scripts/run_parity_suite.sh`
- 浏览器演示：`cargo test -p jepa-web`
- ONNX、safetensors 或键映射：`cargo test -p jepa-compat`
- CLI 标志或命令行为：`cargo test -p jepa`

## 发布候选门禁

以下是切出发布候选之前，持续集成（CI）应覆盖的检查：

```bash
cargo check --workspace --all-targets
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt -- --check
cargo doc --no-deps --all-features
cargo llvm-cov --workspace --all-features --fail-under-lines 80 --summary-only --ignore-filename-regex '(tui/(ui|app|event|mod)\.rs|main\.rs)$'
cargo bench --workspace --no-run
scripts/run_parity_suite.sh
cargo package -p jepa-core --no-verify
cargo package -p jepa-vision --no-verify --exclude-lockfile
cargo package -p jepa-world --no-verify --exclude-lockfile
cargo package -p jepa-train --no-verify --exclude-lockfile
cargo package -p jepa-compat --no-verify --exclude-lockfile
```

若本地已安装 `cargo-audit`，另需运行：

```bash
cargo audit
```

若已安装 nightly 与 `cargo-fuzz`，请复现当前的模糊测试冒烟任务：

```bash
(cd fuzz && cargo fuzz run masking --target x86_64-unknown-linux-gnu -- -runs=256)
(cd fuzz && cargo fuzz run gather --target x86_64-unknown-linux-gnu -- -runs=256)
(cd fuzz && cargo fuzz run energy --target x86_64-unknown-linux-gnu -- -runs=256)
(cd fuzz && cargo fuzz run checkpoint_parsing --target x86_64-unknown-linux-gnu -- -runs=256)
```

## 门禁中的已知差距

- `cargo package` 冒烟测试目前仅为 `jepa-core`、
  `jepa-vision`、`jepa-world`、`jepa-train` 与 `jepa-compat` 定义。
- 在包冒烟测试与发布预期得到更深入记录之前，`jepa` 与 `jepa-web` 仍需人工
  发布判断。
- 视频一致性尚未纳入由夹具驱动的持续集成（CI）。

## 执行说明

- 当多个 agent 共享同一检出目录时，应串行执行重量级 cargo 命令，否则会出现
  Cargo 文件锁。
- 不得为让门禁通过而削弱一致性（parity）夹具或容差。
- 当 README、CONTRIBUTING 指南或 agent 上下文引用失效的文档链接时，应将其视为
  质量门禁失败。
