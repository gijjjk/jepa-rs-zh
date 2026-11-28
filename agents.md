<overview>
仅当任务能从并行工作中受益时才使用本文件。若只有单个代理在运行，则将其视为任务分解与评审策略。
</overview>

<roles>

| 角色 | 模型层级 | 职责 | 边界 |
|------|------------|----------------|------------|
| 编排者 | frontier | 分解任务、分配文件所有权、审查集成风险 | 绝不直接提交实现代码 |
| 实现者 | frontier | 进行 crate 范围内的代码修改并运行本地验证 | 未经批准绝不编辑受限路径 |
| 专家 | frontier | 处理 `jepa-vision`、`jepa-compat` 或 `crates/jepa` 中领域性较强的工作 | 仅在声明的文件内工作 |
| 评审者 | frontier | 检查正确性、回归、一致性影响与边界违规 | 绝不在同一轮中修复问题；将工作退回 |

</roles>

<shared_context>
先阅读 `CLAUDE.md`。然后仅从 `.codex/skills/` 加载相关的仓库本地技能。

常见路由：
- 工作区或跨 crate 变更：`workspace-development.md`
- 视觉或掩码变更：`strict-vision-models.md`
- 测试、CI 或一致性工作：`testing-and-parity.md`
- safetensors 或 ONNX 工作：`checkpoint-and-onnx.md`
- CLI、演示或 TUI 工作：`cli-and-demos.md`
</shared_context>

<delegation_protocol>
1. 在开始任何编辑之前分析任务并指派所属 crate。
2. 比较目标文件集是否存在重叠。
3. 将常规的 crate 内工作委派给实现者。
4. 当一致性敏感、ONNX 或 TUI 领域在任务中占主导时，将其委派给专家。
5. 架构或边界决策保留给编排者。
6. 只要任务涉及 `jepa-core`、严格一致性夹具、清单或公共 CLI 行为，就要求经过一次评审者检查。
7. 仅在所有被分配的文件所有者都报告目标测试通过后才进行集成。
</delegation_protocol>

<task_format>
```text
## 任务：[清晰标题]

目标：
- [完成时的预期状态]

上下文：
- 需要读取的文件：[精确路径]
- 需要修改的文件：[精确路径]
- 相关 crate 或类型：[精确名称]

验收标准：
- [ ] 针对性测试通过：[精确命令]
- [ ] 若共享行为有变更，工作区检查通过
- [ ] 未在未经批准的情况下修改受控路径

约束：
- 不得修改：[范围外路径]
- 出现以下情况需上报：[公共 API、清单文件、一致性夹具、CI、脚本]

交接：
- 报告变更的文件、执行的命令与残余风险
```
</task_format>

<state_machine>
`PENDING -> ASSIGNED -> IN_PROGRESS -> REVIEW -> APPROVED -> DONE`

替代出口：
- `IN_PROGRESS -> BLOCKED`：当代理报告失败内容、已尝试的操作以及所需输入时
- `REVIEW -> REJECTED`：当评审者明确指出确切缺陷与预期修复时
- `BLOCKED -> ESCALATED`：当阻塞项是需要受限编辑或未解决的设计冲突时
</state_machine>

<parallel_execution>
可安全并行：
- 没有共享文件所有权的不同 crate
- 文档与技能更新
- 不同 crate 中的新测试
- `jepa-world` 工作与 `jepa-compat` 或 `crates/jepa` 并行

必须串行：
- `Cargo.toml`、`Cargo.lock`、`.github/workflows/ci.yml`
- `scripts/` 与 `specs/differential/`
- `crates/jepa-core/src/lib.rs` 及其他受限公共契约文件
- 任何修改 `crates/jepa/src/cli.rs` 中 clap 标志及其对应命令实现的任务

冲突处理协议：
1. 编辑前检测重叠。
2. 优先处理文件集更小、更核心的任务。
3. 等待该任务完成合入。
4. 变基（rebase）、重新运行目标测试，然后继续。
</parallel_execution>

<review_gates>
评审者检查清单：
- 公共行为如实符合严格与近似语义的区分
- 新增或变更的 CLI 标志都有 clap 测试
- 涉及掩码流程与目标位置时，必须有测试覆盖
- 在需要时已运行 `cargo check --workspace --all-targets`、`cargo test --workspace`、`cargo clippy --workspace --all-targets -- -D warnings` 与 `cargo fmt -- --check`
- 严格图像路径变更时已运行 `scripts/run_parity_suite.sh`
</review_gates>

<escalation>
在以下情况下上报给人类：
- 需要编辑 `Cargo.toml` 或 `Cargo.lock`
- 必须变更 `jepa-core` 公共契约或重导出接口
- 必须变更一致性夹具或容差
- 需要修改 CI 工作流或脚本
- 在会改变行为的决策上，信心低于 70%

上报格式：
```text
**上报（ESCALATION）**：[一句话摘要]
**上下文（Context）**：[crate 或路径]
**阻塞项（Blocker）**：[具体问题]
**选项（Options）**：
1. [选项] — 权衡：[收益与成本]
2. [选项] — 权衡：[收益与成本]
**建议（Recommendation）**：[最佳选项]
```
</escalation>
