# 发布流程

## 当前策略

截至 2026-03-16，发布应被视为 alpha 质量的库与本地工具版本。目前尚无完全
自动化的发布流水线。

## 前置条件

在切出发布候选之前：

- `CHANGELOG.md` 反映全部用户可见的改动。
- `README.md`、`CONTRIBUTING.md` 与 `CLAUDE.md` 描述当前仓库状态。
- [QUALITY_GATES.md](./QUALITY_GATES.md) 中的命令全部通过。
- 已知限制保持真实且可见。

## 候选检查清单

1. 运行 [QUALITY_GATES.md](./QUALITY_GATES.md) 中的发布候选门禁。
2. 重新阅读 README 的状态与限制部分，确认其真实性。
3. 确认任何浏览器演示改动仍如实描述基于 CPU 的导出路径，除非同一发布中已验证
   运行时的 WebGPU 选择。
4. 确认未将 ONNX 图执行描述为生产级，除非运行时路径已被显式加固并重新验证。
5. 更新或确认里程碑与阻塞项文档：
   - [ROADMAP.md](./ROADMAP.md)
   - [PRODUCTION_GAPS.md](./PRODUCTION_GAPS.md)

## 发布顺序

工作区内的 crate 按版本相互依赖，因此首次发布必须遵循依赖顺序。

基于当前清单的安全基础顺序：

1. `jepa-core`
2. `jepa-vision`
3. `jepa-world`
4. `jepa-train`
5. `jepa-compat`
6. `jepa-web`（人工判断；不在当前包冒烟测试范围内）
7. `jepa`（人工判断；不在当前包冒烟测试范围内）

在 `jepa-web` 与 `jepa` 的打包与安装预期被可重复的冒烟检查覆盖之前，不应随意
发布它们。

## 打标签与后续跟进

- 仅在可发布的 crate 成功后，才为发布打标签。
- 验证已发布库 crate 的 docs.rs 构建。
- 确认发布提交对应的 GitHub Actions 持续集成（CI）运行通过。
- 若已发布的 crate 出现问题，应将其撤回（yank）并切出后续补丁，而非重写
  历史。
