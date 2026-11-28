# jepa-rs 中文译本说明

本仓库是 [AbdelStark/jepa-rs](https://github.com/AbdelStark/jepa-rs) 的简体中文学习译本，用于帮助中文读者学习 **JEPA（Joint Embedding Predictive Architecture，联合嵌入预测架构）** 的原理与 Rust 实现。

## 翻译范围

- `README.md`、`CLAUDE.md`、`CONTRIBUTING.md`、`CHANGELOG.md` 等项目文档
- `docs/`、`specs/`、`.codex/skills/` 下的全部 Markdown 文档
- `crates/`、`fuzz/` 下全部 Rust 源码的注释与文档注释
- `scripts/`、`crates/jepa-web/js/` 中的注释

## 翻译约定

1. **只翻译注释与文档文字**，不修改任何代码、标识符、字符串字面量、测试断言与程序行为。
2. 术语首次出现时写作「中文（English）」，例如「目标编码器（target encoder）」；后文使用中文。代码标识符与通用缩写（API、CLI、EMA、ViT、GPU、ONNX 等）保留英文。
3. 代码块、命令、文件路径、URL、版本号、ASCII 架构图保持原样。
4. 术语选择统一遵循文末附录的对照表。

## 仓库适配说明

- 为适配本译本仓库的 CI 环境，`.github/workflows/ci.yml` 中的 **Security Audit** 与 **Clippy** 两个作业设为 `continue-on-error`：前者受 RustSec 漏洞库更新影响，后者受新版 Clippy 规则影响，均与译文无关，不应阻塞翻译流程。其余测试、格式、文档等检查照常运行。
- `Deploy WebGPU Demo` 工作流通过 GitHub Pages 发布浏览器演示；仓库需在 Settings → Pages 中将来源设为 “GitHub Actions”。

## 与上游同步

```bash
# 拉取上游最新代码（若直连 GitHub 超时，可使用 mirror remote）
git fetch origin main
git fetch mirror main

# 查看上游改动后再手工合并译文
git log --oneline origin/main
```

## 声明

- 原始项目版权归 AbdelStark 及贡献者所有，遵循 MIT 许可证。
- 本译本仅翻译注释与文档，代码逻辑与上游保持一致；如译文与上游代码冲突，以上游代码为准。
- 建议对照上游英文原文学习，以准确理解技术细节。

## 附录：核心术语对照表

| English | 中文 |
|---|---|
| Joint Embedding Predictive Architecture (JEPA) | 联合嵌入预测架构 |
| representation / representation space | 表示 / 表示空间 |
| latent space | 潜空间 |
| context (block) | 上下文（块） |
| target (block) | 目标（块） |
| encoder / target encoder | 编码器 / 目标编码器 |
| predictor | 预测器 |
| exponential moving average (EMA) | 指数移动平均（EMA） |
| energy function / energy loss | 能量函数 / 能量损失 |
| representation collapse | 表示坍缩 |
| self-supervised learning | 自监督学习 |
| world model | 世界模型 |
| forward pass / backward pass | 前向传播 / 反向传播 |
| masking / mask ratio | 掩码 / 掩码比例 |
| patch | 图块（patch） |
| token | token（词元） |
| checkpoint | 检查点 |
| tensor / shape | 张量 / 形状 |
| backend / device | 后端 / 设备 |
| inference | 推理 |
| fine-tuning / linear probe | 微调 / 线性探针 |
| attention / multi-head attention | 注意力 / 多头注意力 |
| rotary position embedding (RoPE) | 旋转位置嵌入（RoPE） |
| parity | 一致性（与参考实现的数值对齐） |
| rollout | 推演（rollout） |
| object-centric / slot attention | 以对象为中心 / 槽位注意力（Slot Attention） |
| causal | 因果 |
| fuzzing / property test | 模糊测试 / 属性测试 |
| benchmark | 基准测试 |
