# 架构

## 项目定位

`jepa-rs` 是一个用于 JEPA 研究与工具开发的 Rust 工作区（workspace）。它主要
是一个库与本地工具相结合的项目，而非长期运行的服务。

目前对外提供的接口：

- 基于 `burn` 构建的可复用 JEPA 库 crate（Rust 包）
- `crates/jepa` 中的命令行界面（CLI）与终端用户界面（TUI）
- `crates/jepa-web` 中的浏览器演示 crate

## 工作区结构

| crate | 角色 | 依赖 |
|-------|------|------------|
| `jepa-core` | 共享契约、掩码（过程）、语义张量封装、能量、指数移动平均（EMA）、配置 | 仅工作区依赖 |
| `jepa-vision` | ViT（视觉 Transformer）编码器、I-JEPA、V-JEPA、槽位注意力（Slot Attention） | `jepa-core` |
| `jepa-world` | 规划、记忆、分层/世界模型辅助工具 | `jepa-core` |
| `jepa-train` | 通用训练循环、调度、检查点元数据 | `jepa-core` |
| `jepa-compat` | Safetensors、ONNX 元数据/运行时、键映射、模型注册表 | `jepa-core` |
| `jepa` | 命令行界面（CLI）、演示与 ratatui 仪表盘 | 全部库 crate |
| `jepa-web` | 含 WASM 导出与 JS 资源的浏览器演示 crate | `jepa-core`、`jepa-vision`、`jepa-train` |

`fuzz/` 是一个独立的、仅供 nightly 使用的工作区，用于存放 libFuzzer 目标。

## 数据流

### 严格的图像与视频 JEPA

语义参考路径位于 `jepa-vision`：

1. 图块（patch）或管状图块（tubelet）嵌入将原始输入转换为带位置的 token（词元）。
2. 掩码过程生成互不相交的上下文与目标索引集合。
3. 上下文编码器在自注意力之前只接触可见 token。
4. 目标编码器在分离的 EMA 路径上生成目标表示。
5. 预测器以上下文嵌入与目标位置为条件。
6. 能量与坍缩正则化共同计算损失。

严格路径之所以重要，是因为编码器之后的切片操作可能通过注意力悄悄泄漏目标
信息。因此：

- `IJepa::forward_step_strict` 是参考图像路径。
- `VJepa::forward_step_strict` 是参考视频路径。
- `jepa-train` 中的 `JepaComponents::forward_step` 仍是一个近似、开销更低的
  辅助函数，文档也如实如此描述。

### 训练编排

`jepa-train` 负责调度、指标以及通用的前向步编排。它有意不重新定义视觉语义。
如果改动涉及掩码放置、token 位置，或与参考实现的一致性（parity），修复应归于
`jepa-vision`。

### 检查点与 ONNX 互操作

`jepa-compat` 负责外部模型格式的处理：

- safetensors 加载与键映射
- ONNX 元数据解析与初始化器提取
- 基于 tract 的 ONNX 执行辅助工具

格式相关代码保留在此处，以免模型 crate 将加载器或运行时关注点泄漏到其公开
API 中。

### 浏览器演示

`jepa-web` 复用模型 crate，但保持当前导出的浏览器路径简单：

- 导出的 WASM API 使用确定性的 `burn-ndarray` CPU 后端。
- `burn-wgpu` 仍被链接，供未来的运行时选择工作使用。
- 浏览器可见的配置与张量形状在 WASM 边界处校验。

浏览器演示用于本地实验，目前并非经过验证的生产 WebGPU 部署目标。

## 关键不变量

- 公开的、承载张量的 API 应优先采用语义封装，例如
  `Representation<B>`、`Energy<B>` 与 `Action<B>`。
- 配置必须在调用方依赖之前完成校验。
- 严格一致性（parity）夹具是图像路径语义回归的真值来源。
- 库 crate 对可被调用方触发的失败返回类型化错误。
- CLI 与 TUI 边界使用带上下文的 `anyhow` 错误。
- 浏览器演示在 WASM 边界处将内部类型化校验错误映射为字符串错误，因为那是面向
  JS 的接口。

## 边界与职责归属

- `jepa-core` 是共享契约层，被视为受门禁管控。
- `Cargo.toml`、`Cargo.lock`、持续集成（CI）、脚本与一致性（parity）夹具均为
  受门禁管控的路径。
- `crates/jepa-web` 在代码与资源改动上可自主处理，但其清单文件仍与其他工作区
  清单一样受门禁管控。

## 验证预期

先采用最小且有效的验证，再扩大范围：

- crate 内部改动：运行所属 crate 的测试。
- 跨 crate 或公开行为改动：运行工作区检查、测试、clippy 与格式门禁。
- 严格图像语义改动：另需运行 `scripts/run_parity_suite.sh`。

确切的命令集合见 [QUALITY_GATES.md](./QUALITY_GATES.md)。

## 运维说明

- 本仓库不对外提供网络服务，因此服务式健康检查与 trace ID 不在范围内。
- 此处的生产就绪意味着接口真实可信、验证可复现、库契约稳定，且发布行为有文档
  记录。
- 当前的阻塞项清单位于 [PRODUCTION_GAPS.md](./PRODUCTION_GAPS.md)。
