# WebGPU 浏览器演示 — 可行性分析与规格说明

> **状态**：研究 / 规格说明
> **日期**：2026-03-14
> **范围**：完全在浏览器内运行、通过 WebGPU 进行训练与推理的 JEPA 演示

---

## 1. 执行摘要

使用 WebGPU 构建一个**在浏览器内同时运行训练与推理**的 jepa-rs 网页演示是**可行的**，但存在限制。Burn 0.20.1 已通过 `burn-wgpu` 支持 WASM + WebGPU 编译，且 jepa-rs 代码库在设计上是后端无关的（`B: Backend`）。然而，基于浏览器的**训练**对 burn 生态而言尚属未知领域（现有演示仅做推理），且 WebGPU 本身存在硬性的内存与性能限制。

**结论**：使用微小模型预设（`tiny_test`：约 12K 参数）配合合成数据，可实现一个有吸引力的演示，展示实时训练损失曲线与推理可视化 — 全部在客户端运行，零服务器依赖。

---

## 2. 技术栈评估

### 2.1 Burn 框架的 WebGPU 支持

| 方面 | 状态 | 说明 |
|--------|--------|-------|
| `burn-wgpu` WASM 目标 | **支持** | 可编译到 `wasm32-unknown-unknown` |
| WebGPU 浏览器后端 | **支持** | 经由 wgpu → WebGPU API |
| `burn-ndarray` WASM 目标 | **支持** | CPU 回退，支持 `no_std` |
| `burn-autodiff` 在 WGPU 上 | **架构上支持** | `Autodiff<Wgpu>` 像任意后端一样组合 |
| `burn-train` Learner | **不兼容 WASM** | 使用 std 线程、文件 I/O、信号处理 |
| 自定义训练循环 | **兼容** | 手动优化器步进循环可在 WASM 中运行 |

**关键洞察**：`burn-train` 的 `Learner` 抽象**不**兼容 wasm，但底层组件（模块、优化器、自动微分、张量）均兼容。jepa-rs 已在 `commands/train.rs` 中使用自定义训练循环，而非 `Learner`，因此这不构成阻塞。

### 2.2 WebGPU 浏览器支持（截至 2026 年 3 月）

| 浏览器 | WebGPU 状态 |
|---------|---------------|
| Chrome/Edge 113+ | 自 2023 年 4 月起稳定 |
| Firefox | 仅 Nightly，约 90% 规范符合度 |
| Safari 26+ | 自 beta 版起支持（2025 年 6 月） |

### 2.3 WebGPU 用于机器学习的局限

| 约束 | 影响 | 缓解措施 |
|-----------|--------|------------|
| GPU 内存：实际约 4-6 GB 上限 | 无法运行大型 ViT 模型 | 使用 `tiny_test`（约 12K）或 `vit_small_patch16`（约 22M） |
| WASM 中没有原生线程 | 训练循环为单线程 | 对演示规模可以接受 |
| 缓冲区大小限制 | 大张量在某些 GPU 上可能失败 | 保持小批大小（1-4） |
| 首次运行着色器编译停顿 | 首次推理暂停 1-3 秒 | 显示加载指示器 |
| 需要 HTTPS | 必须通过 HTTPS 或 localhost 提供服务 | 标准部署实践 |
| 无文件系统访问 | 无法从磁盘加载图像 | 使用合成数据或画布/上传 |

---

## 3. 架构

### 3.1 Crate 组织

```text
crates/
└── jepa-web/                    # New crate (wasm-only binary)
    ├── Cargo.toml               # burn + burn-wgpu with wasm features
    ├── src/
    │   ├── lib.rs               # wasm-bindgen entry points
    │   ├── backend.rs           # Backend type aliases + device init
    │   ├── training.rs          # Browser-adapted training loop
    │   ├── inference.rs         # Inference API exposed to JS
    │   └── state.rs             # Shared model/training state
    ├── index.html               # Trunk entry point
    ├── js/
    │   ├── app.js               # UI orchestration
    │   ├── charts.js            # Loss/metric visualization
    │   └── canvas.js            # Image input/output rendering
    └── assets/
        └── style.css
```

### 3.2 后端配置

```rust
// For WebGPU-capable browsers
type WebBackend = Autodiff<Wgpu>;

// CPU fallback for browsers without WebGPU
type CpuBackend = Autodiff<NdArray<f32>>;
```

演示应在运行时检测 WebGPU 是否可用，若不可用则回退到 `NdArray`（经由 WASM 的 CPU），并给出性能下降的警告。

### 3.3 复用现有 crate 的组件

| 组件 | 来源 crate | Web 兼容性 |
|-----------|-------------|-------------------|
| `VitConfig` 预设 | `jepa-vision` | 直接复用 — 对 `B` 泛型 |
| `VitEncoder` | `jepa-vision` | 直接复用 |
| `IJepa` / `IJepaConfig` | `jepa-vision` | 直接复用 |
| `TransformerPredictor` | `jepa-vision` | 直接复用 |
| `BlockMasking` | `jepa-core` | 直接复用 |
| `L2Energy`、`CosineEnergy` | `jepa-core` | 直接复用 |
| `VICReg`、`BarlowTwins` | `jepa-core` | 直接复用 |
| `Ema` | `jepa-core` | 直接复用 |
| `AdamW` 优化器 | `burn` | 直接复用 |
| `WarmupCosineSchedule` | `jepa-train` | 直接复用 |
| 图像加载/预处理 | `crates/jepa` | **需要适配** — 使用带文件系统的 `image` crate |
| `Learner` / trainer | `burn-train` | **不兼容** — 需要自定义 WASM 循环 |
| 检查点保存/加载 | `jepa-train` | **部分** — 序列化到 IndexedDB 而非文件 |
| 终端用户界面（TUI）仪表盘 | `crates/jepa` | **不适用** — 由 HTML/JS UI 取代 |

**约 80% 的机器学习流水线可直接复用**而无需修改，因为代码库对 `B: Backend` 泛型化。

### 3.4 数据流

```text
Browser UI                          WASM Module (Rust)
──────────                          ──────────────────

[Start Training] ──────────────►    init_training(config)
                                        │
                                        ▼
                                    Create VitEncoder<Autodiff<Wgpu>>
                                    Create IJepa model
                                    Create AdamW optimizer
                                    Create BlockMasking
                                        │
                                        ▼
[Step Button / Timer] ─────────►    train_step()
                                        │
                                        ├─ Generate synthetic batch
                                        ├─ Generate mask (BlockMasking)
                                        ├─ Forward pass (IJepa::forward_step_strict)
                                        ├─ Backward pass (autodiff)
                                        ├─ Optimizer step (AdamW)
                                        ├─ EMA update
                                        │
                 ◄──────────────────────┘
[Update Charts]                     Return { loss, energy, reg, lr, step }

[Upload/Draw Image] ───────────►    run_inference(image_data)
                                        │
                                        ├─ Preprocess to tensor
                                        ├─ Encode (VitEncoder::forward)
                                        │
                 ◄──────────────────────┘
[Show Embeddings]                   Return { embeddings, patch_norms, stats }
```

---

## 4. 演示规格说明

### 4.1 训练标签页

**模型**：`VitConfig::tiny_test()` — 2 层、dim=32、2 个头、约 12K 参数

**数据来源**：合成随机张量（无需文件系统），与现有 `SyntheticTraining` 演示模式一致。

**UI 元素**：
- 模型预设选择器（训练仅支持 tiny_test；仅推理时可用更大模型）
- 超参数控件：学习率、批大小、步数、EMA 动量
- 开始 / 暂停 / 重置按钮
- 实时图表（通过 Chart.js 或类似库）：
  - 总损失随步数变化
  - 能量损失与正则化损失对比
  - 学习率调度曲线
  - EMA 动量曲线
- 步数计数器与已用时间
- 当前掩码可视化（以网格显示上下文与被掩码图块）

**训练循环**：使用 `requestAnimationFrame` 或 `setInterval` 在步骤之间将控制权让回浏览器，防止 UI 卡死。

### 4.2 推理标签页

**模型**：刚训练完成的模型，或任意预设大小的全新随机初始化模型（WebGPU 下最大到 `vit_base_patch16`，CPU 回退下为 `vit_small_patch16`）。

**输入来源**：
1. 内置合成演示图案（渐变、棋盘格、圆环等 — 复用现有的 `demo_pattern_images()` 逻辑）
2. 用户上传的图像（通过 `<input type="file">` 或拖放）
3. 画布绘制（自由手绘，类似 Burn 的 MNIST 演示）

**输出可视化**：
- 以热力图叠加显示每个图块的表示范数
- 嵌入统计量（均值、标准差、最小值、最大值）
- token 级余弦相似度矩阵
- 每次推理调用的延迟

### 4.3 架构可视化标签页

**静态/交互式示意图**，展示：
- JEPA 架构（上下文编码器 → 预测器 → 目标编码器）
- 带掩码叠加的数据流
- 编码器之间的 EMA 关系
- 可点击组件，链接到相关的 Rust 源码模块

---

## 5. 实现计划

### 阶段 1：骨架（1-2 天）

1. 创建 `crates/jepa-web/`，其 `Cargo.toml` 以 `wasm32-unknown-unknown` 为目标
2. 配置带 WASM 特性的 `burn` + `burn-wgpu`
3. 暴露一个最小的 `#[wasm_bindgen]` 函数：创建 `VitEncoder<Wgpu>`，在随机数据上运行一次前向传播，返回嵌入统计量
4. 设置带 `index.html` 的 `trunk` 构建流水线
5. 验证其在启用 WebGPU 的 Chrome 中运行

### 阶段 2：推理演示（2-3 天）

1. 接通图像上传 → 预处理 → 编码器前向 → 显示结果
2. 添加来自现有 `demo.rs` 的合成演示图案（为 WASM 适配）
3. 构建图块范数热力图可视化
4. 添加模型预设选择器
5. 实现 CPU 回退检测 + `NdArray` 后端路径

### 阶段 3：训练演示（3-5 天）

1. 将 `commands/train.rs` 中的训练循环移植为异步让出模式
2. 接通带 `AdamW` 优化器的 `Autodiff<Wgpu>` 后端
3. 实现带 JS 侧调度的逐步执行
4. 构建实时损失图表，流式接收来自 WASM 的数据
5. 添加掩码可视化（上下文/目标图块网格）
6. 添加超参数控件与开始/暂停/重置

### 阶段 4：打磨（2-3 天）

1. 架构图标签页
2. 响应式布局与移动端支持
3. 性能分析与优化
4. 错误处理与浏览器兼容性警告
5. 部署流水线（GitHub Pages 或类似方案）

**预计总计**：8-13 天的专注开发

---

## 6. 风险与缓解措施

| 风险 | 可能性 | 影响 | 缓解措施 |
|------|-----------|--------|------------|
| `Autodiff<Wgpu>` 编译到 WASM 失败 | 低 | 阻塞 | 训练回退到 `Autodiff<NdArray>`；推理仍保留在 Wgpu |
| 浏览器中训练过慢 | 中 | 演示质量 | 使用 `tiny_test` 预设（约 12K 参数）；展示这是真实的训练，而非快速的训练 |
| WASM 二进制过大 | 中 | 用户体验 | 使用 `wasm-opt`、剥离调试信息；目标 <5MB |
| `burn-wgpu` WASM 编译触及递归限制 | 低 | 可修复 | 添加 `#![recursion_limit = "256"]` |
| `image` crate 无法编译到 WASM | 中 | 中等 | 使用来自 JS 画布的原始像素数组；在 Web 路径中绕过 `image` crate |
| 用户浏览器不支持 WebGPU | 中 | 部分 | CPU 回退，并给出明确的性能警告 |
| `rand` crate 的 thread_rng 在 WASM 中不可用 | 低 | 可修复 | 使用 `ChaCha8Rng::seed_from_u64()` — 现有代码已在使用 |
| 大型模型的内存压力 | 超过 base 时为高 | 演示范围 | 训练限制为 tiny/small；推理允许到 base |

---

## 7. 依赖（新增）

| Crate | 用途 | WASM 兼容 |
|-------|---------|-----------------|
| `wasm-bindgen` | Rust ↔ JS 互操作 | 是（核心用途） |
| `web-sys` | 浏览器 API 访问（console、DOM） | 是 |
| `js-sys` | JavaScript 类型绑定 | 是 |
| `console_error_panic_hook` | 浏览器中更好的 panic 消息 | 是 |
| `getrandom` 配合 `js` 特性 | WASM 中的 RNG 熵源 | 是 |
| `serde-wasm-bindgen` | 结构体序列化到 JS | 是 |

**注意**：根据 CLAUDE.md 的门控规则，向工作区添加依赖需要批准。本节记录需要哪些依赖。

---

## 8. 构建与开发

### 构建命令
```bash
# Install trunk
cargo install trunk

# Build and serve
cd crates/jepa-web
trunk serve --open
```

### Cargo.toml 草图
```toml
[package]
name = "jepa-web"
edition.workspace = true

[lib]
crate-type = ["cdylib"]

[dependencies]
jepa-core = { path = "../jepa-core" }
jepa-vision = { path = "../jepa-vision" }
jepa-train = { path = "../jepa-train" }
burn = { workspace = true }
burn-wgpu = { workspace = true }
burn-ndarray = { workspace = true }
wasm-bindgen = "0.2"
web-sys = { version = "0.3", features = ["console"] }
serde-wasm-bindgen = "0.6"
console_error_panic_hook = "0.1"
getrandom = { version = "0.3", features = ["js"] }
serde = { workspace = true }
serde_json = { workspace = true }
rand = { workspace = true }
rand_chacha = { workspace = true }

[features]
default = ["webgpu"]
webgpu = []
cpu-only = []
```

---

## 9. 先前工作与参考文献

- [Burn MNIST Inference Web Demo](https://github.com/tracel-ai/burn/tree/main/examples/mnist-inference-web) — 仅推理，使用 wasm-bindgen
- [Burn Image Classification Web](https://github.com/tracel-ai/burn) — 使用 WGPU + WebGPU 进行推理
- [Burn's Cross-Platform GPU Backend Blog Post](https://burn.dev/blog/cross-platform-gpu-backend/) — burn-wgpu 的架构
- [burn-wgpu crate](https://crates.io/crates/burn-wgpu) — v0.20.1，WebGPU 后端
- [Trunk WASM Bundler](https://trunkrs.dev/) — 用于 Rust WASM Web 应用的构建工具
- [WebGPU Browser AI Guide](https://aicompetence.org/ai-in-browser-with-webgpu/) — WebGPU 用于机器学习的现状
- [WebGPU Bugs Holding Back Browser AI](https://medium.com/@marcelo.emmerich/webgpu-bugs-are-holding-back-the-browser-ai-revolution-27d5f8c1dfca) — 实际限制
- [Client-Side AI in 2025](https://medium.com/@sauravgupta2800/client-side-ai-in-2025-what-i-learned-running-ml-models-entirely-in-the-browser-aa12683f457f) — 经验教训

---

## 10. 待定问题

1. **训练应在 `Autodiff<Wgpu>` 还是 `Autodiff<NdArray>` 上运行？**
   `Autodiff<Wgpu>` 是理想目标（浏览器中的 GPU 加速训练），但 `Autodiff<NdArray>` 更安全且经过验证。可用一个特性开关同时支持两者。

2. **Web crate 应放在工作区中还是独立存在？**
   作为工作区成员对路径依赖更简单，但会给持续集成（CI）增加 WASM 目标要求。带路径依赖的独立工作区可能更清晰。

3. **UI 框架**：纯 JS/HTML 还是 Yew/Leptos/Dioxus（Rust WASM UI 框架）？
   纯 JS 更简单、开发更快，且避免 WASM 二进制体积翻倍。建议 v1 采用。

4. **预训练权重**：演示应附带预训练检查点权重以获得更有意义的推理，还是随机初始化就足以展示架构？预训练权重会增加下载体积，但会显著提升推理演示的教学价值。

---

## 11. 成功标准

- [ ] 用户打开 URL，在其浏览器中看到 JEPA 训练损失实时下降
- [ ] 零服务器端计算 — 一切都在客户端运行
- [ ] 训练使用真实的 jepa-rs 代码路径（掩码、能量、EMA、优化器）
- [ ] 推理生成并可视化图块级嵌入
- [ ] 在启用 WebGPU 的 Chrome 稳定版中可用；对其他浏览器优雅回退
- [ ] WASM 包 < 5 MB（不含任何预训练权重）
- [ ] 在现代硬件上页面加载到首个训练步 < 5 秒
