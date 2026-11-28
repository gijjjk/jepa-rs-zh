<p align="center">
  <h1 align="center">jepa-rs</h1>
  <p align="center">
    <strong>Joint Embedding Predictive Architecture in Rust</strong>
  </p>
  <p align="center">
    <a href="https://github.com/AbdelStark/jepa-rs/actions"><img src="https://img.shields.io/github/actions/workflow/status/AbdelStark/jepa-rs/ci.yml?branch=main&style=flat-square&logo=github&label=CI" alt="CI"></a>
    <a href="https://github.com/AbdelStark/jepa-rs/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg?style=flat-square" alt="License: MIT"></a>
    <a href="https://docs.rs/jepa-core"><img src="https://img.shields.io/badge/docs-docs.rs-blue.svg?style=flat-square" alt="docs.rs"></a>
    <a href="https://crates.io/crates/jepa-core"><img src="https://img.shields.io/crates/v/jepa-core.svg?style=flat-square" alt="crates.io"></a>
  </p>
</p>

---

**JEPA**（联合嵌入预测架构，Joint Embedding Predictive Architecture）的 Alpha 阶段 Rust 实现——这是 [Yann LeCun 与 Meta AI](https://openreview.net/pdf?id=BZ5a1r-kVsf) 提出的自监督学习框架，用于学习在表示空间而非像素空间中进行预测的世界模型。

**jepa-rs** 构建于 [burn](https://burn.dev) 深度学习框架之上，为 I-JEPA（图像）、V-JEPA（视频）、C-JEPA（因果、以对象为中心）以及分层世界模型提供模块化、与后端无关的构建块。它包含命令行界面（CLI）、交互式终端用户界面（TUI）仪表盘、用于本地实验的浏览器演示 crate、safetensors 检查点加载、ONNX 元数据检查，以及面向 Facebook Research 模型的预训练模型注册表。

> **中文译本说明**：本仓库是 [AbdelStark/jepa-rs](https://github.com/AbdelStark/jepa-rs) 的简体中文学习译本，仅翻译注释与文档，代码逻辑与上游保持一致。翻译约定、术语表与上游同步方法见 [TRANSLATION.md](TRANSLATION.md)。

```
                    ┌──────────────┐
                    │   Context    │──── Encoder ────┐
                    │   (visible)  │                 │
   Image/Video ─────┤              │         ┌───────▼───────┐
                    │   Target     │         │   Predictor   │──── predicted repr
                    │   (masked)   │──┐      └───────────────┘          │
                    └──────────────┘  │                                 │
                                      │      ┌───────────────┐          │
                                      └──────│ Target Encoder│── target repr
                                        EMA  │   (frozen)    │          │
                                             └───────────────┘          │
                                                                        │
                                             ┌───────────────┐          │
                                             │  Energy Loss  │◄─────────┘
                                             └───────────────┘
```

## 为什么选择 jepa-rs？

| | jepa-rs | Python（PyTorch） |
|---|---|---|
| **运行时** | 原生二进制，无 Python/CUDA 依赖 | 需要 Python + PyTorch + CUDA |
| **推理** | Safetensors 检查点加载、ONNX 元数据 | PyTorch 运行时 |
| **内存** | Rust 所有权，无 GC 停顿 | Python GC + PyTorch 分配器 |
| **后端** | 任意 burn 后端（CPU、GPU、WebGPU、WASM） | 以 CUDA 为中心 |
| **类型安全** | 编译期张量形状检查 | 运行时形状错误 |
| **部署** | 单一静态二进制 | Docker + Python 环境 |

## 预训练模型

jepa-rs 支持加载 Facebook Research 官方的预训练 JEPA 模型：

| 模型 | 架构 | 参数量 | 分辨率 | 数据集 | 权重 |
|-------|-------------|--------|-----------|---------|---------|
| **I-JEPA ViT-H/14** | ViT-Huge，图块 14 | 632M | 224x224 | ImageNet-1K | [下载](https://dl.fbaipublicfiles.com/ijepa/IN1K-vit.h.14-300e.pth.tar) \| [HuggingFace](https://huggingface.co/facebook/ijepa_vith14_1k) |
| **I-JEPA ViT-H/16-448** | ViT-Huge，图块 16 | 632M | 448x448 | ImageNet-1K | [下载](https://dl.fbaipublicfiles.com/ijepa/IN1K-vit.h.16.448-300e.pth.tar) \| [HuggingFace](https://huggingface.co/facebook/ijepa_vith16_448) |
| **I-JEPA ViT-H/14** | ViT-Huge，图块 14 | 632M | 224x224 | ImageNet-22K | [下载](https://dl.fbaipublicfiles.com/ijepa/IN22K-vit.h.14-900e.pth.tar) |
| **I-JEPA ViT-G/16** | ViT-Giant，图块 16 | 1.0B | 224x224 | ImageNet-22K | [下载](https://dl.fbaipublicfiles.com/ijepa/IN22K-vit.g.16-600e.pth.tar) |
| **V-JEPA ViT-L/16** | ViT-Large，图块 16 | 304M | 224x224 | VideoMix2M | [下载](https://dl.fbaipublicfiles.com/jepa/vit.l.16-k400-300e.pth.tar) |
| **V-JEPA ViT-H/16** | ViT-Huge，图块 16 | 632M | 224x224 | VideoMix2M | [下载](https://dl.fbaipublicfiles.com/jepa/vit.h.16-k400-300e.pth.tar) |

## 快速开始

### 安装

```toml
# Cargo.toml
[dependencies]
jepa-core   = "0.1.0"
jepa-vision = "0.1.0"
jepa-compat = "0.1.0"  # For ONNX + checkpoint loading
```

### CLI

`jepa` 二进制为工作区（workspace）提供统一的命令行界面（CLI）：

```bash
# Install the CLI from crates.io
cargo install jepa

# Or install from the local workspace checkout
cargo install --path crates/jepa

# Launch the interactive TUI dashboard
jepa

# List pretrained models in the registry
jepa models

# Inspect a safetensors checkpoint
jepa inspect model.safetensors

# Analyze checkpoint with key remapping
jepa checkpoint model.safetensors --keymap ijepa --verbose

# Launch a training run
jepa train --preset vit-base-16 --steps 10 --batch-size 1 --lr 1e-3

# Train from a normal image directory tree with deterministic resize/crop/normalize
jepa train --preset vit-base-16 --steps 100 --batch-size 4 \
  --dataset-dir ./images/train --resize 256 --crop-size 224 --shuffle

# Train from a safetensors image tensor dataset [N, C, H, W]
jepa train --preset vit-base-16 --steps 100 --batch-size 1 \
  --dataset train.safetensors --dataset-key images

# Encode inputs through a safetensors checkpoint
jepa encode --model model.safetensors --preset vit-base-16

# Or through an ONNX model
jepa encode --model model.onnx --height 224 --width 224
```

CLI 的 `train` 命令现在会使用 AdamW 和 EMA 执行真正的严格掩码图像优化。每次运行会选择一种输入来源：

- `--dataset-dir <PATH>`：用于递归扫描的图像文件夹数据集（`jpg`、`jpeg`、`png`、`webp`），包含解码、RGB 转换、短边缩放、中心裁剪、CHW 张量转换与归一化
- `--dataset <FILE> --dataset-key <KEY>`：用于形状为 `[N, C, H, W]` 的 safetensors 图像张量
- 不使用任何数据集标志，则回退到合成的随机张量路径

图像文件夹预处理默认情况下，`--crop-size` 取预设的图像尺寸；当省略 `--mean` 和 `--std` 时，使用 ImageNet RGB 归一化统计量。数据集加载目前为单线程。对于 `.safetensors` 和 `.onnx` 输入，`jepa encode` 会执行真实的编码器权重；其他扩展名仍会回退到预设演示路径。

### 可运行示例

`jepa` crate 现在在 `crates/jepa/examples/` 下提供了可运行示例，这些示例调用真实的训练命令，而不是模拟 CLI 路径：

```bash
# Create a tiny recursive image-folder dataset under target/example-data/jepa/
cargo run -p jepa --example prepare_demo_image_folder

# Train for 2 steps on that generated image-folder dataset
cargo run -p jepa --example train_image_folder_demo

# Train for 2 steps with the synthetic fallback path
cargo run -p jepa --example train_synthetic_demo
```

图像文件夹示例刻意使用一个非常小的生成数据集（分布在嵌套子目录中的 6 个 PNG 文件）。这足以对递归数据集发现、解码、缩放、裁剪、归一化、批处理、掩码、优化器更新和 EMA 做一次有意义的冒烟演示，而无需将大型图像语料库提交到 git。它的规模不足以展示真实的表示学习质量；它只是一个执行演示，而非基准测试数据集。

TUI 现在在 `Training` 标签页中将这些演示整合为一个引导式演示运行器。启动 `jepa`，切换到标签 `3`，用 `j/k` 选择演示，按 `Enter` 运行。面板会流式显示真实的运行日志、步指标、损失/能量图表，以及一段简要的结果解读。

位于 `4` 号位的 TUI `Inference` 标签页新增了一个独立的编码器推理引导式演练。它让确定性的演示图像模式通过一个预设 ViT，流式显示阶段变化、逐样本延迟与嵌入统计，并解释表示遥测数据的含义。该演练刻意设计为流水线演示，而非预训练语义基准测试。

如果你想在生成演示数据集后直接运行 CLI：

```bash
cargo run -p jepa -- train --preset vit-small-16 --steps 2 --batch-size 2 \
  --dataset-dir target/example-data/jepa/demo-image-folder \
  --resize 256 --crop-size 224 --shuffle --dataset-limit 6
```

### 加载 SafeTensors 检查点

```rust
use jepa_compat::safetensors::load_checkpoint;
use jepa_compat::keymap::ijepa_vit_keymap;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mappings = ijepa_vit_keymap();
    let checkpoint = load_checkpoint("model.safetensors", &mappings)?;

    println!("Loaded {} tensors", checkpoint.len());
    for key in checkpoint.keys() {
        println!("  {}: {:?}", key, checkpoint.get(key).unwrap().shape);
    }
    Ok(())
}
```

### 从头构建 JEPA 模型

```rust
use burn::prelude::*;
use burn_ndarray::NdArray;
use jepa_core::masking::{BlockMasking, MaskingStrategy};
use jepa_core::types::InputShape;
use jepa_vision::image::IJepaConfig;
use jepa_vision::vit::VitConfig;

type B = NdArray<f32>;

fn main() {
    let device = burn_ndarray::NdArrayDevice::Cpu;

    // Configure I-JEPA with ViT-Huge/14 (matches Facebook pretrained)
    let config = IJepaConfig {
        encoder: VitConfig::vit_huge_patch14(),
        predictor: jepa_vision::image::TransformerPredictorConfig {
            encoder_embed_dim: 1280,
            predictor_embed_dim: 384,
            num_layers: 12,
            num_heads: 12,
            max_target_len: 256,
        },
    };
    let model = config.init::<B>(&device);

    // Generate masks (I-JEPA block masking)
    let shape = InputShape::Image { height: 16, width: 16 }; // 224/14 = 16
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);
    let masking = BlockMasking {
        num_targets: 4,
        target_scale: (0.15, 0.2),
        target_aspect_ratio: (0.75, 1.5),
    };
    let mask = masking.generate_mask(&shape, &mut rng);

    println!("Context tokens: {}, Target tokens: {}",
             mask.context_indices.len(), mask.target_indices.len());
}
```

### 浏览可用模型

```rust
use jepa_compat::registry::{list_models, find_model};

fn main() {
    for model in list_models() {
        println!("{}: {} ({}, {})",
            model.name,
            model.param_count_human(),
            model.architecture,
            model.pretrained_on);
    }

    // Search for a specific model
    if let Some(m) = find_model("vit-h/14") {
        println!("\nFound: {} with {} patches",
            m.name, m.num_patches());
    }
}
```

## 架构

```text
jepa-rs/
├── jepa-core        Core traits, tensor wrappers, masking, energy, EMA
│   ├── Encoder          Trait for context/target encoders
│   ├── Predictor        Trait for latent predictors
│   ├── EnergyFn         L2, Cosine, SmoothL1 energy functions
│   ├── MaskingStrategy  Block, MultiBlock, Spatiotemporal, Object masking
│   ├── CollapseReg      VICReg, BarlowTwins collapse prevention
│   └── EMA              Exponential moving average with cosine schedule
│
├── jepa-vision      Vision transformers and JEPA models
│   ├── VitEncoder       ViT-S/B/L/H/G with 2D RoPE
│   ├── IJepa            I-JEPA pipeline (image)
│   ├── VJepa            V-JEPA pipeline (video, 3D tubelets)
│   ├── SlotAttention    Slot attention encoder for object-centric representations
│   └── Predictor        Transformer-based cross-attention predictor
│
├── jepa-world       World models and planning
│   ├── ActionPredictor  Action-conditioned latent prediction
│   ├── ObjectDynamics   Transformer dynamics predictor for object slots
│   ├── Planner          Random shooting planner with cost functions
│   ├── HierarchicalJepa Multi-level H-JEPA
│   └── ShortTermMemory  Sliding-window memory for temporal context
│
├── jepa-train       Training orchestration
│   ├── TrainConfig      Learning rate schedules, EMA config
│   ├── JepaComponents   Generic forward step orchestration
│   ├── CausalJepa       C-JEPA training loop (frozen encoder, object masking)
│   └── CheckpointMeta   Save/resume metadata
│
├── jepa-compat      Model compatibility and interop
│   ├── ModelRegistry     Pretrained model catalog (Facebook Research)
│   ├── SafeTensors       Load .safetensors checkpoints
│   ├── KeyMap            PyTorch → burn key remapping
│   └── OnnxModelInfo     ONNX metadata inspection and initializer loading
│
├── jepa             CLI and interactive TUI dashboard
│   ├── CLI               models, inspect, checkpoint, train, encode commands
│   └── TUI               Dashboard, Models, Training, Inference, Checkpoint, About tabs
│
└── jepa-web         Browser demo crate
    ├── WASM API          JS-callable training and inference helpers
    ├── Demo UI           HTML, JS, and CSS assets for local browser demos
    └── Backend status    CPU-backed path today; WebGPU scaffolding remains internal
```

所有涉及张量的 API 都对 `B: Backend` 泛型，从而可在 CPU（NdArray）、GPU（WGPU）或 WebAssembly 后端上透明执行。

## ONNX 支持

jepa-rs 通过 `jepa-compat` 提供 ONNX 元数据检查与初始化器加载。借此可以检查模型结构、输入/输出规格，并从 `.onnx` 文件导入权重初始化器。

**当前范围**：元数据检查与权重导入已达到生产可用水平。基于 tract 的 ONNX 图执行已存在（`OnnxSession`、`OnnxEncoder`），但尚未达到生产级——可用于原型设计与测试。

## 示例

| 示例 | 描述 | 运行命令 |
|---------|-------------|-------------|
| `jepa` | 交互式 TUI 仪表盘 | `cargo run -p jepa` |
| `jepa models` | 浏览预训练模型注册表 | `cargo run -p jepa -- models` |
| `jepa train` | 启动一次训练运行 | `cargo run -p jepa -- train --preset vit-base-16` |
| `prepare_demo_image_folder` | 为 `--dataset-dir` 演示生成一个小型递归数据集 | `cargo run -p jepa --example prepare_demo_image_folder` |
| `train_image_folder_demo` | 在生成的图像上运行真实的 `jepa train` 图像文件夹路径 | `cargo run -p jepa --example train_image_folder_demo` |
| `train_synthetic_demo` | 运行真实的 `jepa train` 合成回退路径 | `cargo run -p jepa --example train_synthetic_demo` |
| `ijepa_demo` | 完整的 I-JEPA 前向传播流水线 | `cargo run -p jepa-vision --example ijepa_demo` |
| `ijepa_train_loop` | 带指标的训练循环 | `cargo run -p jepa-vision --example ijepa_train_loop` |
| `world_model_planning` | 带随机打靶规划的世界模型 | `cargo run -p jepa-world --example world_model_planning` |
| `model_registry` | 浏览预训练模型（库） | `cargo run -p jepa-compat --example model_registry` |

浏览器演示位于 `crates/jepa-web`。其导出的 WASM 路径目前使用确定性的 CPU 后端，以保证本地演示与测试可靠；在将其视为可用于 WebGPU 的接口之前，请参阅下文架构与生产环境差距文档。

## 构建与测试

```bash
# Build everything
cargo build --workspace

# Run all tests
cargo test --workspace

# Lint
cargo clippy --workspace --all-targets -- -D warnings

# Format check
cargo fmt -- --check

# Generate docs
cargo doc --workspace --no-deps --open

# Run differential parity tests
scripts/run_parity_suite.sh

# Target a single crate
cargo test -p jepa-core
cargo test -p jepa-vision
cargo test -p jepa-compat
cargo test -p jepa-web
```

### 扩展质量门禁

```bash
# Code coverage (requires cargo-llvm-cov)
cargo llvm-cov --workspace --all-features --fail-under-lines 80

# Fuzz testing (requires cargo-fuzz)
(cd fuzz && cargo fuzz run masking -- -runs=1000)

# Benchmark smoke test
cargo bench --workspace --no-run
```

## 项目文档

- [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md) - crate 边界、数据流与不变量
- [docs/QUALITY_GATES.md](./docs/QUALITY_GATES.md) - 确切的本地与发布验证命令
- [docs/RELEASE.md](./docs/RELEASE.md) - 当前发布检查清单与发布约束
- [docs/ROADMAP.md](./docs/ROADMAP.md) - 带有明确退出标准的下一批里程碑
- [docs/PRODUCTION_GAPS.md](./docs/PRODUCTION_GAPS.md) - 如实记录剩余阻塞项与风险

## 项目状态

截至 **2026-03-16**，本项目处于 **alpha** 阶段。它适用于研究、本地演示与扩展开发；但尚不适合将每个对外宣称的功能面都无条件用于生产部署。具体而言，严格的视频一致性仍待完成，ONNX 图执行仍是原型路径，浏览器演示目前使用基于 CPU 的 WASM 路径。

### 可用功能

- 完整的 I-JEPA、V-JEPA 和 C-JEPA 架构，带有严格的掩码编码器路径
- 包含 6 条命令的 CLI（`models`、`inspect`、`checkpoint`、`train`、`encode`、`tui`）
- 含 6 个标签页（Dashboard、Models、Training、Inference、Checkpoint、About）的交互式 TUI 仪表盘
- 浏览器演示 crate，提供确定性的、基于 CPU 的 WASM 训练与推理，用于本地实验
- SafeTensors 检查点加载，支持自动键映射
- ONNX 元数据检查与初始化器加载
- 带下载 URL 的预训练模型注册表
- 针对 3 个已提交的严格图像基准夹具（fixture）的差分一致性测试
- 全面的测试套件（500+ 个测试）、基于属性的测试、模糊测试目标
- 全部标准 ViT 配置：ViT-S/16、ViT-B/16、ViT-L/16、ViT-H/14、ViT-H/16、ViT-G/16

### 已知局限

- 通用训练器在编码器前向传播之后对 token 进行切片；严格的注意力前掩码可通过 `IJepa::forward_step_strict` 和 `VJepa::forward_step_strict` 获得
- ONNX 支持仅覆盖元数据检查与初始化器加载，不包括图执行
- `jepa-web` crate 在仓库中保留了 `burn-wgpu` 脚手架，但导出的浏览器演示目前仅运行在 `burn-ndarray` CPU 后端上
- 差分一致性测试在 CI 中针对严格图像基准夹具运行；更广泛的视频一致性仍待完成
- 由于工作区各 crate 按版本相互依赖，首次 crates.io 发布必须按依赖顺序进行

## JEPA 变体：我们实现了什么

JEPA 家族已在多篇论文中不断发展壮大。以下确切说明 jepa-rs 实现了什么，以及每个组件如何对应到具体论文与参考代码库。

### I-JEPA（图像）

| | |
|---|---|
| **论文** | [Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://arxiv.org/abs/2301.08243)（Assran 等，CVPR 2023） |
| **参考代码** | [`facebookresearch/ijepa`](https://github.com/facebookresearch/ijepa)（已归档） |
| **jepa-rs 结构体** | `jepa-vision` 中的 `IJepa<B>`（[`crates/jepa-vision/src/image.rs`](crates/jepa-vision/src/image.rs)） |
| **功能** | 自监督图像表示学习。ViT 上下文编码器只看到可见图块；一个轻量预测器预测被掩码的目标图块的表示。目标编码器是上下文编码器的 EMA 副本。 |
| **掩码** | `BlockMasking`——二维图块网格上的连续矩形块。 |
| **忠实路径** | `IJepa::forward_step_strict`——在编码器自注意力*之前*过滤 token（与论文一致）。 |
| **近似路径** | `jepa-train` 中的 `JepaComponents::forward_step`——先编码完整输入再切片（编码器后掩码；更省算力但不忠实于论文）。 |
| **一致性状态** | 3 个已提交的严格图像基准夹具在 CI 中验证通过。 |

### V-JEPA（视频）

| | |
|---|---|
| **论文** | [Revisiting Feature Prediction for Learning Visual Representations from Video](https://arxiv.org/abs/2404.08471)（Bardes 等，2024） |
| **参考代码** | [`facebookresearch/jepa`](https://github.com/facebookresearch/jepa) |
| **jepa-rs 结构体** | `jepa-vision` 中的 `VJepa<B>`（[`crates/jepa-vision/src/video.rs`](crates/jepa-vision/src/video.rs)） |
| **功能** | 将 I-JEPA 扩展到视频。ViT 编码器使用 3D RoPE 处理 3D 管块（tubelet，空间 + 时间）。 |
| **掩码** | `SpatiotemporalMasking`——时空网格中的连续 3D 区域。 |
| **忠实路径** | `VJepa::forward_step_strict`——注意力前掩码。 |
| **一致性状态** | 已实现，但严格的视频一致性尚未得到验证（待完成）。 |

### V-JEPA 2 特性

| | |
|---|---|
| **论文** | [V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning](https://arxiv.org/abs/2506.09985)（Bardes 等，2025） |
| **参考代码** | [`facebookresearch/vjepa2`](https://github.com/facebookresearch/vjepa2) |
| **jepa-rs 支持** | 并非独立的结构体。可通过 V-JEPA 2 的特性配置 `VJepa<B>` 结构体。 |
| **我们从 V-JEPA 2 采用的内容** | 用于 EMA 的**余弦动量调度**——`jepa-core` 中的 `CosineMomentumSchedule`（`Ema::with_cosine_schedule`）。动量在训练过程中从基础值（例如 0.996）逐步升至 1.0。此外还有：`MultiBlockMasking` 策略、ViT-Giant/14 预设。 |
| **我们未实现的内容** | 论文中完整的 V-JEPA 2 训练配方、注意力探针（attentive probing），或规划/动作头。 |

### 分层 JEPA（H-JEPA）——实验性

| | |
|---|---|
| **论文** | 受 [A Path Towards Autonomous Machine Intelligence](https://openreview.net/pdf?id=BZ5a1r-kVsf)（LeCun，2022）启发——最初的 JEPA 立场论文将分层预测描述为一个长期目标。目前尚无独立的 H-JEPA 论文。 |
| **jepa-rs 结构体** | `jepa-world` 中的 `HierarchicalJepa<B>`（[`crates/jepa-world/src/hierarchy.rs`](crates/jepa-world/src/hierarchy.rs)） |
| **功能** | 在不同时间步长（例如步长 2、6、24）上堆叠多个 JEPA 层级。每个层级都有自己的编码器与预测器。这是**实验性**的——不存在参考实现。 |

### 动作条件世界模型——实验性

| | |
|---|---|
| **论文** | 借鉴了 LeCun 立场论文与 [V-JEPA 2](https://arxiv.org/abs/2506.09985)（规划组件）。 |
| **jepa-rs 结构体** | `jepa-world` 中的 `Action<B>`、`ActionConditionedPredictor<B>` trait、`RandomShootingPlanner`（[`crates/jepa-world/src/action.rs`](crates/jepa-world/src/action.rs)、[`crates/jepa-world/src/planner.rs`](crates/jepa-world/src/planner.rs)） |
| **功能** | 在给定当前状态 + 动作的情况下预测下一状态的表示。支持随机打靶（CEM）规划。这是**实验性**的。 |

### C-JEPA（因果）

| | |
|---|---|
| **论文** | [Causal-JEPA: Learning World Models through Object-Level Latent Interventions](https://arxiv.org/abs/2602.11389)（Nam 等，2025） |
| **参考代码** | [`galilai-group/cjepa`](https://github.com/galilai-group/cjepa) |
| **jepa-rs 结构体** | `jepa-core` 中的 `ObjectMasking`、`jepa-vision` 中的 `SlotAttention<B>` / `SlotEncoder<B>`、`jepa-train` 中的 `CausalJepaComponents`、`jepa-world` 中的 `ObjectDynamicsPredictor<B>` |
| **功能** | 以对象为中心的 JEPA：掩码整个对象（而非图块），使用冻结编码器配合槽位注意力、以身份锚定的被掩码 token，以及联合历史 + 未来的 MSE 损失。可在对象表示空间中实现因果推理与高效的 CEM 规划（相比基于图块的模型减少约 98% 的 token）。 |
| **掩码** | `ObjectMasking`——将 N 个对象槽位随机划分为上下文/目标子集。 |
| **训练** | 冻结编码器（无 EMA），仅训练槽位注意力与预测器。`jepa-train` 中的 `CausalJepaComponents::forward_step`。 |
| **规划** | `jepa-world` 中的 `ObjectDynamicsPredictor` + `RandomShootingPlanner`，用于对象空间中基于 CEM 的 MPC。 |

### EB-JEPA 呢？

[EB-JEPA](https://arxiv.org/abs/2602.03604)（Terver 等，2026）是一个独立的、用于基于能量的 JEPA 的轻量级 Python 库。jepa-rs **不是** EB-JEPA 的实现。我们仅将其作为比较参考。`jepa-core` 中的能量函数（L2、Cosine、SmoothL1）是标准的损失公式，而非 EB-JEPA 的能量框架。

### 快速概览

| 变体 | 论文 | jepa-rs 结构体 | 状态 |
|---------|-------|----------------|--------|
| I-JEPA | Assran et al. 2023 | `IJepa<B>` | 严格路径已实现，一致性已验证 |
| V-JEPA | Bardes et al. 2024 | `VJepa<B>` | 严格路径已实现，一致性待验证 |
| V-JEPA 2 | Bardes et al. 2025 | `VJepa<B>` + 余弦 EMA 调度 | 仅选定特性 |
| H-JEPA | LeCun 2022（立场论文） | `HierarchicalJepa<B>` | 实验性，无参考实现 |
| C-JEPA | Nam et al. 2025 | `ObjectMasking`、`SlotAttention`、`CausalJepaComponents`、`ObjectDynamicsPredictor` | 核心支持已实现 |
| 世界模型 | LeCun 2022 + V-JEPA 2 | `ActionConditionedPredictor`、`RandomShootingPlanner` | 实验性 |
| EB-JEPA | Terver et al. 2026 | **未实现** | 仅作比较参考 |

## 参考文献

### 论文

| 论文 | 重点 |
|-------|-------|
| [A Path Towards Autonomous Machine Intelligence](https://openreview.net/pdf?id=BZ5a1r-kVsf) | JEPA 立场论文——分层世界模型（LeCun，2022） |
| [I-JEPA](https://arxiv.org/abs/2301.08243) | 在潜空间中进行掩码预测的自监督图像学习（Assran 等，CVPR 2023） |
| [V-JEPA](https://arxiv.org/abs/2404.08471) | 通过时空掩码扩展到视频（Bardes 等，2024） |
| [V-JEPA 2](https://arxiv.org/abs/2506.09985) | 视频理解、预测与规划（Bardes 等，2025） |
| [C-JEPA](https://arxiv.org/abs/2602.11389) | 通过潜变量干预实现以对象为中心的世界模型（Nam 等，2025） |
| [Slot Attention](https://arxiv.org/abs/2006.15055) | 使用槽位注意力的以对象为中心的学习（Locatello 等，NeurIPS 2020） |
| [EB-JEPA](https://arxiv.org/abs/2602.03604) | 轻量级基于能量的 JEPA 库——仅作比较参考（Terver 等，2026） |

### 官方参考实现

| 仓库 | 模型 | 与 jepa-rs 的关系 |
|------|--------|------------------------|
| [`facebookresearch/ijepa`](https://github.com/facebookresearch/ijepa) | I-JEPA（已归档） | `IJepa<B>` 与键映射的主要参考 |
| [`facebookresearch/jepa`](https://github.com/facebookresearch/jepa) | V-JEPA | `VJepa<B>` 的主要参考 |
| [`facebookresearch/vjepa2`](https://github.com/facebookresearch/vjepa2) | V-JEPA 2 | 余弦 EMA 调度与 ViT-G 配置的参考 |
| [`galilai-group/cjepa`](https://github.com/galilai-group/cjepa) | C-JEPA | `ObjectMasking`、`SlotAttention`、`CausalJepaComponents` 的主要参考 |
| [`facebookresearch/eb_jepa`](https://github.com/facebookresearch/eb_jepa) | EB-JEPA 教程 | 未实现——仅作比较 |

## 贡献

指南参见 [CONTRIBUTING.md](./CONTRIBUTING.md)。

## 许可证

MIT 许可证。详情参见 [LICENSE](./LICENSE)。

---

<p align="center">
  <sub>使用 <a href="https://burn.dev">burn</a> 与 <a href="https://github.com/sonos/tract">tract</a> 构建</sub>
</p>
