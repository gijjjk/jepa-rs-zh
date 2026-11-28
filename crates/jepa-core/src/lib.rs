//! # jepa-core
//!
//! **联合嵌入预测架构（Joint Embedding Predictive Architecture, JEPA）**
//! 的核心 trait 与张量抽象。
//!
//! JEPA（LeCun, 2022）是一种自监督学习（self-supervised learning）框架，它在*表示空间（representation space）*
//! 而非像素空间中进行预测。JEPA 模型并不重建原始输入（如 MAE 或 BERT 那样），
//! 而是学习从可见的上下文区域预测被掩码目标区域的潜变量表示。这样可避免
//! 将模型容量浪费在像素级细节上，并促使编码器（encoder）捕捉高层语义结构。
//!
//! ```text
//!                   ┌────────────────┐
//!        x_context ─►  Context       │
//!                   │  Encoder (θ)   ├─► s_x ──┐
//!                   └────────────────┘         │
//!                                              ▼
//!                                        ┌──────────┐
//!                              z (opt.) ─►          │
//!                                        │ Predictor├─► ŝ_y ──┐
//!                     target_positions ─►│          │         │
//!                                        └──────────┘         │  ┌──────────┐
//!                                                             ├──► EnergyFn │─► loss
//!                   ┌────────────────┐                        │  └──────────┘
//!        x_target  ─►  Target        │                        │
//!                   │  Encoder (ξ)   ├─► s_y ─────────────────┘
//!                   └────────────────┘
//!                        ↑
//!                        │ EMA(θ → ξ)
//! ```
//!
//! 本 crate 是**后端无关（backend-agnostic）**的：所有承载张量的 API 均对
//! [`burn::tensor::backend::Backend`] 泛型化，因此可配合任意 burn 后端
//! （NdArray、Wgpu、Tch 等）使用。
//!
//! ## crate 结构
//!
//! | 模块 | 用途 |
//! |--------|---------|
//! | [`encoder`] | [`Encoder`] trait——将原始输入映射为 [`Representation`] |
//! | [`predictor`] | [`Predictor`] trait——根据上下文预测目标表示 |
//! | [`energy`] | [`EnergyFn`] trait 及其实现（[`L2Energy`]、[`CosineEnergy`]、[`SmoothL1Energy`]） |
//! | [`masking`] | [`MaskingStrategy`] trait 及其实现（[`BlockMasking`]、[`SpatiotemporalMasking`]、[`MultiBlockMasking`]、[`ObjectMasking`]） |
//! | [`collapse`] | [`CollapseRegularizer`] trait 及其实现（[`VICReg`]、[`BarlowTwins`]） |
//! | [`ema`] | [`Ema`]——指数移动平均（EMA）更新器，支持可选的余弦调度 |
//! | [`types`] | 语义张量包装类型：[`Representation`]、[`Energy`]、[`MaskSpec`]、[`InputShape`] |
//! | [`config`] | [`JepaConfig`]，含 ViT 预设与经过校验的 [`JepaConfigBuilder`] |
//!
//! ## 快速开始
//!
//! ```rust
//! use jepa_core::{Encoder, Predictor, EnergyFn, MaskingStrategy};
//! use jepa_core::types::{Representation, InputShape};
//! use jepa_core::energy::L2Energy;
//! use jepa_core::masking::BlockMasking;
//! use jepa_core::ema::Ema;
//! use rand::SeedableRng;
//!
//! // Configure masking: 4 target blocks covering ~15-20% of patches
//! let masking = BlockMasking {
//!     num_targets: 4,
//!     target_scale: (0.15, 0.2),
//!     target_aspect_ratio: (0.75, 1.5),
//! };
//!
//! // Generate a mask for a 14×14 patch grid (ViT-H/14 on 224×224)
//! let shape = InputShape::Image { height: 14, width: 14 };
//! let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);
//! let mask = masking.generate_mask(&shape, &mut rng);
//! assert!(mask.validate().is_ok());
//!
//! // EMA with cosine momentum schedule
//! let ema = Ema::with_cosine_schedule(0.996, 100_000);
//! assert!((ema.get_momentum(0) - 0.996).abs() < 1e-6);
//! ```
//!
//! ## 参考文献
//!
//! - LeCun, Y. (2022). *A Path Towards Autonomous Machine Intelligence*.
//! - Assran, M. et al. (2023). *Self-Supervised Learning from Images with a
//!   Joint-Embedding Predictive Architecture*. CVPR.
//! - Bardes, A. et al. (2024). *V-JEPA: Latent Video Prediction for Visual
//!   Representation Learning*.
//! - Bardes, A. et al. (2025). *V-JEPA 2: Self-Supervised Video Models Enable
//!   Understanding, Generation, and Planning*.

pub mod collapse;
pub mod config;
pub mod ema;
pub mod encoder;
pub mod energy;
pub mod masking;
pub mod predictor;
pub mod types;

// --- 类型 ---
pub use types::{Energy, InputShape, MaskError, MaskSpec, Representation};

// --- Trait ---
pub use collapse::CollapseRegularizer;
pub use encoder::Encoder;
pub use energy::EnergyFn;
pub use masking::MaskingStrategy;
pub use predictor::Predictor;

// --- 配置 ---
pub use config::{ConfigError, JepaConfig, JepaConfigBuilder};

// --- 具体实现 ---
pub use collapse::{BarlowTwins, VICReg};
pub use ema::{CosineMomentumSchedule, Ema};
pub use energy::{CosineEnergy, L2Energy, SmoothL1Energy};
pub use masking::{BlockMasking, MultiBlockMasking, ObjectMasking, SpatiotemporalMasking};
