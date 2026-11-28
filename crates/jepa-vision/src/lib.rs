//! # jepa-vision
//!
//! 用于图像与视频 JEPA 的 ViT（视觉 Transformer）编码器与预测器。
//!
//! 本 crate（Rust 包）提供实现 [`jepa_core`] 中定义的抽象 trait 的
//! 具体视觉模块：
//!
//! ```text
//!  Image / Video
//!       │
//!       ▼
//! ┌────────────┐   ┌──────────────────┐
//! │ Patch /     │──►│  ViT Encoder     │──► Representation
//! │ Tubelet     │   │  (+ 2D/3D RoPE)  │    [B, S, D]
//! │ Embedding   │   └──────────────────┘
//! └────────────┘
//! ```
//!
//! ## 模块
//!
//! | 模块 | 内容 | 参考 |
//! |--------|----------|-----------|
//! | [`patch`] | [`PatchEmbedding`](patch::PatchEmbedding) — 2D 图像图块化（patchification）+ 线性投影 | ViT (Dosovitskiy 2021) |
//! | [`rope`] | [`RotaryPositionEncoding2D`](rope::RotaryPositionEncoding2D) — 2D 旋转位置编码 | RoFormer (Su 2021) |
//! | [`vit`] | [`VitEncoder`](vit::VitEncoder) — 图像 ViT，支持可配置预设（Tiny → giant） | |
//! | [`image`] | [`TransformerPredictor`](image::TransformerPredictor), [`IJepa`](image::IJepa) — 带 `forward_step_strict` 的 I-JEPA 流水线 | Assran et al. (2023) |
//! | [`video`] | [`VitVideoEncoder`](video::VitVideoEncoder), [`VJepa`](video::VJepa) — 带 3D tubelet + 3D RoPE 的 V-JEPA | Bardes et al. (2024) |
//! | [`slot_attention`] | [`SlotAttention`](slot_attention::SlotAttention), [`SlotEncoder`](slot_attention::SlotEncoder) — 用于 C-JEPA 的以对象为中心编码 | Locatello (2020), Nam (2025) |
//!
//! ## 快速开始
//!
//! ```rust
//! use jepa_vision::vit::VitConfig;
//! use jepa_core::Encoder;
//! use burn_ndarray::NdArray;
//!
//! type B = NdArray<f32>;
//! let device = burn_ndarray::NdArrayDevice::Cpu;
//!
//! // Tiny ViT for tests; use VitConfig::vit_base_patch16() for real workloads
//! let encoder = VitConfig::tiny_test().init::<B>(&device);
//! assert_eq!(encoder.embed_dim(), 32);
//! ```

pub mod image;
pub mod patch;
pub mod rope;
pub mod slot_attention;
pub(crate) mod token_ops;
pub mod video;
pub mod vit;
