//! # jepa-compat
//!
//! 检查点（checkpoint）兼容性、模型注册表（model registry），以及 jepa-rs 的 ONNX 运行时。
//!
//! 本 crate（Rust 包）通过提供多种检查点加载路径和预训练模型注册表，
//! 将参考 Python 实现（I-JEPA、V-JEPA、V-JEPA 2）与 jepa-rs 桥接起来。
//!
//! ## 加载路径
//!
//! | 路径 | 格式 | 状态 |
//! |------|--------|--------|
//! | [`safetensors`] | `.safetensors` (F32 / F16 / BF16) | 可用 |
//! | [`onnx`] | ONNX 元数据 + 初始化器提取 | 可用 |
//! | [`runtime`] | 通过 tract 执行 ONNX 计算图 | 可用 |
//! | [`runtime::OnnxEncoder`] | 基于 ONNX 的 `Encoder<B>` trait 实现 | 可用 |
//! | [`keymap`] | PyTorch → burn 键重映射 | 可用 |
//! | [`registry`] | 预训练模型发现 | 可用 |
//!
//! ## 快速开始：ONNX 推理（inference，底层）
//!
//! ```no_run
//! use jepa_compat::runtime::OnnxSession;
//!
//! let session = OnnxSession::from_path("ijepa_encoder.onnx")?;
//! let input = vec![0.0f32; 1 * 3 * 224 * 224];
//! let output = session.run_f32(&[1, 3, 224, 224], &input)?;
//! println!("Output shape: {:?}", output.shape);
//! # Ok::<(), jepa_compat::runtime::RuntimeError>(())
//! ```
//!
//! ## 快速开始：ONNX 编码器（encoder，基于 trait）
//!
//! ```no_run
//! use jepa_compat::runtime::OnnxEncoder;
//! use jepa_core::Encoder;
//! use burn::tensor::Tensor;
//! use burn_ndarray::NdArray;
//!
//! type B = NdArray<f32>;
//!
//! let encoder = OnnxEncoder::from_path("ijepa_encoder.onnx")?;
//! let input: Tensor<B, 4> = Tensor::zeros(
//!     [1, 3, 224, 224],
//!     &burn_ndarray::NdArrayDevice::Cpu,
//! );
//! let repr = encoder.encode(&input);
//! println!("Tokens: {}, embed_dim: {}", repr.seq_len(), repr.embed_dim());
//! # Ok::<(), jepa_compat::runtime::RuntimeError>(())
//! ```
//!
//! ## 快速开始：预训练模型发现
//!
//! ```
//! use jepa_compat::registry::list_models;
//!
//! for model in list_models() {
//!     println!("{}: {} ({})", model.name, model.param_count_human(), model.architecture);
//! }
//! ```

pub mod keymap;
pub mod onnx;
pub mod registry;
pub mod runtime;
pub mod safetensors;
