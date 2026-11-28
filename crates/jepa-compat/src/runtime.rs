//! JEPA 模型的 ONNX 运行时执行。
//!
//! 使用 [`tract-onnx`] 推理引擎提供模型加载和推理执行。本模块将导出的
//! ONNX 模型（来自 PyTorch 或其他框架）与 Rust 原生推理桥接起来。
//!
//! ## 工作流程
//!
//! 1. 将预训练 JEPA 模型导出为 ONNX（例如 `scripts/export_ijepa_onnx.py`）。
//! 2. 使用 [`OnnxSession::from_path`] 加载 ONNX 模型。
//! 3. 使用 [`OnnxSession::run_f32`] 或 [`OnnxSession::run_f32_multi`] 运行推理。
//!
//! 也可以通过 [`crate::onnx`] 中的 `inspect_model` 和 `validate_model`
//! 自由函数，在不运行模型的情况下检查模型。
//!
//! ## 示例
//!
//! ```no_run
//! use jepa_compat::runtime::OnnxSession;
//!
//! let session = OnnxSession::from_path("ijepa_vit_h14.onnx")?;
//! println!("Model: {:?}", session.info());
//!
//! let input = vec![0.0f32; 1 * 3 * 224 * 224];
//! let output = session.run_f32(&[1, 3, 224, 224], &input)?;
//! println!("Output shape: {:?}, values: {}", output.shape, output.data.len());
//! # Ok::<(), jepa_compat::runtime::RuntimeError>(())
//! ```
//!
//! [`tract-onnx`]: https://docs.rs/tract-onnx

use std::path::Path;
use std::sync::Arc;

use tract_onnx::prelude::*;

use crate::onnx::{OnnxDtype, OnnxModelInfo, OnnxTensorInfo};

/// ONNX 运行时操作产生的错误。
#[derive(Debug, thiserror::Error)]
pub enum RuntimeError {
    /// 无法读取或解析 ONNX 文件。
    #[error("failed to load ONNX model: {reason}")]
    LoadError { reason: String },
    /// 模型优化失败。
    #[error("failed to optimize model: {reason}")]
    OptimizationError { reason: String },
    /// 推理执行失败。
    #[error("inference failed: {reason}")]
    InferenceError { reason: String },
    /// 输入形状与模型期望的形状不匹配。
    #[error("input shape mismatch: expected {expected:?}, got {actual:?}")]
    InputShapeMismatch {
        expected: Vec<i64>,
        actual: Vec<usize>,
    },
}

/// ONNX 模型推理的输出。
#[derive(Debug, Clone)]
pub struct InferenceOutput {
    /// 以 f32 值表示的输出张量数据。
    pub data: Vec<f32>,
    /// 输出张量的形状。
    pub shape: Vec<usize>,
}

impl InferenceOutput {
    /// 元素总数。
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// 输出是否为空。
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// 将输出重塑为二维切片：`[tokens, embed_dim]`。
    ///
    /// 假定输出形状为 `[batch, tokens, embed_dim]`，且 batch=1。
    pub fn as_token_embeddings(&self) -> Option<(&[f32], usize, usize)> {
        if self.shape.len() == 3 && self.shape[0] == 1 {
            let tokens = self.shape[1];
            let embed_dim = self.shape[2];
            Some((&self.data, tokens, embed_dim))
        } else {
            None
        }
    }

    /// 获取三维输出的 batch、tokens 和 embed_dim 维度。
    ///
    /// 对于形状 `[batch, tokens, embed_dim]`，返回 `(batch, tokens, embed_dim)`。
    pub fn as_batched_embeddings(&self) -> Option<(usize, usize, usize)> {
        if self.shape.len() == 3 {
            Some((self.shape[0], self.shape[1], self.shape[2]))
        } else {
            None
        }
    }
}

/// 已加载 ONNX 会话的元数据。
#[derive(Debug, Clone)]
pub struct SessionInfo {
    /// ONNX 计算图中的模型名称。
    pub name: String,
    /// 创建 ONNX 模型的生成者。
    pub producer: String,
    /// ONNX opset 版本。
    pub opset_version: i64,
    /// 输入张量规格。
    pub inputs: Vec<OnnxTensorInfo>,
    /// 输出张量规格。
    pub outputs: Vec<OnnxTensorInfo>,
}

impl From<OnnxModelInfo> for SessionInfo {
    fn from(info: OnnxModelInfo) -> Self {
        Self {
            name: info.name,
            producer: info.producer,
            opset_version: info.opset_version,
            inputs: info.inputs,
            outputs: info.outputs,
        }
    }
}

/// 优化后的 tract 模型计划的类型别名。
type TypedPlan = tract_onnx::tract_core::plan::SimplePlan<TypedFact, Box<dyn TypedOp>>;

/// 可供推理的 ONNX 模型会话。
///
/// 封装 tract-onnx 优化后的模型计划。模型在构造时即被加载、验证并优化，
/// 从而使 [`run`](Self::run_f32) 更快。
#[derive(Clone)]
pub struct OnnxSession {
    plan: Arc<TypedPlan>,
    info: SessionInfo,
}

impl std::fmt::Debug for OnnxSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnnxSession")
            .field("info", &self.info)
            .finish_non_exhaustive()
    }
}

impl OnnxSession {
    /// 从文件路径加载 ONNX 模型。
    ///
    /// 模型会被解析、类型检查、优化，并编译为可运行的计划。必须在 ONNX
    /// 模型中完整指定输入形状（不允许动态维度）。
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self, RuntimeError> {
        let path = path.as_ref();
        let info = OnnxModelInfo::from_file(path).map_err(|e| RuntimeError::LoadError {
            reason: e.to_string(),
        })?;

        let model = tract_onnx::onnx()
            .model_for_path(path)
            .map_err(|e: TractError| RuntimeError::LoadError {
                reason: e.to_string(),
            })?
            .into_optimized()
            .map_err(|e: TractError| RuntimeError::OptimizationError {
                reason: e.to_string(),
            })?
            .into_runnable()
            .map_err(|e: TractError| RuntimeError::OptimizationError {
                reason: format!("failed to create runnable plan: {e}"),
            })?;

        Ok(Self {
            plan: model,
            info: info.into(),
        })
    }

    /// 从文件加载 ONNX 模型，并覆盖输入形状。
    ///
    /// 当 ONNX 模型包含需要为执行而固定的动态维度（例如可变批大小（batch size））时，
    /// 请使用此方法。
    pub fn from_path_with_input_shape(
        path: impl AsRef<Path>,
        input_shape: &[usize],
    ) -> Result<Self, RuntimeError> {
        let path = path.as_ref();
        let info = OnnxModelInfo::from_file(path).map_err(|e| RuntimeError::LoadError {
            reason: e.to_string(),
        })?;

        let shape_i64: Vec<i64> = input_shape.iter().map(|&d| d as i64).collect();
        let fact = InferenceFact::dt_shape(f32::datum_type(), &shape_i64);

        let model = tract_onnx::onnx()
            .model_for_path(path)
            .map_err(|e: TractError| RuntimeError::LoadError {
                reason: e.to_string(),
            })?
            .with_input_fact(0, fact)
            .map_err(|e: TractError| RuntimeError::LoadError {
                reason: format!("failed to set input shape: {e}"),
            })?
            .into_optimized()
            .map_err(|e: TractError| RuntimeError::OptimizationError {
                reason: e.to_string(),
            })?
            .into_runnable()
            .map_err(|e: TractError| RuntimeError::OptimizationError {
                reason: format!("failed to create runnable plan: {e}"),
            })?;

        Ok(Self {
            plan: model,
            info: info.into(),
        })
    }

    /// 获取已加载模型的元数据。
    pub fn info(&self) -> &SessionInfo {
        &self.info
    }

    /// 使用 f32 输入数据运行推理。
    ///
    /// # 参数
    /// * `input_shape` - 输入张量的形状（例如 `[1, 3, 224, 224]`）
    /// * `input_data` - 与输入形状匹配的扁平 f32 数据
    ///
    /// # 返回
    /// 模型的第一个输出张量。
    pub fn run_f32(
        &self,
        input_shape: &[usize],
        input_data: &[f32],
    ) -> Result<InferenceOutput, RuntimeError> {
        let expected_len: usize = input_shape.iter().product();
        if input_data.len() != expected_len {
            return Err(RuntimeError::InferenceError {
                reason: format!(
                    "input data length {} does not match shape {:?} (expected {})",
                    input_data.len(),
                    input_shape,
                    expected_len,
                ),
            });
        }

        let input_tensor = tract_ndarray::Array::from_shape_vec(
            tract_ndarray::IxDyn(input_shape),
            input_data.to_vec(),
        )
        .map_err(|e| RuntimeError::InferenceError {
            reason: format!("failed to create input tensor: {e}"),
        })?;

        let result = self
            .plan
            .run(tvec!(Tensor::from(input_tensor).into()))
            .map_err(|e: TractError| RuntimeError::InferenceError {
                reason: e.to_string(),
            })?;

        let output_arc = result.first().ok_or_else(|| RuntimeError::InferenceError {
            reason: "model produced no outputs".to_string(),
        })?;

        let output = output_arc.to_array_view::<f32>().map_err(|e: TractError| {
            RuntimeError::InferenceError {
                reason: format!("failed to read output as f32: {e}"),
            }
        })?;

        Ok(InferenceOutput {
            data: output.iter().copied().collect(),
            shape: output.shape().to_vec(),
        })
    }

    /// 使用多个 f32 输入运行推理。
    ///
    /// 用于接受多个输入张量的 ONNX 模型。
    /// `inputs` 中的每个条目是一个 `(shape, data)` 对。
    ///
    /// 返回第一个输出张量。
    pub fn run_f32_multi_input(
        &self,
        inputs: &[(&[usize], &[f32])],
    ) -> Result<InferenceOutput, RuntimeError> {
        let mut input_tvec = TVec::new();
        for (shape, data) in inputs {
            let expected_len: usize = shape.iter().product();
            if data.len() != expected_len {
                return Err(RuntimeError::InferenceError {
                    reason: format!(
                        "input data length {} does not match shape {:?} (expected {})",
                        data.len(),
                        shape,
                        expected_len,
                    ),
                });
            }
            let tensor =
                tract_ndarray::Array::from_shape_vec(tract_ndarray::IxDyn(shape), data.to_vec())
                    .map_err(|e| RuntimeError::InferenceError {
                        reason: format!("failed to create input tensor: {e}"),
                    })?;
            input_tvec.push(Tensor::from(tensor).into());
        }

        let result =
            self.plan
                .run(input_tvec)
                .map_err(|e: TractError| RuntimeError::InferenceError {
                    reason: e.to_string(),
                })?;

        let output_arc = result.first().ok_or_else(|| RuntimeError::InferenceError {
            reason: "model produced no outputs".to_string(),
        })?;

        let output = output_arc.to_array_view::<f32>().map_err(|e: TractError| {
            RuntimeError::InferenceError {
                reason: format!("failed to read output as f32: {e}"),
            }
        })?;

        Ok(InferenceOutput {
            data: output.iter().copied().collect(),
            shape: output.shape().to_vec(),
        })
    }

    /// 运行推理并返回所有输出张量。
    pub fn run_f32_multi(
        &self,
        input_shape: &[usize],
        input_data: &[f32],
    ) -> Result<Vec<InferenceOutput>, RuntimeError> {
        let expected_len: usize = input_shape.iter().product();
        if input_data.len() != expected_len {
            return Err(RuntimeError::InferenceError {
                reason: format!(
                    "input data length {} does not match shape {:?} (expected {})",
                    input_data.len(),
                    input_shape,
                    expected_len,
                ),
            });
        }

        let input_tensor = tract_ndarray::Array::from_shape_vec(
            tract_ndarray::IxDyn(input_shape),
            input_data.to_vec(),
        )
        .map_err(|e| RuntimeError::InferenceError {
            reason: format!("failed to create input tensor: {e}"),
        })?;

        let results = self
            .plan
            .run(tvec!(Tensor::from(input_tensor).into()))
            .map_err(|e: TractError| RuntimeError::InferenceError {
                reason: e.to_string(),
            })?;

        let mut outputs = Vec::with_capacity(results.len());
        for tvalue in results.iter() {
            let tensor: &Tensor = tvalue;
            let arr = tensor.to_array_view::<f32>().map_err(|e: TractError| {
                RuntimeError::InferenceError {
                    reason: format!("failed to read output as f32: {e}"),
                }
            })?;
            outputs.push(InferenceOutput {
                data: arr.iter().copied().collect(),
                shape: arr.shape().to_vec(),
            });
        }

        Ok(outputs)
    }
}

/// 实现 [`jepa_core::Encoder`] trait 的基于 ONNX 的编码器。
///
/// 封装 [`OnnxSession`]，通过导出的 ONNX 模型运行推理，并生成与 JEPA
/// 流水线兼容的 [`jepa_core::Representation`] 输出。
///
/// 编码器接受形状为 `[batch, channels, height, width]` 的 `Tensor<B, 4>`
/// 图像输入，并返回形状为 `[batch, tokens, embed_dim]` 的表示。
///
/// # 示例
///
/// ```no_run
/// use jepa_compat::runtime::OnnxEncoder;
/// use jepa_core::Encoder;
/// use burn::tensor::Tensor;
/// use burn_ndarray::NdArray;
///
/// type B = NdArray<f32>;
///
/// let encoder = OnnxEncoder::from_path("model.onnx")?;
/// let input: Tensor<B, 4> = Tensor::zeros(
///     [1, 3, 224, 224],
///     &burn_ndarray::NdArrayDevice::Cpu,
/// );
/// let repr = encoder.encode(&input);
/// println!("Output: [{}, {}, {}]", repr.batch_size(), repr.seq_len(), repr.embed_dim());
/// # Ok::<(), jepa_compat::runtime::RuntimeError>(())
/// ```
#[derive(Clone)]
pub struct OnnxEncoder {
    session: OnnxSession,
    embed_dim: usize,
}

impl std::fmt::Debug for OnnxEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnnxEncoder")
            .field("embed_dim", &self.embed_dim)
            .field("session", &self.session)
            .finish()
    }
}

impl OnnxEncoder {
    /// 从 ONNX 模型文件创建编码器。
    ///
    /// 模型必须具有形状为 `[batch, tokens, embed_dim]` 的单个输出。
    /// 嵌入维度从输出规格推断。
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self, RuntimeError> {
        let session = OnnxSession::from_path(&path)?;
        let embed_dim = Self::infer_embed_dim(&session)?;
        Ok(Self { session, embed_dim })
    }

    /// 从 ONNX 模型文件创建编码器，并覆盖输入形状。
    ///
    /// 当 ONNX 模型包含需要为执行而固定的动态维度时，请使用此方法。
    pub fn from_path_with_input_shape(
        path: impl AsRef<Path>,
        input_shape: &[usize],
    ) -> Result<Self, RuntimeError> {
        let session = OnnxSession::from_path_with_input_shape(&path, input_shape)?;
        let embed_dim = Self::infer_embed_dim(&session)?;
        Ok(Self { session, embed_dim })
    }

    /// 从现有的 [`OnnxSession`] 创建编码器。
    pub fn from_session(session: OnnxSession) -> Result<Self, RuntimeError> {
        let embed_dim = Self::infer_embed_dim(&session)?;
        Ok(Self { session, embed_dim })
    }

    /// 获取底层会话元数据。
    pub fn info(&self) -> &SessionInfo {
        self.session.info()
    }

    /// 获取输出嵌入维度。
    pub fn embed_dim(&self) -> usize {
        self.embed_dim
    }

    /// 对原始 f32 数据运行推理并返回 [`InferenceOutput`]。
    ///
    /// 这是面向不需要 burn `Encoder` trait 集成的调用者的底层方法。
    pub fn run_raw(
        &self,
        input_shape: &[usize],
        input_data: &[f32],
    ) -> Result<InferenceOutput, RuntimeError> {
        self.session.run_f32(input_shape, input_data)
    }

    fn infer_embed_dim(session: &OnnxSession) -> Result<usize, RuntimeError> {
        let info = session.info();
        let output = info
            .outputs
            .first()
            .ok_or_else(|| RuntimeError::LoadError {
                reason: "model has no outputs".to_string(),
            })?;

        // 对于三维输出 [batch, tokens, embed_dim]，取最后一维。
        // 对于二维输出 [batch, embed_dim]，取最后一维。
        let dim = output.shape.last().copied().unwrap_or(0);
        if dim <= 0 {
            return Err(RuntimeError::LoadError {
                reason: format!(
                    "cannot infer embedding dimension from output shape {:?}",
                    output.shape
                ),
            });
        }

        Ok(dim as usize)
    }
}

impl<B: burn::tensor::backend::Backend> jepa_core::Encoder<B> for OnnxEncoder {
    type Input = burn::tensor::Tensor<B, 4>;

    /// 通过 ONNX 模型编码一批图像。
    ///
    /// # Panics（恐慌）
    ///
    /// 本方法在以下情况下会恐慌：
    /// - 输入张量无法转换为 f32 数据（违反不变式：
    ///   burn 张量应始终可提取）。
    /// - ONNX 推理在运行时失败（例如模型与
    ///   输入形状不兼容）。可失败替代方案请使用 [`OnnxEncoder::run_raw`]。
    /// - ONNX 模型产生的输出秩不是 2 或 3。
    ///
    /// `Encoder` trait 不支持可失败编码，因此这些恐慌
    /// 在 trait 边界处不可避免。调用前请先校验输入。
    fn encode(&self, input: &burn::tensor::Tensor<B, 4>) -> jepa_core::Representation<B> {
        let dims = input.dims();
        let device = input.device();
        let batch = dims[0];

        // 不变式：burn 张量始终可提取为其元素类型。
        let input_data: Vec<f32> = input
            .clone()
            .reshape([dims.iter().product::<usize>()])
            .to_data()
            .to_vec()
            .expect("burn tensor extraction to f32 failed — this is a burn backend bug");

        // Tract 无法可靠支持动态批大小，因此我们
        // 以批大小 1 在循环中推理，并在 batch > 1 时拼接结果。
        if batch == 1 {
            let output = self
                .session
                .run_f32(&[dims[0], dims[1], dims[2], dims[3]], &input_data)
                .expect("ONNX inference failed — verify the model accepts the input shape");

            let out_shape = &output.shape;
            let tensor = burn::tensor::Tensor::<B, 1>::from_data(
                burn::tensor::TensorData::new(output.data, [out_shape.iter().product::<usize>()]),
                &device,
            );

            match out_shape.len() {
                3 => {
                    let tensor = tensor.reshape([out_shape[0], out_shape[1], out_shape[2]]);
                    jepa_core::Representation::new(tensor)
                }
                2 => {
                    // [batch, embed_dim] → [batch, 1, embed_dim]
                    let tensor = tensor.reshape([out_shape[0], 1, out_shape[1]]);
                    jepa_core::Representation::new(tensor)
                }
                rank => panic!(
                    "ONNX model output has rank {rank}, expected 2 ([batch, embed_dim]) \
                     or 3 ([batch, tokens, embed_dim])"
                ),
            }
        } else {
            // 逐个处理每个批次元素并拼接。
            let single_len: usize = dims[1] * dims[2] * dims[3];
            let mut all_data: Vec<f32> = Vec::new();
            let mut out_tokens = 0usize;

            for b in 0..batch {
                let start = b * single_len;
                let end = start + single_len;
                let single_input = &input_data[start..end];

                let output = self
                    .session
                    .run_f32(&[1, dims[1], dims[2], dims[3]], single_input)
                    .unwrap_or_else(|e| {
                        panic!("ONNX inference failed on batch element {b}/{batch}: {e}")
                    });

                if b == 0 {
                    out_tokens = if output.shape.len() == 3 {
                        output.shape[1]
                    } else {
                        1
                    };
                }

                all_data.extend_from_slice(&output.data);
            }

            let tensor = burn::tensor::Tensor::<B, 1>::from_data(
                burn::tensor::TensorData::new(all_data, [batch * out_tokens * self.embed_dim]),
                &device,
            );
            let tensor = tensor.reshape([batch, out_tokens, self.embed_dim]);
            jepa_core::Representation::new(tensor)
        }
    }

    fn embed_dim(&self) -> usize {
        self.embed_dim
    }
}

/// ONNX 模型的摘要，无需加载完整运行时。
///
/// 比 [`OnnxSession`] 更轻量 —— 仅解析模型元数据。
pub fn inspect_model(path: impl AsRef<Path>) -> Result<SessionInfo, RuntimeError> {
    let info = OnnxModelInfo::from_file(path).map_err(|e| RuntimeError::LoadError {
        reason: e.to_string(),
    })?;
    Ok(info.into())
}

/// 模型元数据的人类可读摘要。
pub fn format_model_summary(info: &SessionInfo) -> String {
    let mut s = String::new();
    s.push_str(&format!("Model: {}\n", info.name));
    s.push_str(&format!("Producer: {}\n", info.producer));
    s.push_str(&format!("Opset: {}\n", info.opset_version));

    s.push_str("Inputs:\n");
    for input in &info.inputs {
        s.push_str(&format!(
            "  {} {:?} ({:?})\n",
            input.name, input.shape, input.dtype
        ));
    }

    s.push_str("Outputs:\n");
    for output in &info.outputs {
        s.push_str(&format!(
            "  {} {:?} ({:?})\n",
            output.name, output.shape, output.dtype
        ));
    }

    if let Some(output) = info.outputs.first() {
        let embed_dim = output.shape.last().copied().unwrap_or(0);
        if embed_dim > 0 {
            s.push_str(&format!("Embedding dim: {}\n", embed_dim));
        }
    }

    s
}

/// 校验 ONNX 模型文件是否可加载并报告诊断信息。
pub fn validate_model(path: impl AsRef<Path>) -> Result<Vec<String>, RuntimeError> {
    let path = path.as_ref();
    let mut diagnostics = Vec::new();

    let info = OnnxModelInfo::from_file(path).map_err(|e| RuntimeError::LoadError {
        reason: e.to_string(),
    })?;

    diagnostics.push(format!("Graph name: {}", info.name));
    diagnostics.push(format!("Producer: {}", info.producer));
    diagnostics.push(format!("Opset version: {}", info.opset_version));

    for input in &info.inputs {
        let has_dynamic = input.shape.iter().any(|&d| d < 0);
        if has_dynamic {
            diagnostics.push(format!(
                "WARNING: input '{}' has dynamic dimensions {:?}",
                input.name, input.shape
            ));
        }
        if input.dtype == OnnxDtype::Unknown {
            diagnostics.push(format!("WARNING: input '{}' has unknown dtype", input.name));
        }
    }

    match tract_onnx::onnx().model_for_path(path) {
        Ok(model) => {
            diagnostics.push("Model parsed successfully by tract".to_string());
            match model.into_optimized() {
                Ok(_) => diagnostics.push("Model optimized successfully".to_string()),
                Err(e) => diagnostics.push(format!("WARNING: optimization failed: {e}")),
            }
        }
        Err(e) => diagnostics.push(format!("WARNING: tract could not parse model: {e}")),
    }

    Ok(diagnostics)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_inference_output_as_token_embeddings() {
        let output = InferenceOutput {
            data: vec![0.0; 196 * 768],
            shape: vec![1, 196, 768],
        };
        let (data, tokens, embed_dim) = output.as_token_embeddings().unwrap();
        assert_eq!(tokens, 196);
        assert_eq!(embed_dim, 768);
        assert_eq!(data.len(), 196 * 768);
    }

    #[test]
    fn test_inference_output_non_3d_returns_none() {
        let output = InferenceOutput {
            data: vec![0.0; 768],
            shape: vec![1, 768],
        };
        assert!(output.as_token_embeddings().is_none());
    }

    #[test]
    fn test_inference_output_batch_gt_1_returns_none() {
        let output = InferenceOutput {
            data: vec![0.0; 2 * 196 * 768],
            shape: vec![2, 196, 768],
        };
        assert!(output.as_token_embeddings().is_none());
    }

    #[test]
    fn test_session_info_from_model_info() {
        let model_info = OnnxModelInfo {
            name: "test".to_string(),
            producer: "pytorch".to_string(),
            opset_version: 17,
            inputs: vec![OnnxTensorInfo {
                name: "input".to_string(),
                shape: vec![1, 3, 224, 224],
                dtype: OnnxDtype::Float32,
            }],
            outputs: vec![OnnxTensorInfo {
                name: "output".to_string(),
                shape: vec![1, 196, 768],
                dtype: OnnxDtype::Float32,
            }],
        };
        let session_info: SessionInfo = model_info.into();
        assert_eq!(session_info.name, "test");
        assert_eq!(session_info.opset_version, 17);
    }

    #[test]
    fn test_format_model_summary() {
        let info = SessionInfo {
            name: "ijepa-vit-h14".to_string(),
            producer: "pytorch".to_string(),
            opset_version: 17,
            inputs: vec![OnnxTensorInfo {
                name: "pixel_values".to_string(),
                shape: vec![1, 3, 224, 224],
                dtype: OnnxDtype::Float32,
            }],
            outputs: vec![OnnxTensorInfo {
                name: "representations".to_string(),
                shape: vec![1, 256, 1280],
                dtype: OnnxDtype::Float32,
            }],
        };
        let summary = format_model_summary(&info);
        assert!(summary.contains("ijepa-vit-h14"));
        assert!(summary.contains("pytorch"));
        assert!(summary.contains("1280"));
    }

    #[test]
    fn test_inspect_missing_model() {
        let result = inspect_model("nonexistent.onnx");
        assert!(result.is_err());
    }

    #[test]
    fn test_inference_output_len() {
        let output = InferenceOutput {
            data: vec![1.0, 2.0, 3.0],
            shape: vec![3],
        };
        assert_eq!(output.len(), 3);
        assert!(!output.is_empty());
    }

    #[test]
    fn test_empty_inference_output() {
        let output = InferenceOutput {
            data: vec![],
            shape: vec![0],
        };
        assert!(output.is_empty());
        assert_eq!(output.len(), 0);
    }

    #[test]
    fn test_as_batched_embeddings_3d() {
        let output = InferenceOutput {
            data: vec![0.0; 2 * 196 * 768],
            shape: vec![2, 196, 768],
        };
        let (batch, tokens, embed_dim) = output.as_batched_embeddings().unwrap();
        assert_eq!(batch, 2);
        assert_eq!(tokens, 196);
        assert_eq!(embed_dim, 768);
    }

    #[test]
    fn test_as_batched_embeddings_non_3d_returns_none() {
        let output = InferenceOutput {
            data: vec![0.0; 768],
            shape: vec![1, 768],
        };
        assert!(output.as_batched_embeddings().is_none());
    }

    #[test]
    fn test_onnx_encoder_infer_embed_dim_from_session_info() {
        // 通过直接创建 SessionInfo 来验证 embed_dim 推断逻辑。
        let info = SessionInfo {
            name: "test".to_string(),
            producer: "test".to_string(),
            opset_version: 17,
            inputs: vec![OnnxTensorInfo {
                name: "input".to_string(),
                shape: vec![1, 3, 224, 224],
                dtype: OnnxDtype::Float32,
            }],
            outputs: vec![OnnxTensorInfo {
                name: "output".to_string(),
                shape: vec![1, 196, 768],
                dtype: OnnxDtype::Float32,
            }],
        };
        // 第一个输出的最后一维即 embed_dim。
        let embed_dim = info.outputs[0].shape.last().copied().unwrap_or(0);
        assert_eq!(embed_dim, 768);
    }

    #[test]
    fn test_onnx_encoder_from_missing_path() {
        let result = OnnxEncoder::from_path("nonexistent.onnx");
        assert!(result.is_err());
    }
}
