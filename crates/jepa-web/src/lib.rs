#![recursion_limit = "256"]
//! # jepa-web
//!
//! jepa-rs 的浏览器演示。
//!
//! 提供在浏览器内进行的 JEPA 训练与推理体验。当前导出的 WASM API
//! 运行在确定性的 `burn-ndarray` CPU 后端上，因此演示在测试与本地浏览器
//! 运行中都能稳定工作。`burn-wgpu` 集成在 crate 中仍以脚手架形式保留，
//! 待该路径通过端到端验证后，可用于未来的运行时选择。
//!
//! ## 架构
//!
//! - [`backend`]：后端类型别名（`Autodiff<Wgpu>`、`Autodiff<NdArray>`）
//! - [`state`]：训练会话状态管理
//! - [`training`]：由 JS 调用的单步训练循环
//! - [`inference`]：编码器前向传播与嵌入可视化
//!
//! ## 入口点
//!
//! 本模块中的 `#[wasm_bindgen]` 函数即可由 JS 调用的 API：
//!
//! | 函数 | 用途 |
//! |----------|---------|
//! | `init_demo` | 设置 panic hook 与控制台日志 |
//! | `create_training_session` | 根据配置初始化模型与优化器 |
//! | `training_step` | 运行一个梯度步，以 JSON 返回指标 |
//! | `run_inference_on_pattern` | 对具名演示图案运行编码器 |
//! | `run_inference_on_data` | 对用户提供的像素数据运行编码器 |
//! | `get_model_info` | 返回模型架构摘要 |

pub mod backend;
pub mod inference;
pub mod state;
pub mod training;

use std::cell::RefCell;

use wasm_bindgen::prelude::*;

use crate::backend::{CpuBackend, CPU_DEVICE};
use crate::state::{TrainingConfig, TrainingState};

thread_local! {
    /// 保存在线程局部 `RefCell` 中的全局训练状态。
    ///
    /// WASM 是单线程的，因此 `thread_local!` + `RefCell` 是安全的，
    /// 并可避免 `static mut` 上触发的 `static_mut_refs` 代码检查。
    static TRAINING_STATE: RefCell<Option<TrainingState>> = const { RefCell::new(None) };
}

/// 辅助函数：以训练状态的可变引用运行一个可能失败的闭包。
fn with_state_mut_result<T>(
    f: impl FnOnce(&mut TrainingState) -> Result<T, String>,
) -> Result<T, String> {
    TRAINING_STATE.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let state = borrow.as_mut().ok_or_else(|| {
            "no training session - call create_training_session first".to_string()
        })?;
        f(state)
    })
}

/// 辅助函数：以训练状态的共享引用运行一个闭包。
fn with_state<T>(f: impl FnOnce(&TrainingState) -> T) -> Result<T, String> {
    TRAINING_STATE.with(|cell| {
        let borrow = cell.borrow();
        let state = borrow.as_ref().ok_or_else(|| {
            "no training session — call create_training_session first".to_string()
        })?;
        Ok(f(state))
    })
}

/// 初始化演示运行时。
///
/// 设置 panic hook，以便在浏览器控制台中显示更清晰的错误信息。
/// 请在任何其他函数之前调用一次。
#[wasm_bindgen]
pub fn init_demo() {
    console_error_panic_hook::set_once();
    web_sys::console::log_1(&"[jepa-web] Demo initialized".into());
}

/// 使用给定配置创建新的训练会话。
///
/// 接受 JSON 序列化的 `TrainingConfig`，返回已初始化模型的 JSON 摘要。
///
/// # 错误
///
/// 若配置 JSON 无效，则返回错误字符串。
#[wasm_bindgen]
pub fn create_training_session(config_json: &str) -> Result<String, String> {
    let config: TrainingConfig =
        serde_json::from_str(config_json).map_err(|e| format!("invalid config: {e}"))?;

    let training_state =
        state::try_init_training_state(config, &CPU_DEVICE).map_err(|e| e.to_string())?;
    let info = model_info_from_state(&training_state);

    TRAINING_STATE.with(|cell| {
        *cell.borrow_mut() = Some(training_state);
    });

    serde_json::to_string(&info).map_err(|e| format!("serialization error: {e}"))
}

/// 执行单次训练步。
///
/// 返回 JSON 序列化的 `StepMetrics`，包含损失值与调度信息。
///
/// # 错误
///
/// 若尚未创建训练会话，则返回错误。
#[wasm_bindgen]
pub fn training_step() -> Result<String, String> {
    let metrics = with_state_mut_result(|state| {
        if state.current_step >= state.config.total_steps {
            return Err(format!(
                "training already completed at step {} of {}",
                state.current_step, state.config.total_steps
            ));
        }

        Ok(training::train_step(state))
    })?;
    serde_json::to_string(&metrics).map_err(|e| format!("serialization error: {e}"))
}

/// 对具名演示图案运行推理。
///
/// 可用的图案名称："gradient"、"checkerboard"、"rings"、"noise"。
///
/// 返回 JSON 序列化的 `InferenceResult`，包含嵌入统计信息
/// 与逐图块范数。
///
/// # 错误
///
/// 若图案名称未知或不存在会话，则返回错误。
#[wasm_bindgen]
pub fn run_inference_on_pattern(pattern_name: &str) -> Result<String, String> {
    with_state(|state| {
        let patterns = inference::demo_patterns::<CpuBackend>(&state.vit_config, &CPU_DEVICE);

        let (_name, input) = patterns
            .into_iter()
            .find(|(name, _)| *name == pattern_name)
            .ok_or_else(|| {
                format!(
                    "unknown pattern '{pattern_name}'; available: gradient, checkerboard, rings, noise"
                )
            })?;

        let result =
            inference::run_inference(&state.model.context_encoder, &input, &state.vit_config);

        serde_json::to_string(&result).map_err(|e| format!("serialization error: {e}"))
    })?
}

/// 对用户提供的像素数据运行推理。
///
/// 接受按 CHW 顺序排列的扁平 `Vec<f32>` 原始像素数据，
/// 以及通道数、高度与宽度。
///
/// # 错误
///
/// 若维度不匹配或不存在会话，则返回错误。
#[wasm_bindgen]
pub fn run_inference_on_data(
    pixel_data: &[f32],
    channels: usize,
    height: usize,
    width: usize,
) -> Result<String, String> {
    let expected_len = channels * height * width;
    if pixel_data.len() != expected_len {
        return Err(format!(
            "pixel data length {} does not match {}x{}x{} = {}",
            pixel_data.len(),
            channels,
            height,
            width,
            expected_len,
        ));
    }

    let pixel_vec = pixel_data.to_vec();

    with_state(|state| {
        validate_inference_shape(state, channels, height, width)?;

        let input = burn::tensor::Tensor::<CpuBackend, 4>::from_floats(
            burn::tensor::TensorData::new(pixel_vec, [1, channels, height, width]),
            &CPU_DEVICE,
        );

        let result =
            inference::run_inference(&state.model.context_encoder, &input, &state.vit_config);

        serde_json::to_string(&result).map_err(|e| format!("serialization error: {e}"))
    })?
}

/// 获取当前模型架构的信息。
///
/// # 错误
///
/// 若不存在训练会话，则返回错误。
#[wasm_bindgen]
pub fn get_model_info() -> Result<String, String> {
    with_state(|state| {
        let info = model_info_from_state(state);
        serde_json::to_string(&info).map_err(|e| format!("serialization error: {e}"))
    })?
}

/// 获取当前训练步编号。
///
/// 若不存在训练会话，则返回 0。
#[wasm_bindgen]
pub fn get_current_step() -> usize {
    TRAINING_STATE.with(|cell| cell.borrow().as_ref().map(|s| s.current_step).unwrap_or(0))
}

/// 使用全新的模型将训练会话重置到步 0。
///
/// 保留现有配置。
///
/// # 错误
///
/// 若不存在训练会话，则返回错误。
#[wasm_bindgen]
pub fn reset_training() -> Result<String, String> {
    let config = with_state(|state| state.config.clone())?;
    let config_json =
        serde_json::to_string(&config).map_err(|e| format!("serialization error: {e}"))?;
    create_training_session(&config_json)
}

// --- 内部辅助函数 ---

#[derive(serde::Serialize)]
struct ModelInfo {
    preset: String,
    embed_dim: usize,
    num_layers: usize,
    num_heads: usize,
    patch_size: (usize, usize),
    image_size: (usize, usize),
    num_patches: usize,
    in_channels: usize,
    total_steps: usize,
    current_step: usize,
}

fn model_info_from_state(state: &TrainingState) -> ModelInfo {
    let vit = &state.vit_config;
    let (ph, pw) = vit.patch_size;
    ModelInfo {
        preset: "tiny_test".to_string(),
        embed_dim: vit.embed_dim,
        num_layers: vit.num_layers,
        num_heads: vit.num_heads,
        patch_size: vit.patch_size,
        image_size: (vit.image_height, vit.image_width),
        num_patches: (vit.image_height / ph) * (vit.image_width / pw),
        in_channels: vit.in_channels,
        total_steps: state.config.total_steps,
        current_step: state.current_step,
    }
}

fn validate_inference_shape(
    state: &TrainingState,
    channels: usize,
    height: usize,
    width: usize,
) -> Result<(), String> {
    let vit = &state.vit_config;
    if channels != vit.in_channels || height != vit.image_height || width != vit.image_width {
        return Err(format!(
            "input shape [{channels}, {height}, {width}] does not match model expectation [{}, {}, {}]",
            vit.in_channels, vit.image_height, vit.image_width
        ));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::StepMetrics;

    #[test]
    fn test_create_training_session_with_default_config() {
        let config = TrainingConfig::default();
        let config_json = serde_json::to_string(&config).unwrap();
        let result = create_training_session(&config_json);
        assert!(result.is_ok(), "session creation failed: {:?}", result);
    }

    #[test]
    fn test_training_step_returns_metrics() {
        let config = TrainingConfig {
            total_steps: 5,
            warmup_steps: 1,
            batch_size: 1,
            ..TrainingConfig::default()
        };
        let config_json = serde_json::to_string(&config).unwrap();
        create_training_session(&config_json).unwrap();

        let result = training_step();
        assert!(result.is_ok(), "training step failed: {:?}", result);

        let metrics: StepMetrics = serde_json::from_str(&result.unwrap()).unwrap();
        assert_eq!(metrics.step, 0);
        assert!(metrics.total_loss.is_finite());
    }

    #[test]
    fn test_create_training_session_rejects_invalid_config() {
        let config = TrainingConfig {
            total_steps: 4,
            warmup_steps: 5,
            ..TrainingConfig::default()
        };
        let config_json = serde_json::to_string(&config).unwrap();
        let result = create_training_session(&config_json);
        assert!(result.is_err());
    }

    #[test]
    fn test_inference_on_pattern() {
        let config = TrainingConfig::default();
        let config_json = serde_json::to_string(&config).unwrap();
        create_training_session(&config_json).unwrap();

        for pattern in &["gradient", "checkerboard", "rings", "noise"] {
            let result = run_inference_on_pattern(pattern);
            assert!(
                result.is_ok(),
                "inference on '{pattern}' failed: {:?}",
                result
            );
        }
    }

    #[test]
    fn test_inference_on_unknown_pattern_errors() {
        let config = TrainingConfig::default();
        let config_json = serde_json::to_string(&config).unwrap();
        create_training_session(&config_json).unwrap();

        let result = run_inference_on_pattern("nonexistent");
        assert!(result.is_err());
    }

    #[test]
    fn test_get_model_info() {
        let config = TrainingConfig::default();
        let config_json = serde_json::to_string(&config).unwrap();
        create_training_session(&config_json).unwrap();

        let result = get_model_info();
        assert!(result.is_ok());

        let info: serde_json::Value = serde_json::from_str(&result.unwrap()).unwrap();
        assert_eq!(info["preset"], "tiny_test");
        assert_eq!(info["embed_dim"], 32);
    }

    #[test]
    fn test_multiple_training_steps_produce_finite_loss() {
        let config = TrainingConfig {
            total_steps: 10,
            warmup_steps: 2,
            batch_size: 1,
            learning_rate: 1e-3,
            ..TrainingConfig::default()
        };
        let config_json = serde_json::to_string(&config).unwrap();
        create_training_session(&config_json).unwrap();

        let mut losses = Vec::new();
        for _ in 0..10 {
            let result = training_step().unwrap();
            let metrics: StepMetrics = serde_json::from_str(&result).unwrap();
            losses.push(metrics.total_loss);
        }

        for (i, loss) in losses.iter().enumerate() {
            assert!(loss.is_finite(), "loss at step {i} is not finite: {loss}");
        }
    }

    #[test]
    fn test_training_step_rejects_after_total_steps() {
        let config = TrainingConfig {
            total_steps: 1,
            warmup_steps: 0,
            batch_size: 1,
            ..TrainingConfig::default()
        };
        let config_json = serde_json::to_string(&config).unwrap();
        create_training_session(&config_json).unwrap();

        training_step().unwrap();
        let result = training_step();
        assert!(result.is_err());
    }

    #[test]
    fn test_reset_training() {
        let config = TrainingConfig {
            total_steps: 5,
            warmup_steps: 1,
            batch_size: 1,
            ..TrainingConfig::default()
        };
        let config_json = serde_json::to_string(&config).unwrap();
        create_training_session(&config_json).unwrap();

        training_step().unwrap();
        training_step().unwrap();
        assert_eq!(get_current_step(), 2);

        reset_training().unwrap();
        assert_eq!(get_current_step(), 0);
    }

    #[test]
    fn test_run_inference_on_data() {
        let config = TrainingConfig::default();
        let config_json = serde_json::to_string(&config).unwrap();
        create_training_session(&config_json).unwrap();

        let pixels = vec![0.5f32; 64]; // 1 个通道 * 8 * 8
        let result = run_inference_on_data(&pixels, 1, 8, 8);
        assert!(result.is_ok(), "inference on data failed: {:?}", result);
    }

    #[test]
    fn test_run_inference_on_data_wrong_size_errors() {
        let config = TrainingConfig::default();
        let config_json = serde_json::to_string(&config).unwrap();
        create_training_session(&config_json).unwrap();

        let pixels = vec![0.5f32; 10];
        let result = run_inference_on_data(&pixels, 1, 8, 8);
        assert!(result.is_err());
    }

    #[test]
    fn test_run_inference_on_data_wrong_dimensions_errors() {
        let config = TrainingConfig::default();
        let config_json = serde_json::to_string(&config).unwrap();
        create_training_session(&config_json).unwrap();

        let pixels = vec![0.5f32; 16];
        let result = run_inference_on_data(&pixels, 1, 4, 4);
        assert!(result.is_err());
    }
}
