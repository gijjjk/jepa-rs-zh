//! 浏览器演示共享的模型与训练状态。
//!
//! 在一个可创建一次、并在 JavaScript 驱动的各训练步之间修改的结构中，
//! 保存 I-JEPA 模型、优化器、调度器与训练指标。

use std::fmt;

use burn::optim::AdamWConfig;
use serde::{Deserialize, Serialize};

use jepa_core::ema::Ema;
use jepa_core::masking::BlockMasking;
use jepa_core::types::InputShape;
use jepa_train::schedule::WarmupCosineSchedule;
use jepa_vision::image::{IJepa, IJepaConfig, TransformerPredictorConfig};
use jepa_vision::vit::VitConfig;

use crate::backend::CpuBackend;

/// Web 演示中使用的具体优化器类型。
pub type WebOptimizer =
    burn::optim::adaptor::OptimizerAdaptor<burn::optim::AdamW, IJepa<CpuBackend>, CpuBackend>;

/// 由 JavaScript 发送以初始化训练会话的配置。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingConfig {
    /// 峰值学习率。
    pub learning_rate: f64,
    /// 每个训练步的批大小。
    pub batch_size: usize,
    /// 训练总步数。
    pub total_steps: usize,
    /// 预热步数。
    pub warmup_steps: usize,
    /// 基础 EMA 动量。
    pub ema_momentum: f64,
    /// 正则化权重。
    pub reg_weight: f64,
}

/// 浏览器训练会话配置的校验错误。
#[derive(Debug, Clone, PartialEq)]
pub enum TrainingConfigError {
    NonFiniteLearningRate(f64),
    NonPositiveLearningRate(f64),
    ZeroBatchSize,
    ZeroTotalSteps,
    WarmupExceedsTotal {
        warmup_steps: usize,
        total_steps: usize,
    },
    NonFiniteEmaMomentum(f64),
    InvalidEmaMomentum(f64),
    NonFiniteRegularizationWeight(f64),
    NegativeRegularizationWeight(f64),
}

impl fmt::Display for TrainingConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteLearningRate(value) => {
                write!(f, "learning_rate must be finite, got {value}")
            }
            Self::NonPositiveLearningRate(value) => {
                write!(f, "learning_rate must be > 0, got {value}")
            }
            Self::ZeroBatchSize => write!(f, "batch_size must be > 0"),
            Self::ZeroTotalSteps => write!(f, "total_steps must be > 0"),
            Self::WarmupExceedsTotal {
                warmup_steps,
                total_steps,
            } => write!(
                f,
                "warmup_steps ({warmup_steps}) must be <= total_steps ({total_steps})"
            ),
            Self::NonFiniteEmaMomentum(value) => {
                write!(f, "ema_momentum must be finite, got {value}")
            }
            Self::InvalidEmaMomentum(value) => {
                write!(
                    f,
                    "ema_momentum must be between 0.0 and 1.0 inclusive, got {value}"
                )
            }
            Self::NonFiniteRegularizationWeight(value) => {
                write!(f, "reg_weight must be finite, got {value}")
            }
            Self::NegativeRegularizationWeight(value) => {
                write!(f, "reg_weight must be >= 0, got {value}")
            }
        }
    }
}

impl std::error::Error for TrainingConfigError {}

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            learning_rate: 1e-3,
            batch_size: 2,
            total_steps: 200,
            warmup_steps: 20,
            ema_momentum: 0.996,
            reg_weight: 1.0,
        }
    }
}

impl TrainingConfig {
    /// 在构建模型状态之前校验浏览器可见的配置。
    pub fn validate(&self) -> Result<(), TrainingConfigError> {
        if !self.learning_rate.is_finite() {
            return Err(TrainingConfigError::NonFiniteLearningRate(
                self.learning_rate,
            ));
        }
        if self.learning_rate <= 0.0 {
            return Err(TrainingConfigError::NonPositiveLearningRate(
                self.learning_rate,
            ));
        }
        if self.batch_size == 0 {
            return Err(TrainingConfigError::ZeroBatchSize);
        }
        if self.total_steps == 0 {
            return Err(TrainingConfigError::ZeroTotalSteps);
        }
        if self.warmup_steps > self.total_steps {
            return Err(TrainingConfigError::WarmupExceedsTotal {
                warmup_steps: self.warmup_steps,
                total_steps: self.total_steps,
            });
        }
        if !self.ema_momentum.is_finite() {
            return Err(TrainingConfigError::NonFiniteEmaMomentum(self.ema_momentum));
        }
        if !(0.0..=1.0).contains(&self.ema_momentum) {
            return Err(TrainingConfigError::InvalidEmaMomentum(self.ema_momentum));
        }
        if !self.reg_weight.is_finite() {
            return Err(TrainingConfigError::NonFiniteRegularizationWeight(
                self.reg_weight,
            ));
        }
        if self.reg_weight < 0.0 {
            return Err(TrainingConfigError::NegativeRegularizationWeight(
                self.reg_weight,
            ));
        }

        Ok(())
    }
}

/// 每个训练步之后返回给 JavaScript 的指标。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepMetrics {
    /// 当前步编号。
    pub step: usize,
    /// 预测能量损失。
    pub energy: f64,
    /// 正则化损失。
    pub regularization: f64,
    /// 总损失（能量 + reg_weight * 正则化）。
    pub total_loss: f64,
    /// 本步使用的学习率。
    pub learning_rate: f64,
    /// 本步的 EMA 动量。
    pub ema_momentum: f64,
}

/// 在 JavaScript 驱动的各步之间持续保留的训练状态。
pub struct TrainingState {
    /// I-JEPA 模型（上下文编码器、目标编码器、预测器）。
    pub model: IJepa<CpuBackend>,
    /// AdamW 优化器。
    pub optimizer: WebOptimizer,
    /// 学习率调度。
    pub lr_schedule: WarmupCosineSchedule,
    /// 目标编码器的 EMA 更新器。
    pub ema: Ema,
    /// 块掩码策略。
    pub masking: BlockMasking,
    /// 用于掩码生成的图块网格形状。
    pub input_shape: InputShape,
    /// ViT 配置（合成数据生成所需）。
    pub vit_config: VitConfig,
    /// 当前训练步。
    pub current_step: usize,
    /// 训练配置。
    pub config: TrainingConfig,
    /// 确定性的随机数生成器（RNG）。
    pub rng: rand_chacha::ChaCha8Rng,
}

/// 为微型测试预设创建 `VitConfig`（用于浏览器训练）。
pub fn tiny_vit_config() -> VitConfig {
    VitConfig::tiny_test()
}

/// 根据已校验的配置构建 I-JEPA 模型及全部训练状态。
pub fn try_init_training_state(
    config: TrainingConfig,
    device: &burn_ndarray::NdArrayDevice,
) -> Result<TrainingState, TrainingConfigError> {
    config.validate()?;
    Ok(init_training_state(config, device))
}

/// 根据配置构建 I-JEPA 模型及全部训练状态。
pub fn init_training_state(
    config: TrainingConfig,
    device: &burn_ndarray::NdArrayDevice,
) -> TrainingState {
    use burn::module::Module;
    use rand::SeedableRng;

    let vit_config = tiny_vit_config();
    let embed_dim = vit_config.embed_dim;
    let (patch_h, patch_w) = vit_config.patch_size;
    let grid_h = vit_config.image_height / patch_h;
    let grid_w = vit_config.image_width / patch_w;

    let predictor_config = TransformerPredictorConfig {
        encoder_embed_dim: embed_dim,
        predictor_embed_dim: embed_dim / 2,
        num_layers: 1,
        num_heads: 2,
        max_target_len: grid_h * grid_w,
    };

    let ijepa_config = IJepaConfig {
        encoder: vit_config.clone(),
        predictor: predictor_config,
    };

    let mut model: IJepa<CpuBackend> = ijepa_config.init(device);
    model.target_encoder = model.target_encoder.no_grad();

    let optimizer = AdamWConfig::new().init::<CpuBackend, IJepa<CpuBackend>>();
    let lr_schedule = WarmupCosineSchedule::new(
        config.learning_rate,
        config.warmup_steps,
        config.total_steps,
    );
    let ema = Ema::with_cosine_schedule(config.ema_momentum, config.total_steps);

    let masking = BlockMasking {
        num_targets: 4,
        target_scale: (0.15, 0.2),
        target_aspect_ratio: (0.75, 1.5),
    };

    let input_shape = InputShape::Image {
        height: grid_h,
        width: grid_w,
    };

    let rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);

    TrainingState {
        model,
        optimizer,
        lr_schedule,
        ema,
        masking,
        input_shape,
        vit_config,
        current_step: 0,
        config,
        rng,
    }
}
