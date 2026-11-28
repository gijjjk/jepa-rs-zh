//! 训练步类型、配置与指标。
//!
//! - [`TrainStepOutput`] —— 单步分解后的损失项。
//! - [`TrainConfig`] —— 经过校验的超参数（学习率、动量、批大小）。
//! - [`TrainMetrics`] —— 用于日志窗口的滑动平均值。

use burn::tensor::{backend::Backend, Tensor};

use jepa_core::types::Energy;

/// 单次训练步的输出。
///
/// 包含用于日志记录与监控的分解损失项。
#[derive(Debug, Clone)]
pub struct TrainStepOutput<B: Backend> {
    /// 预测能量（主损失信号）。形状：`[1]`
    pub energy: Energy<B>,
    /// 防止坍缩的正则化损失。形状：`[1]`
    pub regularization: Tensor<B, 1>,
    /// 总损失（能量 + 加权正则化）。形状：`[1]`
    pub total_loss: Tensor<B, 1>,
    /// 训练步编号。
    pub step: usize,
    /// 本步使用的学习率。
    pub learning_rate: f64,
    /// 本步使用的 EMA 动量。
    pub ema_momentum: f64,
}

/// JEPA 训练循环的配置。
///
/// # 示例
///
/// ```
/// use jepa_train::TrainConfig;
///
/// let config = TrainConfig::default();
/// assert!(config.validate().is_ok());
///
/// // Custom config
/// let config = TrainConfig {
///     total_steps: 50_000,
///     warmup_steps: 5_000,
///     peak_lr: 1e-3,
///     ..TrainConfig::default()
/// };
/// assert!(config.validate().is_ok());
/// ```
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct TrainConfig {
    /// 训练总步数。
    pub total_steps: usize,
    /// 学习率调度的预热步数。
    pub warmup_steps: usize,
    /// 峰值学习率。
    pub peak_lr: f64,
    /// 坍缩防止损失的权重。
    pub regularization_weight: f64,
    /// 基础 EMA 动量。
    pub ema_momentum: f64,
    /// 批大小。
    pub batch_size: usize,
    /// 每隔 N 步记录一次训练指标。
    pub log_interval: usize,
    /// 每隔 N 步保存一次检查点。
    pub checkpoint_interval: usize,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            total_steps: 100_000,
            warmup_steps: 10_000,
            peak_lr: 1.5e-4,
            regularization_weight: 1.0,
            ema_momentum: 0.996,
            batch_size: 256,
            log_interval: 100,
            checkpoint_interval: 5_000,
        }
    }
}

impl TrainConfig {
    /// 校验训练配置。
    pub fn validate(&self) -> Result<(), TrainConfigError> {
        if self.total_steps == 0 {
            return Err(TrainConfigError::ZeroTotalSteps);
        }
        if self.warmup_steps > self.total_steps {
            return Err(TrainConfigError::WarmupExceedsTotal {
                warmup: self.warmup_steps,
                total: self.total_steps,
            });
        }
        if self.peak_lr <= 0.0 {
            return Err(TrainConfigError::InvalidLr(self.peak_lr));
        }
        if !(0.0..=1.0).contains(&self.ema_momentum) {
            return Err(TrainConfigError::InvalidMomentum(self.ema_momentum));
        }
        if self.batch_size == 0 {
            return Err(TrainConfigError::ZeroBatchSize);
        }
        Ok(())
    }
}

/// 训练配置校验产生的错误。
#[derive(Debug, thiserror::Error)]
pub enum TrainConfigError {
    #[error("total_steps must be positive")]
    ZeroTotalSteps,
    #[error("warmup_steps ({warmup}) exceeds total_steps ({total})")]
    WarmupExceedsTotal { warmup: usize, total: usize },
    #[error("peak_lr must be positive, got {0}")]
    InvalidLr(f64),
    #[error("ema_momentum must be in [0.0, 1.0], got {0}")]
    InvalidMomentum(f64),
    #[error("batch_size must be positive")]
    ZeroBatchSize,
}

/// 在多个步上聚合的训练指标。
///
/// # 示例
///
/// ```
/// use jepa_train::TrainMetrics;
///
/// let mut metrics = TrainMetrics::default();
/// metrics.record(1.0, 0.5, 1.5);
/// metrics.record(2.0, 1.0, 3.0);
///
/// let (avg_energy, avg_reg, avg_total) = metrics.take_averages();
/// assert!((avg_energy - 1.5).abs() < 1e-10);
/// assert!((avg_total - 2.25).abs() < 1e-10);
/// ```
#[derive(Debug, Clone, Default)]
pub struct TrainMetrics {
    /// 能量值的累计和。
    pub energy_sum: f64,
    /// 正则化值的累计和。
    pub regularization_sum: f64,
    /// 总损失值的累计和。
    pub total_loss_sum: f64,
    /// 已聚合的步数。
    pub count: usize,
}

impl TrainMetrics {
    /// 记录一次训练步的指标。
    pub fn record(&mut self, energy: f64, regularization: f64, total_loss: f64) {
        self.energy_sum += energy;
        self.regularization_sum += regularization;
        self.total_loss_sum += total_loss;
        self.count += 1;
    }

    /// 获取平均指标并重置。
    pub fn take_averages(&mut self) -> (f64, f64, f64) {
        if self.count == 0 {
            return (0.0, 0.0, 0.0);
        }
        let n = self.count as f64;
        let avgs = (
            self.energy_sum / n,
            self.regularization_sum / n,
            self.total_loss_sum / n,
        );
        *self = Self::default();
        avgs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_config_is_valid() {
        assert!(TrainConfig::default().validate().is_ok());
    }

    #[test]
    fn test_zero_total_steps_rejected() {
        let config = TrainConfig {
            total_steps: 0,
            ..TrainConfig::default()
        };
        assert!(matches!(
            config.validate(),
            Err(TrainConfigError::ZeroTotalSteps)
        ));
    }

    #[test]
    fn test_warmup_exceeds_total_rejected() {
        let config = TrainConfig {
            warmup_steps: 200,
            total_steps: 100,
            ..TrainConfig::default()
        };
        assert!(matches!(
            config.validate(),
            Err(TrainConfigError::WarmupExceedsTotal { .. })
        ));
    }

    #[test]
    fn test_invalid_lr_rejected() {
        let config = TrainConfig {
            peak_lr: -1.0,
            ..TrainConfig::default()
        };
        assert!(matches!(
            config.validate(),
            Err(TrainConfigError::InvalidLr(_))
        ));
    }

    #[test]
    fn test_invalid_momentum_rejected() {
        let config = TrainConfig {
            ema_momentum: 1.5,
            ..TrainConfig::default()
        };
        assert!(matches!(
            config.validate(),
            Err(TrainConfigError::InvalidMomentum(_))
        ));
    }

    #[test]
    fn test_train_metrics() {
        let mut metrics = TrainMetrics::default();
        metrics.record(1.0, 0.5, 1.5);
        metrics.record(2.0, 1.0, 3.0);

        let (e, r, t) = metrics.take_averages();
        assert!((e - 1.5).abs() < 1e-10);
        assert!((r - 0.75).abs() < 1e-10);
        assert!((t - 2.25).abs() < 1e-10);

        // 调用 take_averages 之后，指标应被重置
        assert_eq!(metrics.count, 0);
    }

    #[test]
    fn test_train_metrics_empty() {
        let mut metrics = TrainMetrics::default();
        let (e, r, t) = metrics.take_averages();
        assert_eq!(e, 0.0);
        assert_eq!(r, 0.0);
        assert_eq!(t, 0.0);
    }

    #[test]
    fn test_config_serialization() {
        let config = TrainConfig::default();
        let json = serde_json::to_string(&config).unwrap();
        let deserialized: TrainConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(deserialized.total_steps, config.total_steps);
        assert_eq!(deserialized.batch_size, config.batch_size);
    }
}
