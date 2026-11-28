//! 用于 JEPA 训练保存/恢复的检查点（checkpoint）元数据。
//!
//! [`CheckpointMeta`] 记录检查点保存时刻的训练状态（步、学习率、EMA 动量、损失），
//! 该状态可通过 `serde` 序列化，以便与模型权重一同存储
//! （例如 `.safetensors` 旁边的 `.json` 附属文件）。

use serde::{Deserialize, Serialize};

/// 与检查点一同存储的元数据。
///
/// 该结构记录检查点保存时刻的训练状态，
/// 使训练能够从上次中断处精确恢复。
///
/// # 示例
///
/// ```
/// use jepa_train::CheckpointMeta;
///
/// let mut meta = CheckpointMeta::new(10000);
/// assert!(!meta.is_complete());
/// assert!((meta.progress() - 0.0).abs() < 1e-10);
///
/// meta.step = 5000;
/// assert!((meta.progress() - 0.5).abs() < 1e-10);
///
/// meta.step = 10000;
/// assert!(meta.is_complete());
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointMeta {
    /// 保存该检查点时的训练步数。
    pub step: usize,
    /// 检查点时刻的当前学习率。
    pub learning_rate: f64,
    /// 检查点时刻的当前 EMA 动量。
    pub ema_momentum: f64,
    /// 配置的总训练步数。
    pub total_steps: usize,
    /// 检查点时刻的总损失（用于日志记录）。
    pub last_loss: Option<f64>,
}

impl CheckpointMeta {
    /// 为新的训练运行创建元数据（步数 0）。
    pub fn new(total_steps: usize) -> Self {
        Self {
            step: 0,
            learning_rate: 0.0,
            ema_momentum: 0.996,
            total_steps,
            last_loss: None,
        }
    }

    /// 训练是否已完成。
    pub fn is_complete(&self) -> bool {
        self.step >= self.total_steps
    }

    /// 训练进度，以 `[0.0, 1.0]` 区间内的比例表示。
    pub fn progress(&self) -> f64 {
        if self.total_steps == 0 {
            1.0
        } else {
            self.step as f64 / self.total_steps as f64
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_checkpoint_meta_new() {
        let meta = CheckpointMeta::new(10000);
        assert_eq!(meta.step, 0);
        assert_eq!(meta.total_steps, 10000);
        assert!(!meta.is_complete());
    }

    #[test]
    fn test_checkpoint_meta_progress() {
        let mut meta = CheckpointMeta::new(100);
        assert!((meta.progress() - 0.0).abs() < 1e-10);

        meta.step = 50;
        assert!((meta.progress() - 0.5).abs() < 1e-10);

        meta.step = 100;
        assert!((meta.progress() - 1.0).abs() < 1e-10);
        assert!(meta.is_complete());
    }

    #[test]
    fn test_checkpoint_meta_serialization() {
        let meta = CheckpointMeta {
            step: 5000,
            learning_rate: 1e-4,
            ema_momentum: 0.998,
            total_steps: 10000,
            last_loss: Some(0.42),
        };

        let json = serde_json::to_string(&meta).unwrap();
        let deserialized: CheckpointMeta = serde_json::from_str(&json).unwrap();

        assert_eq!(deserialized.step, 5000);
        assert!((deserialized.learning_rate - 1e-4).abs() < 1e-10);
        assert_eq!(deserialized.last_loss, Some(0.42));
    }
}
