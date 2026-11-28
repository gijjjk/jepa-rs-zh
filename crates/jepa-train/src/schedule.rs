//! 用于 JEPA 训练的学习率调度。
//!
//! ```text
//!      peak_lr ─────╮
//!                    ╲  cosine decay
//!  start_lr ╱         ╲
//!          │           ╲
//!   end_lr │            ╲───
//!          ├──────┼──────────┤
//!          0   warmup     total
//! ```
//!
//! | 调度方式 | 行为 |
//! |----------|-----------|
//! | [`WarmupCosineSchedule`] | 线性预热 → 余弦衰减（I-JEPA、V-JEPA 默认） |
//! | [`ConstantSchedule`] | 固定学习率（测试 / 微调） |

/// 学习率调度。
///
/// 返回给定训练步的学习率。
pub trait LrSchedule {
    /// 获取给定步处的学习率。
    fn get_lr(&self, step: usize) -> f64;
}

/// 预热 + 余弦衰减学习率调度。
///
/// 这是 I-JEPA 与 V-JEPA 使用的标准调度：
/// 1. 在 `warmup_steps` 内从 `start_lr` 线性预热至 `peak_lr`
/// 2. 在剩余步内从 `peak_lr` 余弦衰减至 `end_lr`
///
/// ```text
///      peak_lr ─────╮
///                    ╲
///  start_lr ╱         ╲
///          │           ╲
///   end_lr │            ╲───
///          ├──────┼──────────┤
///          0   warmup     total
/// ```
///
/// # 示例
///
/// ```
/// use jepa_train::schedule::{WarmupCosineSchedule, LrSchedule};
///
/// let schedule = WarmupCosineSchedule::new(1e-3, 1000, 10000);
///
/// // LR starts near zero
/// assert!(schedule.get_lr(0) < 1e-6);
///
/// // LR reaches peak at end of warmup
/// assert!((schedule.get_lr(1000) - 1e-3).abs() < 1e-6);
///
/// // LR decays toward end_lr
/// assert!(schedule.get_lr(10000) < 1e-4);
/// ```
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct WarmupCosineSchedule {
    /// 起始学习率（步 0 时）。
    pub start_lr: f64,
    /// 峰值学习率（预热结束时）。
    pub peak_lr: f64,
    /// 最终学习率（训练结束时）。
    pub end_lr: f64,
    /// 预热步数。
    pub warmup_steps: usize,
    /// 训练总步数。
    pub total_steps: usize,
}

impl WarmupCosineSchedule {
    /// 创建典型的 JEPA 训练调度。
    ///
    /// 使用从 0 到峰值的预热，随后余弦衰减至接近零。
    pub fn new(peak_lr: f64, warmup_steps: usize, total_steps: usize) -> Self {
        Self {
            start_lr: 0.0,
            peak_lr,
            end_lr: 1e-6,
            warmup_steps,
            total_steps,
        }
    }
}

impl LrSchedule for WarmupCosineSchedule {
    fn get_lr(&self, step: usize) -> f64 {
        if step < self.warmup_steps {
            // 线性预热
            let progress = step as f64 / self.warmup_steps.max(1) as f64;
            self.start_lr + (self.peak_lr - self.start_lr) * progress
        } else {
            // 余弦衰减
            let decay_steps = self.total_steps.saturating_sub(self.warmup_steps);
            if decay_steps == 0 {
                return self.end_lr;
            }
            let progress = (step - self.warmup_steps) as f64 / decay_steps as f64;
            let progress = progress.min(1.0);
            self.end_lr
                + (self.peak_lr - self.end_lr) * (1.0 + (progress * std::f64::consts::PI).cos())
                    / 2.0
        }
    }
}

/// 恒定学习率（用于基线与测试）。
#[derive(Debug, Clone, Copy)]
pub struct ConstantSchedule {
    /// 恒定学习率的值。
    pub lr: f64,
}

impl LrSchedule for ConstantSchedule {
    fn get_lr(&self, _step: usize) -> f64 {
        self.lr
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn test_warmup_cosine_at_start() {
        let schedule = WarmupCosineSchedule::new(1e-3, 1000, 10000);
        let lr = schedule.get_lr(0);
        assert!(lr.abs() < 1e-10, "start lr should be ~0, got {lr}");
    }

    #[test]
    fn test_warmup_cosine_at_warmup_end() {
        let schedule = WarmupCosineSchedule::new(1e-3, 1000, 10000);
        let lr = schedule.get_lr(1000);
        assert!(
            (lr - 1e-3).abs() < 1e-6,
            "lr at warmup end should be peak, got {lr}"
        );
    }

    #[test]
    fn test_warmup_cosine_at_end() {
        let schedule = WarmupCosineSchedule::new(1e-3, 1000, 10000);
        let lr = schedule.get_lr(10000);
        assert!(
            (lr - 1e-6).abs() < 1e-8,
            "lr at end should be ~end_lr, got {lr}"
        );
    }

    #[test]
    fn test_warmup_linear_interpolation() {
        let schedule = WarmupCosineSchedule::new(1e-3, 1000, 10000);
        let lr = schedule.get_lr(500);
        let expected = 5e-4; // 峰值的一半
        assert!(
            (lr - expected).abs() < 1e-6,
            "lr at warmup midpoint should be ~{expected}, got {lr}"
        );
    }

    #[test]
    fn test_warmup_cosine_is_monotonic_during_warmup() {
        let schedule = WarmupCosineSchedule::new(1e-3, 100, 1000);
        let mut prev = schedule.get_lr(0);
        for step in 1..100 {
            let curr = schedule.get_lr(step);
            assert!(
                curr >= prev - 1e-12,
                "lr should increase during warmup: step {step}, {prev} -> {curr}"
            );
            prev = curr;
        }
    }

    #[test]
    fn test_warmup_cosine_is_monotonic_during_decay() {
        let schedule = WarmupCosineSchedule::new(1e-3, 100, 1000);
        let mut prev = schedule.get_lr(100);
        for step in 101..=1000 {
            let curr = schedule.get_lr(step);
            assert!(
                curr <= prev + 1e-12,
                "lr should decrease during decay: step {step}, {prev} -> {curr}"
            );
            prev = curr;
        }
    }

    #[test]
    fn test_constant_schedule() {
        let schedule = ConstantSchedule { lr: 0.01 };
        assert_eq!(schedule.get_lr(0), 0.01);
        assert_eq!(schedule.get_lr(1000), 0.01);
        assert_eq!(schedule.get_lr(999999), 0.01);
    }

    proptest! {
        #[test]
        fn prop_warmup_cosine_lr_always_non_negative(
            step in 0usize..20000,
            peak_lr in 1e-5f64..1e-2,
            warmup in 100usize..5000,
            total in 5000usize..20000,
        ) {
            let schedule = WarmupCosineSchedule::new(peak_lr, warmup.min(total), total);
            let lr = schedule.get_lr(step);
            prop_assert!(lr >= 0.0, "LR was negative: {lr} at step {step}");
            prop_assert!(lr.is_finite(), "LR was not finite at step {step}");
        }

        #[test]
        fn prop_warmup_cosine_lr_bounded_by_peak(
            step in 0usize..20000,
            peak_lr in 1e-5f64..1e-2,
        ) {
            let schedule = WarmupCosineSchedule::new(peak_lr, 1000, 10000);
            let lr = schedule.get_lr(step);
            prop_assert!(
                lr <= peak_lr + 1e-12,
                "LR {lr} exceeded peak {peak_lr} at step {step}"
            );
        }

        #[test]
        fn prop_warmup_is_monotonically_increasing(
            warmup_steps in 10usize..500,
        ) {
            let schedule = WarmupCosineSchedule::new(1e-3, warmup_steps, warmup_steps * 10);
            let mut prev = schedule.get_lr(0);
            for step in 1..warmup_steps {
                let curr = schedule.get_lr(step);
                prop_assert!(
                    curr >= prev - 1e-12,
                    "LR not monotonic during warmup at step {step}: {prev} -> {curr}"
                );
                prev = curr;
            }
        }
    }
}
