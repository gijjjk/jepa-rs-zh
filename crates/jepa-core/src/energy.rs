//! 用于度量表示相容性的能量函数。
//!
//! 在 JEPA 中，**能量函数（energy function）** `E` 是主要训练信号。它
//! 度量预测器输出 ŝ_y 与目标编码器输出 s_y 之间的距离。能量越低表示预测越好：
//!
//! ```text
//! E(s_x, s_y) = d(Predictor(s_x), s_y)
//! ```
//!
//! 距离函数 `d` 的选择决定了所学表示空间的几何结构。共提供三种实现：
//!
//! | 类型 | 公式 | 适用场景 |
//! |------|---------|----------|
//! | [`L2Energy`] | `(1/N) Σ (ŝ − s)²` | I-JEPA、V-JEPA（默认） |
//! | [`CosineEnergy`] | `1 − cos(ŝ, s)` | 对方向敏感的匹配 |
//! | [`SmoothL1Energy`] | Huber 损失（β） | 抗离群值训练 |
//!
//! 参考：Assran 等（2023），§3.1——“损失即预测与目标图块级表示之间的
//! 平均 L2 距离。”

use burn::tensor::{backend::Backend, Tensor};

use crate::types::{Energy, Representation};

/// 能量函数的 trait。
///
/// 能量函数度量两个表示的相容程度。在 JEPA 训练中，它是主要损失信号：
/// 模型学习最小化预测目标表示与实际目标表示之间的能量。
///
/// # 示例
///
/// ```
/// use jepa_core::energy::{EnergyFn, L2Energy};
/// use jepa_core::types::Representation;
/// use burn::tensor::{Tensor, ElementConversion};
/// use burn_ndarray::NdArray;
///
/// type B = NdArray<f32>;
/// let device = burn_ndarray::NdArrayDevice::Cpu;
///
/// let predicted = Representation::<B>::random([2, 4, 16], &device);
/// let actual = Representation::<B>::random([2, 4, 16], &device);
///
/// let energy = L2Energy.compute(&predicted, &actual);
/// let val: f32 = energy.value.into_scalar().elem();
/// assert!(val >= 0.0);
/// ```
pub trait EnergyFn<B: Backend> {
    /// 计算预测表示与实际表示之间的能量（距离）。
    ///
    /// 能量越低 = 预测越好 = 配对越相容。
    ///
    /// # 参数
    /// * `predicted` - 预测器给出的表示。形状：`[batch, seq_len, embed_dim]`
    /// * `actual` - 目标编码器给出的实际目标表示。形状：`[batch, seq_len, embed_dim]`
    fn compute(&self, predicted: &Representation<B>, actual: &Representation<B>) -> Energy<B>;
}

/// 表示空间中的 L2（均方误差）能量。
///
/// ```text
/// E_L2 = (1 / N) Σᵢ (ŝᵢ − sᵢ)²
/// ```
///
/// 其中 N = batch × seq_len × embed_dim。这是 I-JEPA（Assran 等，2023）
/// 与 V-JEPA（Bardes 等，2024）中的默认能量函数。
#[derive(Debug, Clone, Copy)]
pub struct L2Energy;

impl<B: Backend> EnergyFn<B> for L2Energy {
    fn compute(&self, predicted: &Representation<B>, actual: &Representation<B>) -> Energy<B> {
        let diff = predicted.embeddings.clone() - actual.embeddings.clone();
        let squared = diff.clone() * diff;
        let mean = squared.mean();
        Energy {
            value: mean.unsqueeze(),
        }
    }
}

/// 余弦距离能量。
///
/// ```text
/// E_cos = 1 − (1/T) Σₜ cos(ŝₜ, sₜ)
///
/// cos(a, b) = (a · b) / (‖a‖ · ‖b‖ + ε)
/// ```
///
/// 相同的表示产生能量 ≈ 0；正交的表示产生 ≈ 1；
/// 反平行的表示产生 ≈ 2。当只关心方向而不关心模长时适用。
#[derive(Debug, Clone, Copy)]
pub struct CosineEnergy;

impl<B: Backend> EnergyFn<B> for CosineEnergy {
    fn compute(&self, predicted: &Representation<B>, actual: &Representation<B>) -> Energy<B> {
        // 展平为 [batch * seq_len, embed_dim]，以便逐 token 计算余弦相似度
        let [batch, seq_len, embed_dim] = predicted.embeddings.dims();
        let p = predicted
            .embeddings
            .clone()
            .reshape([batch * seq_len, embed_dim]);
        let a = actual
            .embeddings
            .clone()
            .reshape([batch * seq_len, embed_dim]);

        // 沿 embed_dim 做点积
        let dot = (p.clone() * a.clone()).sum_dim(1);

        // 范数
        let norm_p = (p.clone() * p).sum_dim(1).sqrt();
        let norm_a = (a.clone() * a).sum_dim(1).sqrt();

        // 计算余弦相似度，加入 eps 以保证数值稳定性
        let eps: f64 = 1e-8;
        let cos_sim = dot / (norm_p * norm_a + eps);

        // 能量 = 1 - mean(cos_sim)
        let one: Tensor<B, 1> = Tensor::ones([1], &cos_sim.device());
        let energy_value = one - cos_sim.mean().unsqueeze();

        Energy {
            value: energy_value,
        }
    }
}

/// 平滑 L1（Huber）能量。
///
/// ```text
///              ⎧ 0.5 · δ² / β    if |δ| < β
/// SmoothL1(δ) = ⎨
///              ⎩ |δ| − 0.5 · β   otherwise
/// ```
///
/// 在 `|δ| = β` 处由二次（L2）过渡到线性（L1），
/// 在零附近保持平滑梯度的同时具备抗离群值能力。
#[derive(Debug, Clone, Copy)]
pub struct SmoothL1Energy {
    /// L2 与 L1 分段之间的切换阈值。
    pub beta: f64,
}

impl SmoothL1Energy {
    /// 使用给定的 beta 阈值创建新的 SmoothL1Energy。
    pub fn new(beta: f64) -> Self {
        Self { beta }
    }
}

impl<B: Backend> EnergyFn<B> for SmoothL1Energy {
    fn compute(&self, predicted: &Representation<B>, actual: &Representation<B>) -> Energy<B> {
        let diff = predicted.embeddings.clone() - actual.embeddings.clone();
        let abs_diff = diff.abs();

        let beta_tensor: Tensor<B, 3> =
            Tensor::full(abs_diff.dims(), self.beta, &abs_diff.device());

        // 当 |diff| < beta 时：0.5 * diff^2 / beta
        // 当 |diff| >= beta 时：|diff| - 0.5 * beta
        let quadratic = abs_diff.clone() * abs_diff.clone() * 0.5 / self.beta;
        let linear = abs_diff.clone() - 0.5 * self.beta;

        // 掩码：abs_diff < beta 处为 1.0，否则为 0.0
        let mask = abs_diff.lower(beta_tensor).float();
        let one_minus_mask = mask.clone().neg() + 1.0;

        let loss = quadratic * mask + linear * one_minus_mask;
        let mean = loss.mean();

        Energy {
            value: mean.unsqueeze(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::ElementConversion;
    use burn_ndarray::NdArray;
    use proptest::prelude::*;
    use rand::RngExt as _;
    use rand::SeedableRng;

    type TestBackend = NdArray<f32>;

    fn device() -> burn_ndarray::NdArrayDevice {
        burn_ndarray::NdArrayDevice::Cpu
    }

    fn make_repr(data: &[f32], shape: [usize; 3]) -> Representation<TestBackend> {
        Representation::new(Tensor::from_floats(
            burn::tensor::TensorData::new(data.to_vec(), shape),
            &device(),
        ))
    }

    #[test]
    fn test_l2_energy_identical_representations_is_zero() {
        let data: Vec<f32> = (0..24).map(|i| i as f32 * 0.1).collect();
        let repr = make_repr(&data, [2, 3, 4]);
        let energy = L2Energy.compute(&repr, &repr);
        let val: f32 = energy.value.into_scalar().elem();
        assert!(val.abs() < 1e-6, "expected ~0, got {val}");
    }

    #[test]
    fn test_l2_energy_different_representations_is_positive() {
        let a_data: Vec<f32> = (0..24).map(|i| i as f32 * 0.1).collect();
        let b_data: Vec<f32> = (0..24).map(|i| (i as f32 + 1.0) * 0.1).collect();
        let a = make_repr(&a_data, [2, 3, 4]);
        let b = make_repr(&b_data, [2, 3, 4]);
        let energy = L2Energy.compute(&a, &b);
        let val: f32 = energy.value.into_scalar().elem();
        assert!(val > 0.0, "expected positive, got {val}");
    }

    #[test]
    fn test_l2_energy_is_symmetric() {
        let a_data: Vec<f32> = (0..24).map(|i| i as f32 * 0.1).collect();
        let b_data: Vec<f32> = (0..24).map(|i| (i as f32 + 5.0) * 0.3).collect();
        let a = make_repr(&a_data, [2, 3, 4]);
        let b = make_repr(&b_data, [2, 3, 4]);
        let e_ab: f32 = L2Energy.compute(&a, &b).value.into_scalar().elem();
        let e_ba: f32 = L2Energy.compute(&b, &a).value.into_scalar().elem();
        assert!(
            (e_ab - e_ba).abs() < 1e-6,
            "L2 energy not symmetric: {e_ab} vs {e_ba}"
        );
    }

    #[test]
    fn test_cosine_energy_identical_is_near_zero() {
        let data: Vec<f32> = (1..25).map(|i| i as f32).collect();
        let repr = make_repr(&data, [2, 3, 4]);
        let energy = CosineEnergy.compute(&repr, &repr);
        let val: f32 = energy.value.into_scalar().elem();
        assert!(val.abs() < 1e-5, "expected ~0, got {val}");
    }

    #[test]
    fn test_cosine_energy_orthogonal_is_near_one() {
        // 两个正交的二维向量：[1, 0] 与 [0, 1]
        let a = make_repr(&[1.0, 0.0], [1, 1, 2]);
        let b = make_repr(&[0.0, 1.0], [1, 1, 2]);
        let energy = CosineEnergy.compute(&a, &b);
        let val: f32 = energy.value.into_scalar().elem();
        assert!(
            (val - 1.0).abs() < 1e-5,
            "expected ~1.0 for orthogonal, got {val}"
        );
    }

    #[test]
    fn test_smooth_l1_identical_is_zero() {
        let data: Vec<f32> = (0..12).map(|i| i as f32 * 0.1).collect();
        let repr = make_repr(&data, [1, 3, 4]);
        let energy = SmoothL1Energy::new(1.0).compute(&repr, &repr);
        let val: f32 = energy.value.into_scalar().elem();
        assert!(val.abs() < 1e-6, "expected ~0, got {val}");
    }

    #[test]
    fn test_smooth_l1_is_non_negative() {
        let a_data: Vec<f32> = (0..12).map(|i| i as f32 * 0.5).collect();
        let b_data: Vec<f32> = (0..12).map(|i| (i as f32 + 2.0) * 0.3).collect();
        let a = make_repr(&a_data, [1, 3, 4]);
        let b = make_repr(&b_data, [1, 3, 4]);
        let energy = SmoothL1Energy::new(1.0).compute(&a, &b);
        let val: f32 = energy.value.into_scalar().elem();
        assert!(val >= 0.0, "expected non-negative, got {val}");
    }

    // --- 边界情况测试 ---

    #[test]
    fn test_cosine_energy_with_near_zero_vectors() {
        // 极小的向量——测试 eps 保护的数值稳定性
        let a = make_repr(&[1e-7, 1e-7, 1e-7, 1e-7], [1, 1, 4]);
        let b = make_repr(&[1e-7, 1e-7, 1e-7, 1e-7], [1, 1, 4]);
        let energy = CosineEnergy.compute(&a, &b);
        let val: f32 = energy.value.into_scalar().elem();
        assert!(
            val.is_finite(),
            "cosine energy should be finite for near-zero vectors, got {val}"
        );
    }

    #[test]
    fn test_cosine_energy_antiparallel_is_near_two() {
        // 方向相反的向量：cosine = -1，energy = 1 - (-1) = 2
        let a = make_repr(&[1.0, 0.0], [1, 1, 2]);
        let b = make_repr(&[-1.0, 0.0], [1, 1, 2]);
        let energy = CosineEnergy.compute(&a, &b);
        let val: f32 = energy.value.into_scalar().elem();
        assert!(
            (val - 2.0).abs() < 1e-4,
            "expected ~2.0 for antiparallel, got {val}"
        );
    }

    #[test]
    fn test_smooth_l1_small_differences_are_quadratic() {
        // 当 |diff| < beta 时，SmoothL1 表现为 0.5 * diff^2 / beta
        let beta = 2.0;
        let a = make_repr(&[0.0; 4], [1, 1, 4]);
        let b = make_repr(&[0.5; 4], [1, 1, 4]); // diff = 0.5 < beta
        let energy = SmoothL1Energy::new(beta).compute(&a, &b);
        let val: f32 = energy.value.into_scalar().elem();
        // 期望值：0.5 * 0.5^2 / 2.0 = 0.0625
        assert!((val - 0.0625).abs() < 1e-4, "expected ~0.0625, got {val}");
    }

    #[test]
    fn test_smooth_l1_large_differences_are_linear() {
        // 当 |diff| >= beta 时，SmoothL1 表现为 |diff| - 0.5 * beta
        let beta = 0.1;
        let a = make_repr(&[0.0; 4], [1, 1, 4]);
        let b = make_repr(&[5.0; 4], [1, 1, 4]); // diff = 5.0 >> beta
        let energy = SmoothL1Energy::new(beta).compute(&a, &b);
        let val: f32 = energy.value.into_scalar().elem();
        // 期望值：5.0 - 0.5 * 0.1 = 4.95
        assert!((val - 4.95).abs() < 1e-3, "expected ~4.95, got {val}");
    }

    #[test]
    fn test_l2_energy_large_values_stays_finite() {
        let data: Vec<f32> = (0..24).map(|i| i as f32 * 1000.0).collect();
        let a = make_repr(&data, [2, 3, 4]);
        let zeros = make_repr(&[0.0; 24], [2, 3, 4]);
        let val: f32 = L2Energy.compute(&a, &zeros).value.into_scalar().elem();
        assert!(
            val.is_finite(),
            "L2 energy should stay finite for large values, got {val}"
        );
        assert!(val > 0.0);
    }

    // --- 属性测试 ---

    proptest! {
        #[test]
        fn prop_l2_energy_never_negative(seed in 0u64..10000) {
            let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
            let a_data: Vec<f32> = (0..24).map(|_| (rng.random::<f32>() - 0.5) * 10.0).collect();
            let b_data: Vec<f32> = (0..24).map(|_| (rng.random::<f32>() - 0.5) * 10.0).collect();
            let a = make_repr(&a_data, [2, 3, 4]);
            let b = make_repr(&b_data, [2, 3, 4]);
            let val: f32 = L2Energy.compute(&a, &b).value.into_scalar().elem();
            prop_assert!(val >= 0.0, "L2 energy was negative: {val}");
            prop_assert!(val.is_finite(), "L2 energy was not finite: {val}");
        }

        #[test]
        fn prop_l2_energy_is_symmetric(seed in 0u64..10000) {
            let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
            let a_data: Vec<f32> = (0..24).map(|_| rng.random::<f32>() * 5.0).collect();
            let b_data: Vec<f32> = (0..24).map(|_| rng.random::<f32>() * 5.0).collect();
            let a = make_repr(&a_data, [2, 3, 4]);
            let b = make_repr(&b_data, [2, 3, 4]);
            let e_ab: f32 = L2Energy.compute(&a, &b).value.into_scalar().elem();
            let e_ba: f32 = L2Energy.compute(&b, &a).value.into_scalar().elem();
            prop_assert!((e_ab - e_ba).abs() < 1e-5, "not symmetric: {e_ab} vs {e_ba}");
        }

        #[test]
        fn prop_l2_energy_zero_for_identical(seed in 0u64..10000) {
            let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
            let data: Vec<f32> = (0..24).map(|_| rng.random::<f32>() * 10.0).collect();
            let repr = make_repr(&data, [2, 3, 4]);
            let val: f32 = L2Energy.compute(&repr, &repr).value.into_scalar().elem();
            prop_assert!(val.abs() < 1e-6, "expected ~0 for identical, got {val}");
        }

        #[test]
        fn prop_smooth_l1_never_negative(seed in 0u64..10000) {
            let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
            let a_data: Vec<f32> = (0..12).map(|_| rng.random::<f32>() * 10.0).collect();
            let b_data: Vec<f32> = (0..12).map(|_| rng.random::<f32>() * 10.0).collect();
            let a = make_repr(&a_data, [1, 3, 4]);
            let b = make_repr(&b_data, [1, 3, 4]);
            let val: f32 = SmoothL1Energy::new(1.0).compute(&a, &b).value.into_scalar().elem();
            prop_assert!(val >= 0.0, "SmoothL1 was negative: {val}");
        }
    }
}
