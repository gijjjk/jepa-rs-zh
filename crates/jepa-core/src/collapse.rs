//! JEPA 的坍缩（collapse）预防正则化器。
//!
//! 若不进行正则化，联合嵌入模型可能发生*坍缩*——所有输入都映射到同一个
//! 常量表示，能量为零却不携带任何信息。EMA 目标更新（见
//! [`crate::ema`]）提供隐式正则化，而显式项可进一步强化这一保证：
//!
//! | 正则化器 | 策略 | 参考 |
//! |-------------|----------|-----------|
//! | [`VICReg`] | 方差 + 不变性 + 协方差 | Bardes 等（2022） |
//! | [`BarlowTwins`] | 互相关 → 单位矩阵 | Zbontar 等（2021） |
//!
//! 两者均实现 [`CollapseRegularizer`]，返回标量损失项，
//! 在训练中加到能量损失上。

use burn::tensor::{backend::Backend, Tensor};

/// 坍缩预防正则化器的 trait。
///
/// 坍缩正则化器添加损失项，防止所有表示都收敛到嵌入空间中的同一点。
pub trait CollapseRegularizer<B: Backend> {
    /// 计算正则化损失。
    ///
    /// # 参数
    /// * `z_a` - 第一组表示。形状：`[batch, embed_dim]`
    /// * `z_b` - 第二组表示。形状：`[batch, embed_dim]`
    ///
    /// # 返回值
    /// 标量损失张量（越大表示检测到的坍缩越严重）。
    fn loss(&self, z_a: &Tensor<B, 2>, z_b: &Tensor<B, 2>) -> Tensor<B, 1>;
}

/// VICReg 正则化损失的各分量。
///
/// 包含三个 VICReg 项，便于检查与记录。
#[derive(Debug, Clone)]
pub struct VICRegLoss<B: Backend> {
    /// 不变性：配对表示之间的均方误差（MSE）。
    pub invariance: Tensor<B, 1>,
    /// 方差：各维度标准差上的合页损失（hinge loss）。
    pub variance: Tensor<B, 1>,
    /// 协方差：对协方差矩阵非对角元素的惩罚。
    pub covariance: Tensor<B, 1>,
}

impl<B: Backend> VICRegLoss<B> {
    /// 加权总损失：不变性 + 方差 + 协方差。
    pub fn total(&self) -> Tensor<B, 1> {
        self.invariance.clone() + self.variance.clone() + self.covariance.clone()
    }
}

/// VICReg（方差-不变性-协方差正则化）。
///
/// ```text
/// L_VICReg = λ · L_inv + μ · L_var + ν · L_cov
///
/// L_inv = (1/N) Σ ‖zᵃᵢ − zᵇᵢ‖²           (invariance: paired representations match)
/// L_var = (1/D) Σⱼ max(0, γ − σⱼ)          (variance: each dimension has high std)
/// L_cov = (1/D) Σᵢ≠ⱼ Cᵢⱼ²                  (covariance: dimensions are decorrelated)
/// ```
///
/// 参考：Bardes, A. 等（2022），*VICReg: Variance-Invariance-Covariance
/// Regularization for Self-Supervised Learning*，ICLR。
///
/// # 示例
///
/// ```
/// use jepa_core::collapse::{VICReg, CollapseRegularizer};
/// use burn::tensor::{Tensor, ElementConversion};
/// use burn_ndarray::NdArray;
///
/// type B = NdArray<f32>;
/// let device = burn_ndarray::NdArrayDevice::Cpu;
///
/// let vicreg = VICReg::default();
/// let z_a: Tensor<B, 2> = Tensor::random(
///     [32, 64],
///     burn::tensor::Distribution::Normal(0.0, 1.0),
///     &device,
/// );
/// let z_b = z_a.clone();
///
/// // Compute decomposed loss for logging
/// let loss = vicreg.compute(&z_a, &z_b);
/// let total: f32 = loss.total().into_scalar().elem();
/// assert!(total.is_finite());
///
/// // Or use the trait interface for a single scalar
/// let scalar_loss: f32 = vicreg.loss(&z_a, &z_b).into_scalar().elem();
/// assert!(scalar_loss.is_finite());
/// ```
#[derive(Debug, Clone)]
pub struct VICReg {
    /// 不变性项的权重（默认：25.0）。
    pub lambda_inv: f64,
    /// 方差项的权重（默认：25.0）。
    pub mu_var: f64,
    /// 协方差项的权重（默认：1.0）。
    pub nu_cov: f64,
    /// 方差合页损失的目标标准差（默认：1.0）。
    pub gamma: f64,
    /// 用于数值稳定性的 epsilon（默认：1e-4）。
    pub eps: f64,
}

impl Default for VICReg {
    fn default() -> Self {
        Self {
            lambda_inv: 25.0,
            mu_var: 25.0,
            nu_cov: 1.0,
            gamma: 1.0,
            eps: 1e-4,
        }
    }
}

impl VICReg {
    /// 计算分解后的 VICReg 损失。
    ///
    /// 返回单独的不变性、方差与协方差项，便于检查。
    /// 合计损失请使用 [`VICRegLoss::total`]。
    ///
    /// # 参数
    /// * `z_a` - 分支 A 的表示。形状：`[batch, embed_dim]`
    /// * `z_b` - 分支 B 的表示。形状：`[batch, embed_dim]`
    pub fn compute<B: Backend>(&self, z_a: &Tensor<B, 2>, z_b: &Tensor<B, 2>) -> VICRegLoss<B> {
        let device = z_a.device();
        let [batch, embed_dim] = z_a.dims();
        let n = batch as f64;

        // --- 不变性：配对表示之间的 MSE ---
        let diff = z_a.clone() - z_b.clone();
        let inv_loss = (diff.clone() * diff).mean().reshape([1]);

        // --- 方差：标准差上的合页损失 ---
        let var_loss = self.variance_loss(z_a, n, &device) + self.variance_loss(z_b, n, &device);

        // --- 协方差：非对角元素应趋于零 ---
        let cov_loss =
            self.covariance_loss(z_a, n, embed_dim) + self.covariance_loss(z_b, n, embed_dim);

        VICRegLoss {
            invariance: inv_loss * self.lambda_inv,
            variance: var_loss * self.mu_var,
            covariance: cov_loss * self.nu_cov,
        }
    }

    fn variance_loss<B: Backend>(
        &self,
        z: &Tensor<B, 2>,
        n: f64,
        device: &B::Device,
    ) -> Tensor<B, 1> {
        // 计算各维度方差：var = E[(x - mean)^2]
        let mean = z.clone().mean_dim(0); // [1, embed_dim]
        let centered = z.clone() - mean;
        let var = (centered.clone() * centered).sum_dim(0) / (n - 1.0).max(1.0); // [1, embed_dim]
        let std = (var + self.eps).sqrt();

        // 合页：max(0, gamma - std)
        let gamma_tensor: Tensor<B, 2> = Tensor::full(std.dims(), self.gamma, device);
        let hinge = (gamma_tensor - std).clamp_min(0.0);
        // 对 [1, embed_dim] 求 mean() → 再 reshape 为 [1]
        hinge.mean().reshape([1])
    }

    fn covariance_loss<B: Backend>(
        &self,
        z: &Tensor<B, 2>,
        n: f64,
        embed_dim: usize,
    ) -> Tensor<B, 1> {
        // 对表示去中心化
        let mean = z.clone().mean_dim(0); // [1, embed_dim]
        let centered = z.clone() - mean; // [batch, embed_dim]

        // 协方差矩阵：C = (1/N) * Z^T Z
        let cov = centered.clone().transpose().matmul(centered) / (n - 1.0).max(1.0); // [embed_dim, embed_dim]

        // 将对角线置零（只惩罚非对角元素）
        let diag_mask = Tensor::eye(embed_dim, &cov.device()); // [embed_dim, embed_dim]
        let off_diag = cov * (diag_mask.neg() + 1.0);

        // 非对角元素的平方和，归一化 → reshape 为 [1]
        ((off_diag.clone() * off_diag).sum() / embed_dim as f64).reshape([1])
    }
}

impl<B: Backend> CollapseRegularizer<B> for VICReg {
    fn loss(&self, z_a: &Tensor<B, 2>, z_b: &Tensor<B, 2>) -> Tensor<B, 1> {
        self.compute(z_a, z_b).total()
    }
}

/// Barlow Twins 正则化。
///
/// ```text
/// L_BT = Σᵢ (1 − Cᵢᵢ)² + λ · Σᵢ≠ⱼ Cᵢⱼ²
///
/// C = Z̃ᵃᵀ · Z̃ᵇ / N     (cross-correlation of standardized representations)
/// ```
///
/// 驱使互相关矩阵 C 趋近单位矩阵：对角元素 → 1（不变性），
/// 非对角元素 → 0（冗余消除）。
///
/// 参考：Zbontar 等（2021），*Barlow Twins: Self-Supervised Learning
/// via Redundancy Reduction*，ICML。
#[derive(Debug, Clone)]
pub struct BarlowTwins {
    /// 非对角（冗余消除）项的权重（默认：0.005）。
    ///
    /// 对角（不变性）项的权重始终为 1.0。
    /// lambda 越小，对冗余特征的惩罚越轻。
    pub lambda_bt: f64,
}

impl Default for BarlowTwins {
    fn default() -> Self {
        Self { lambda_bt: 0.005 }
    }
}

/// 分解后的 Barlow Twins 损失各分量。
#[derive(Debug, Clone)]
pub struct BarlowTwinsLoss<B: Backend> {
    /// 对角损失：`sum((1 - diag(C))^2)`。形状：`[1]`
    pub on_diagonal: Tensor<B, 1>,
    /// 非对角损失：`sum(off_diag(C)^2)`。形状：`[1]`
    pub off_diagonal: Tensor<B, 1>,
}

impl<B: Backend> BarlowTwinsLoss<B> {
    /// 总损失：on_diagonal + lambda * off_diagonal。
    pub fn total(&self) -> Tensor<B, 1> {
        self.on_diagonal.clone() + self.off_diagonal.clone()
    }
}

impl BarlowTwins {
    /// 使用给定的 lambda 创建新的 Barlow Twins 正则化器。
    pub fn new(lambda_bt: f64) -> Self {
        Self { lambda_bt }
    }

    /// 计算分解后的 Barlow Twins 损失。
    ///
    /// 1. 对每个分支做标准化（逐维度零均值、单位标准差）
    /// 2. 计算互相关矩阵 C = (1/N) * Z_a^T * Z_b
    /// 3. 对角：惩罚偏离 1 的程度（不变性）
    /// 4. 非对角：惩罚非零元素（冗余消除）
    ///
    /// # 参数
    /// * `z_a` - 分支 A 的表示。形状：`[batch, embed_dim]`
    /// * `z_b` - 分支 B 的表示。形状：`[batch, embed_dim]`
    pub fn compute<B: Backend>(
        &self,
        z_a: &Tensor<B, 2>,
        z_b: &Tensor<B, 2>,
    ) -> BarlowTwinsLoss<B> {
        let [batch, embed_dim] = z_a.dims();
        let n = batch as f64;
        let eps = 1e-5;

        // 标准化每个分支：z_norm = (z - mean) / std
        let z_a_norm = standardize::<B>(z_a, n, eps);
        let z_b_norm = standardize::<B>(z_b, n, eps);

        // 互相关矩阵：C = (1/N) * Z_a^T * Z_b
        // 形状：[embed_dim, embed_dim]
        let cross_corr = z_a_norm.transpose().matmul(z_b_norm) / n;

        // 对角：Σ (1 - C_ii)^2
        let diag_mask = Tensor::<B, 2>::eye(embed_dim, &cross_corr.device());
        let diag_values = cross_corr.clone() * diag_mask.clone();
        let on_diag_diff = diag_values - diag_mask;
        let on_diag_loss = (on_diag_diff.clone() * on_diag_diff).sum().reshape([1]);

        // 非对角：i != j 时 C_ij^2 之和
        let off_diag_mask = Tensor::<B, 2>::eye(embed_dim, &cross_corr.device()).neg() + 1.0;
        let off_diag = cross_corr * off_diag_mask;
        let off_diag_loss = ((off_diag.clone() * off_diag).sum() * self.lambda_bt).reshape([1]);

        BarlowTwinsLoss {
            on_diagonal: on_diag_loss,
            off_diagonal: off_diag_loss,
        }
    }
}

/// 将一批表示标准化为逐维度零均值、单位标准差。
fn standardize<B: Backend>(z: &Tensor<B, 2>, n: f64, eps: f64) -> Tensor<B, 2> {
    let mean = z.clone().mean_dim(0); // [1, embed_dim]
    let centered = z.clone() - mean;
    let var = (centered.clone() * centered.clone()).sum_dim(0) / (n - 1.0).max(1.0);
    let std = (var + eps).sqrt();
    centered / std
}

impl<B: Backend> CollapseRegularizer<B> for BarlowTwins {
    fn loss(&self, z_a: &Tensor<B, 2>, z_b: &Tensor<B, 2>) -> Tensor<B, 1> {
        self.compute(z_a, z_b).total()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{ElementConversion, Tensor};
    use burn_ndarray::NdArray;

    type TestBackend = NdArray<f32>;

    fn device() -> burn_ndarray::NdArrayDevice {
        burn_ndarray::NdArrayDevice::Cpu
    }

    #[test]
    fn test_vicreg_default_params() {
        let vicreg = VICReg::default();
        assert_eq!(vicreg.lambda_inv, 25.0);
        assert_eq!(vicreg.mu_var, 25.0);
        assert_eq!(vicreg.nu_cov, 1.0);
    }

    #[test]
    fn test_collapsed_representations_high_variance_loss() {
        let vicreg = VICReg::default();
        // 全零 = 完全坍缩
        let z: Tensor<TestBackend, 2> = Tensor::zeros([32, 64], &device());
        let loss = vicreg.compute(&z, &z);
        let var_val: f32 = loss.variance.into_scalar().elem();
        // 对坍缩表示，方差项应当很高
        assert!(
            var_val > 10.0,
            "expected high variance loss for collapse, got {var_val}"
        );
    }

    #[test]
    fn test_identical_pairs_zero_invariance() {
        let vicreg = VICReg::default();
        // 随机的未坍缩表示
        let z: Tensor<TestBackend, 2> = Tensor::random(
            [32, 64],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device(),
        );
        let loss = vicreg.compute(&z, &z);
        let inv_val: f32 = loss.invariance.into_scalar().elem();
        assert!(
            inv_val.abs() < 1e-5,
            "expected ~0 invariance for identical pairs, got {inv_val}"
        );
    }

    #[test]
    fn test_diverse_representations_low_variance_loss() {
        let vicreg = VICReg {
            gamma: 1.0,
            ..VICReg::default()
        };
        // 各维度标准差 > 1.0 的表示
        let z: Tensor<TestBackend, 2> = Tensor::random(
            [32, 64],
            burn::tensor::Distribution::Normal(0.0, 2.0),
            &device(),
        );
        let loss = vicreg.compute(&z, &z.clone());
        let var_val: f32 = loss.variance.into_scalar().elem();
        // 当 std > gamma 时，合页项应接近零
        assert!(
            var_val < 5.0,
            "expected low variance loss for diverse representations, got {var_val}"
        );
    }

    #[test]
    fn test_vicreg_total_loss() {
        let vicreg = VICReg::default();
        let z: Tensor<TestBackend, 2> = Tensor::random(
            [16, 32],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device(),
        );
        let loss = vicreg.compute(&z, &z);
        let total: f32 = loss.total().into_scalar().elem();
        let sum: f32 = {
            let i: f32 = loss.invariance.into_scalar().elem();
            let v: f32 = loss.variance.into_scalar().elem();
            let c: f32 = loss.covariance.into_scalar().elem();
            i + v + c
        };
        assert!(
            (total - sum).abs() < 1e-4,
            "total() should equal sum of components: {total} vs {sum}"
        );
    }

    #[test]
    fn test_collapse_regularizer_trait() {
        let vicreg = VICReg::default();
        let z: Tensor<TestBackend, 2> = Tensor::random(
            [16, 32],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device(),
        );
        let loss: Tensor<TestBackend, 1> = vicreg.loss(&z, &z);
        let val: f32 = loss.into_scalar().elem();
        assert!(val.is_finite(), "loss should be finite, got {val}");
    }

    // --- Barlow Twins 测试 ---

    #[test]
    fn test_barlow_twins_default_params() {
        let bt = BarlowTwins::default();
        assert!((bt.lambda_bt - 0.005).abs() < 1e-10);
    }

    #[test]
    fn test_barlow_twins_identical_inputs_low_on_diagonal_loss() {
        // 相同输入 → 互相关矩阵对角 ≈ 1 → 对角损失 ≈ 0
        let bt = BarlowTwins::default();
        let z: Tensor<TestBackend, 2> = Tensor::random(
            [64, 32],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device(),
        );
        let loss = bt.compute(&z, &z);
        let on_diag: f32 = loss.on_diagonal.into_scalar().elem();
        assert!(
            on_diag < 1.0,
            "identical inputs should have low on-diagonal loss, got {on_diag}"
        );
    }

    #[test]
    fn test_barlow_twins_loss_is_finite() {
        let bt = BarlowTwins::default();
        let z_a: Tensor<TestBackend, 2> = Tensor::random(
            [32, 16],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device(),
        );
        let z_b: Tensor<TestBackend, 2> = Tensor::random(
            [32, 16],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device(),
        );
        let loss = bt.compute(&z_a, &z_b);
        let total: f32 = loss.total().into_scalar().elem();
        assert!(
            total.is_finite(),
            "total loss should be finite, got {total}"
        );
    }

    #[test]
    fn test_barlow_twins_loss_is_non_negative() {
        let bt = BarlowTwins::default();
        let z: Tensor<TestBackend, 2> = Tensor::random(
            [32, 16],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device(),
        );
        let loss = bt.compute(&z, &z);
        let on_diag: f32 = loss.on_diagonal.into_scalar().elem();
        let off_diag: f32 = loss.off_diagonal.into_scalar().elem();
        assert!(
            on_diag >= -1e-6,
            "on_diagonal should be >= 0, got {on_diag}"
        );
        assert!(
            off_diag >= -1e-6,
            "off_diagonal should be >= 0, got {off_diag}"
        );
    }

    #[test]
    fn test_barlow_twins_total_equals_sum_of_components() {
        let bt = BarlowTwins::default();
        let z: Tensor<TestBackend, 2> = Tensor::random(
            [32, 16],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device(),
        );
        let loss = bt.compute(&z, &z);
        let total: f32 = loss.total().into_scalar().elem();
        let on_diag: f32 = loss.on_diagonal.into_scalar().elem();
        let off_diag: f32 = loss.off_diagonal.into_scalar().elem();
        assert!(
            (total - (on_diag + off_diag)).abs() < 1e-4,
            "total should equal on_diag + off_diag: {total} vs {} + {}",
            on_diag,
            off_diag,
        );
    }

    #[test]
    fn test_barlow_twins_implements_collapse_regularizer() {
        let bt = BarlowTwins::default();
        let z: Tensor<TestBackend, 2> = Tensor::random(
            [16, 32],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device(),
        );
        let loss: Tensor<TestBackend, 1> = CollapseRegularizer::loss(&bt, &z, &z);
        let val: f32 = loss.into_scalar().elem();
        assert!(
            val.is_finite(),
            "Barlow Twins loss should be finite, got {val}"
        );
    }

    #[test]
    fn test_barlow_twins_higher_lambda_increases_off_diagonal_penalty() {
        let z_a: Tensor<TestBackend, 2> = Tensor::random(
            [32, 16],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device(),
        );
        let z_b: Tensor<TestBackend, 2> = Tensor::random(
            [32, 16],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device(),
        );

        let bt_low = BarlowTwins::new(0.001);
        let bt_high = BarlowTwins::new(0.1);

        let loss_low: f32 = bt_low.compute(&z_a, &z_b).off_diagonal.into_scalar().elem();
        let loss_high: f32 = bt_high
            .compute(&z_a, &z_b)
            .off_diagonal
            .into_scalar()
            .elem();

        assert!(
            loss_high > loss_low,
            "higher lambda should increase off-diagonal penalty: {loss_high} vs {loss_low}"
        );
    }
}
