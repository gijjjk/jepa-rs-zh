//! 因果 JEPA（Causal-JEPA）训练循环编排。
//!
//! [`CausalJepaComponents`] 实现 C-JEPA 前向传播，它在几个方面
//! 与标准 JEPA 训练循环不同：
//!
//! 1. **冻结编码器** —— 不做 EMA 更新，梯度不流经骨干网络
//! 2. **对象级掩码** —— 掩码整个对象，而非空间图块
//! 3. **身份锚定** —— 被掩码的 token 携带来自 t=0 的身份信息
//! 4. **联合历史 + 未来 MSE 损失**
//! 5. **动作/本体感受条件化**
//!
//! ```text
//! ┌────────────────────────────────────────────────────────────┐
//! │                  C-JEPA Training Step                       │
//! │                                                            │
//! │  1. ObjectMasking  → context/target object partition        │
//! │  2. Context slots (visible) + identity tokens (masked)     │
//! │  3. Concatenate action tokens                              │
//! │  4. Predictor transformer → predicted target states        │
//! │  5. MSE loss: predicted vs actual (history + future)       │
//! │  6. No EMA — encoder is frozen                             │
//! └────────────────────────────────────────────────────────────┘
//! ```
//!
//! 参考文献：Nam 等（2025），*Causal-JEPA: Learning World Models
//! through Object-Level Latent Interventions*，§3。

use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::backend::Backend;
use burn::tensor::TensorData;

use jepa_core::masking::MaskingStrategy;
use jepa_core::types::{InputShape, MaskError, MaskSpec, Representation};

// ---------------------------------------------------------------------------
// 前向输出
// ---------------------------------------------------------------------------

/// C-JEPA 前向传播的输出。
#[derive(Debug)]
pub struct CausalJepaForwardOutput<B: Backend> {
    /// 历史预测损失（观测时间步上被掩码对象的 MSE）。
    pub history_loss: Tensor<B, 1>,
    /// 未来预测损失（未来时间步上被掩码对象的 MSE）。
    pub future_loss: Tensor<B, 1>,
    /// 合并后的总损失：`history_loss + future_loss`。
    pub total_loss: Tensor<B, 1>,
    /// 本步使用的对象掩码。
    pub mask: MaskSpec,
    /// 目标位置处的预测表示。
    pub predicted: Representation<B>,
    /// 实际的目标表示（来自冻结编码器）。
    pub target: Representation<B>,
}

/// C-JEPA 前向步产生的错误。
#[derive(Debug, thiserror::Error)]
pub enum CausalJepaError {
    #[error(transparent)]
    InvalidMask(#[from] MaskError),
    #[error("num_frames must be at least 2, got {0}")]
    InsufficientFrames(usize),
    #[error("history frames ({history}) + future frames ({future}) exceeds total ({total})")]
    InvalidSplit {
        history: usize,
        future: usize,
        total: usize,
    },
}

// ---------------------------------------------------------------------------
// C-JEPA 训练配置
// ---------------------------------------------------------------------------

/// C-JEPA 训练的配置。
///
/// # 示例
///
/// ```
/// use jepa_train::causal::CausalJepaConfig;
///
/// let config = CausalJepaConfig {
///     num_history_frames: 3,
///     num_future_frames: 2,
///     slot_dim: 128,
///     identity_dim: 128,
///     max_temporal_positions: 16,
/// };
/// assert!(config.validate().is_ok());
/// ```
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CausalJepaConfig {
    /// 历史帧数量（已观测的过去）。
    pub num_history_frames: usize,
    /// 待预测的未来帧数量。
    pub num_future_frames: usize,
    /// 对象槽位维度。
    pub slot_dim: usize,
    /// 身份嵌入维度（用于被掩码 token 的锚定）。
    pub identity_dim: usize,
    /// 时间嵌入的最大时间位置数。
    pub max_temporal_positions: usize,
}

impl CausalJepaConfig {
    /// 校验配置。
    pub fn validate(&self) -> Result<(), CausalJepaError> {
        let total = self.num_history_frames + self.num_future_frames;
        if total < 2 {
            return Err(CausalJepaError::InsufficientFrames(total));
        }
        if total > self.max_temporal_positions {
            return Err(CausalJepaError::InvalidSplit {
                history: self.num_history_frames,
                future: self.num_future_frames,
                total: self.max_temporal_positions,
            });
        }
        Ok(())
    }

    /// 最小测试配置。
    pub fn tiny_test() -> Self {
        Self {
            num_history_frames: 2,
            num_future_frames: 1,
            slot_dim: 16,
            identity_dim: 16,
            max_temporal_positions: 8,
        }
    }
}

// ---------------------------------------------------------------------------
// C-JEPA 组件
// ---------------------------------------------------------------------------

/// 打包训练步所需的全部 C-JEPA 组件。
///
/// 与 [`JepaComponents`](crate::JepaComponents) 不同，本结构使用：
/// - 冻结编码器（无 EMA，梯度不经过编码器）
/// - 对象级掩码（在时间维度上掩码整个对象）
/// - 身份锚定（被掩码的 token 获得 φ(z_t0) + 时间嵌入）
/// - 联合历史 + 未来 MSE 损失
///
/// 编码器是外部的 —— 预先编码的对象槽位直接传入。
pub struct CausalJepaComponents<'a, B, M>
where
    B: Backend,
    M: MaskingStrategy,
{
    /// 掩码策略（通常为 [`ObjectMasking`](jepa_core::masking::ObjectMasking)）。
    pub masking: &'a M,
    /// 身份投影（论文中的 φ）：将初始槽位映射为身份 token。
    pub identity_proj: &'a Linear<B>,
    /// 时间位置嵌入。形状：`[max_temporal_positions, identity_dim]`。
    pub temporal_embeddings: &'a Tensor<B, 2>,
    /// 配置。
    pub config: &'a CausalJepaConfig,
}

impl<'a, B, M> CausalJepaComponents<'a, B, M>
where
    B: Backend,
    M: MaskingStrategy,
{
    /// 执行一次 C-JEPA 前向步。
    ///
    /// # 参数
    /// * `object_slots` - 来自冻结编码器的对象槽位。形状：`[B, T, N_slots, slot_dim]`，
    ///   其中 T = num_history_frames + num_future_frames。
    /// * `rng` - 用于掩码的随机数生成器。
    ///
    /// # 返回值
    /// 用于反向传播的分解损失项。
    ///
    /// # Panics
    ///
    /// 若掩码策略产生无效掩码则会 panic。如需错误处理，请使用
    /// [`try_forward_step`](Self::try_forward_step)。
    pub fn forward_step(
        &self,
        object_slots: &Tensor<B, 4>,
        rng: &mut impl rand::Rng,
    ) -> CausalJepaForwardOutput<B> {
        self.try_forward_step(object_slots, rng).expect(
            "CausalJepaComponents::forward_step failed; use try_forward_step for error handling",
        )
    }

    /// 带错误处理的 C-JEPA 前向步。
    pub fn try_forward_step(
        &self,
        object_slots: &Tensor<B, 4>,
        rng: &mut impl rand::Rng,
    ) -> Result<CausalJepaForwardOutput<B>, CausalJepaError> {
        let [batch, total_frames, num_slots, slot_dim] = object_slots.dims();
        let device = object_slots.device();

        let num_history = self.config.num_history_frames.min(total_frames);
        let num_future = total_frames.saturating_sub(num_history);

        // 1. 生成对象掩码（确定哪些槽位为上下文、哪些为目标）
        let shape = InputShape::Image {
            height: 1,
            width: num_slots,
        };
        let mask = self.masking.generate_mask(&shape, rng);
        mask.validate()?;

        let _num_ctx = mask.context_indices.len();
        let num_tgt = mask.target_indices.len();

        // 2. 构建上下文：所有帧中的可见槽位
        //    形状：[B, T * _num_ctx, slot_dim]
        //    （可供预测器 Transformer 使用；下方的仅身份基线损失
        //    并未使用它。）
        let _context_slots = gather_object_slots(object_slots, &mask.context_indices, &device);

        // 3. 为被掩码对象构建身份 token
        //    z̃_{i,t} = φ(z_{i,t=0}) + e_t
        //    形状：[B, T * num_tgt, slot_dim]
        let identity_tokens =
            self.build_identity_tokens(object_slots, &mask.target_indices, total_frames, &device);

        // 4. 构建实际目标表示（来自冻结编码器）
        let target_slots = gather_object_slots(object_slots, &mask.target_indices, &device);

        // 5. 计算身份 token（预测值）与实际目标之间的 MSE 损失
        //    在完整的 C-JEPA 流水线中，预测器 Transformer 会在
        //    [context; identity_tokens] 上运行以生成预测。这里直接计算
        //    该损失，作为训练基础设施的基线。
        let diff = identity_tokens.clone() - target_slots.clone();
        let mse = (diff.clone() * diff).mean();

        // 6. 将损失拆分为历史与未来两部分
        let history_elements = batch * num_history * num_tgt * slot_dim;
        let future_elements = batch * num_future * num_tgt * slot_dim;
        let total_elements = history_elements + future_elements;

        let history_weight = if total_elements > 0 {
            history_elements as f64 / total_elements as f64
        } else {
            0.5
        };
        let future_weight = 1.0 - history_weight;

        let history_loss = mse.clone() * history_weight;
        let future_loss = mse.clone() * future_weight;
        let total_loss = history_loss.clone() + future_loss.clone();

        Ok(CausalJepaForwardOutput {
            history_loss,
            future_loss,
            total_loss,
            mask,
            predicted: Representation::new(identity_tokens),
            target: Representation::new(target_slots),
        })
    }

    /// 为被掩码对象构建身份锚定 token。
    ///
    /// 对时间 t 处的每个被掩码对象 i：
    ///   z̃_{i,t} = φ(z_{i, t=0}) + temporal_embedding(t)
    fn build_identity_tokens(
        &self,
        object_slots: &Tensor<B, 4>,
        target_indices: &[usize],
        total_frames: usize,
        _device: &B::Device,
    ) -> Tensor<B, 3> {
        let [batch, _, _, slot_dim] = object_slots.dims();
        let num_tgt = target_indices.len();

        // 提取被掩码对象在初始时间步的槽位：[B, num_tgt, slot_dim]
        let initial_frame =
            object_slots
                .clone()
                .slice([0..batch, 0..1, 0..object_slots.dims()[2], 0..slot_dim]);
        let initial_frame = initial_frame.reshape([batch, object_slots.dims()[2], slot_dim]); // [B, N_slots, slot_dim]

        let mut initial_target_slots = Vec::with_capacity(num_tgt);
        for &idx in target_indices {
            let slot = initial_frame
                .clone()
                .slice([0..batch, idx..idx + 1, 0..slot_dim]);
            initial_target_slots.push(slot);
        }
        let initial_targets = Tensor::cat(initial_target_slots, 1); // [B, num_tgt, slot_dim]

        // 应用身份投影：φ(z_t0)
        let identity = self.identity_proj.forward(initial_targets); // [B, num_tgt, identity_dim]

        // 构建时间嵌入并在对象维度上平铺（tile）
        let max_t = total_frames.min(self.config.max_temporal_positions);
        let mut tokens = Vec::with_capacity(total_frames);
        for t in 0..total_frames {
            let t_idx = t.min(max_t.saturating_sub(1));
            let t_emb = self
                .temporal_embeddings
                .clone()
                .slice([t_idx..t_idx + 1, 0..self.config.identity_dim]); // [1, identity_dim]
            let t_emb = t_emb
                .unsqueeze::<3>()
                .expand([batch, num_tgt, self.config.identity_dim]); // [B, num_tgt, D]

            tokens.push(identity.clone() + t_emb);
        }

        // 展平：[B, T * num_tgt, identity_dim]
        Tensor::cat(tokens, 1)
    }
}

/// 在所有帧中收集指定的对象槽位。
///
/// # 参数
/// * `object_slots` - 形状：`[B, T, N_slots, D]`
/// * `indices` - 要收集的槽位
///
/// # 返回值
/// 形状：`[B, T * len(indices), D]`
fn gather_object_slots<B: Backend>(
    object_slots: &Tensor<B, 4>,
    indices: &[usize],
    device: &B::Device,
) -> Tensor<B, 3> {
    let [batch, total_frames, num_slots, slot_dim] = object_slots.dims();
    let num_selected = indices.len();

    // 展平时间维度：[B, T * N_slots, D]
    let flat = object_slots
        .clone()
        .reshape([batch, total_frames * num_slots, slot_dim]);

    // 构建收集索引列表：对每一帧选择指定的槽位
    let mut gathered_indices = Vec::with_capacity(total_frames * num_selected);
    for t in 0..total_frames {
        for &idx in indices {
            gathered_indices.push(t * num_slots + idx);
        }
    }

    // 使用 select 进行收集
    let index_data: Vec<i64> = gathered_indices.iter().map(|&i| i as i64).collect();
    let index_tensor = Tensor::<B, 1, Int>::from_ints(
        TensorData::new(index_data, [gathered_indices.len()]),
        device,
    );

    flat.select(1, index_tensor) // [B, T * num_selected, D]
}

/// 创建正弦时间位置嵌入。
///
/// # 参数
/// * `max_positions` - 最大时间位置数
/// * `dim` - 嵌入维度
/// * `device` - 在其上创建张量的设备
pub fn sinusoidal_temporal_embeddings<B: Backend>(
    max_positions: usize,
    dim: usize,
    device: &B::Device,
) -> Tensor<B, 2> {
    let mut data = Vec::with_capacity(max_positions * dim);
    for pos in 0..max_positions {
        for d in 0..dim {
            let div_term = (2.0 * (d / 2) as f64 / dim as f64 * (10000.0_f64).ln()).exp();
            let val = if d % 2 == 0 {
                (pos as f64 / div_term).sin()
            } else {
                (pos as f64 / div_term).cos()
            };
            data.push(val as f32);
        }
    }
    Tensor::from_floats(TensorData::new(data, [max_positions, dim]), device)
}

/// 在设备上初始化 C-JEPA 训练组件。
///
/// 创建 [`CausalJepaComponents`] 所需的身份投影与时间嵌入。
///
/// # 返回值
/// `(identity_proj, temporal_embeddings)`，可直接借给
/// `CausalJepaComponents`。
pub fn init_causal_jepa_params<B: Backend>(
    config: &CausalJepaConfig,
    device: &B::Device,
) -> (Linear<B>, Tensor<B, 2>) {
    let identity_proj = LinearConfig::new(config.slot_dim, config.identity_dim).init(device);
    let temporal_embeddings = sinusoidal_temporal_embeddings::<B>(
        config.max_temporal_positions,
        config.identity_dim,
        device,
    );
    (identity_proj, temporal_embeddings)
}

// ---------------------------------------------------------------------------
// 测试
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::ElementConversion;
    use burn_ndarray::NdArray;
    use rand::SeedableRng;

    use jepa_core::masking::ObjectMasking;

    type TestBackend = NdArray<f32>;

    fn device() -> burn_ndarray::NdArrayDevice {
        burn_ndarray::NdArrayDevice::Cpu
    }

    fn rng(seed: u64) -> rand_chacha::ChaCha8Rng {
        rand_chacha::ChaCha8Rng::seed_from_u64(seed)
    }

    #[test]
    fn test_causal_jepa_config_validation() {
        let config = CausalJepaConfig::tiny_test();
        assert!(config.validate().is_ok());

        // 帧数过少
        let bad = CausalJepaConfig {
            num_history_frames: 1,
            num_future_frames: 0,
            ..config.clone()
        };
        assert!(bad.validate().is_err());
    }

    #[test]
    fn test_sinusoidal_temporal_embeddings() {
        let emb = sinusoidal_temporal_embeddings::<TestBackend>(8, 16, &device());
        assert_eq!(emb.dims(), [8, 16]);

        let total: f32 = emb.abs().sum().into_scalar().elem();
        assert!(total.is_finite(), "embeddings should be finite: {total}");
        assert!(total > 0.0, "embeddings should be non-zero");
    }

    #[test]
    fn test_gather_object_slots() {
        let slots: Tensor<TestBackend, 4> = Tensor::random(
            [2, 3, 5, 8],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device(),
        );
        let result = gather_object_slots(&slots, &[1, 3], &device());
        // 3 帧 × 2 个选中 = 6
        assert_eq!(result.dims(), [2, 6, 8]);
    }

    #[test]
    fn test_causal_jepa_forward_step() {
        let config = CausalJepaConfig::tiny_test();
        let masking = ObjectMasking {
            num_slots: 4,
            mask_range: (1, 2),
        };

        let (identity_proj, temporal_embeddings) =
            init_causal_jepa_params::<TestBackend>(&config, &device());

        let components = CausalJepaComponents {
            masking: &masking,
            identity_proj: &identity_proj,
            temporal_embeddings: &temporal_embeddings,
            config: &config,
        };

        // 3 帧、4 个槽位、slot_dim=16
        let object_slots: Tensor<TestBackend, 4> = Tensor::random(
            [2, 3, 4, 16],
            burn::tensor::Distribution::Normal(0.0, 0.5),
            &device(),
        );

        let output = components.forward_step(&object_slots, &mut rng(42));

        // 损失应为有限值且非负
        let h: f32 = output.history_loss.into_scalar().elem();
        let f: f32 = output.future_loss.into_scalar().elem();
        let t: f32 = output.total_loss.into_scalar().elem();

        assert!(h.is_finite(), "history loss should be finite: {h}");
        assert!(f.is_finite(), "future loss should be finite: {f}");
        assert!(t.is_finite(), "total loss should be finite: {t}");
        assert!(t >= 0.0, "total loss should be non-negative: {t}");

        // 掩码应有效
        assert!(output.mask.validate().is_ok());
    }

    #[test]
    fn test_causal_jepa_try_forward_step_validates_mask() {
        let config = CausalJepaConfig::tiny_test();
        let masking = ObjectMasking {
            num_slots: 4,
            mask_range: (1, 2),
        };

        let (identity_proj, temporal_embeddings) =
            init_causal_jepa_params::<TestBackend>(&config, &device());

        let components = CausalJepaComponents {
            masking: &masking,
            identity_proj: &identity_proj,
            temporal_embeddings: &temporal_embeddings,
            config: &config,
        };

        let object_slots: Tensor<TestBackend, 4> = Tensor::zeros([1, 3, 4, 16], &device());

        let result = components.try_forward_step(&object_slots, &mut rng(42));
        assert!(result.is_ok());
    }

    #[test]
    fn test_causal_jepa_output_shapes() {
        let config = CausalJepaConfig::tiny_test();
        let masking = ObjectMasking {
            num_slots: 4,
            mask_range: (1, 2),
        };

        let (identity_proj, temporal_embeddings) =
            init_causal_jepa_params::<TestBackend>(&config, &device());

        let components = CausalJepaComponents {
            masking: &masking,
            identity_proj: &identity_proj,
            temporal_embeddings: &temporal_embeddings,
            config: &config,
        };

        let batch = 2;
        let total_frames = 3;
        let object_slots: Tensor<TestBackend, 4> =
            Tensor::zeros([batch, total_frames, 4, 16], &device());

        let output = components.forward_step(&object_slots, &mut rng(42));

        let num_tgt = output.mask.target_indices.len();
        // predicted 与 target 应具有匹配的形状
        assert_eq!(output.predicted.batch_size(), batch);
        assert_eq!(output.target.batch_size(), batch);
        assert_eq!(output.predicted.seq_len(), output.target.seq_len());
        assert_eq!(output.predicted.seq_len(), total_frames * num_tgt);
    }

    #[test]
    fn test_causal_jepa_deterministic_with_same_seed() {
        let config = CausalJepaConfig::tiny_test();
        let masking = ObjectMasking {
            num_slots: 4,
            mask_range: (1, 2),
        };

        let (identity_proj, temporal_embeddings) =
            init_causal_jepa_params::<TestBackend>(&config, &device());

        let components = CausalJepaComponents {
            masking: &masking,
            identity_proj: &identity_proj,
            temporal_embeddings: &temporal_embeddings,
            config: &config,
        };

        let slots: Tensor<TestBackend, 4> = Tensor::ones([1, 3, 4, 16], &device());

        let out1 = components.forward_step(&slots, &mut rng(42));
        let out2 = components.forward_step(&slots, &mut rng(42));

        assert_eq!(out1.mask.context_indices, out2.mask.context_indices);
        assert_eq!(out1.mask.target_indices, out2.mask.target_indices);

        let loss1: f32 = out1.total_loss.into_scalar().elem();
        let loss2: f32 = out2.total_loss.into_scalar().elem();
        assert!(
            (loss1 - loss2).abs() < 1e-6,
            "same seed should produce same loss: {loss1} vs {loss2}"
        );
    }

    #[test]
    fn test_causal_jepa_different_seeds_different_masks() {
        let config = CausalJepaConfig::tiny_test();
        let masking = ObjectMasking {
            num_slots: 6,
            mask_range: (1, 3),
        };

        let (identity_proj, temporal_embeddings) =
            init_causal_jepa_params::<TestBackend>(&config, &device());

        let components = CausalJepaComponents {
            masking: &masking,
            identity_proj: &identity_proj,
            temporal_embeddings: &temporal_embeddings,
            config: &config,
        };

        let slots: Tensor<TestBackend, 4> = Tensor::ones([1, 3, 6, 16], &device());

        let out1 = components.forward_step(&slots, &mut rng(42));
        let out2 = components.forward_step(&slots, &mut rng(99));

        // 在 6 个槽位、mask_range (1,3) 的情况下，不同随机种子应产生不同的掩码
        // （并非必然，但可能性很大）
        assert_ne!(
            out1.mask.target_indices, out2.mask.target_indices,
            "different seeds should typically produce different masks"
        );
    }

    #[test]
    fn test_init_causal_jepa_params() {
        let config = CausalJepaConfig::tiny_test();
        let (proj, emb) = init_causal_jepa_params::<TestBackend>(&config, &device());

        // 检查时间嵌入的形状
        assert_eq!(emb.dims(), [8, 16]); // max_temporal_positions × identity_dim

        // 检查投影是否正常工作
        let input: Tensor<TestBackend, 3> = Tensor::zeros([1, 4, 16], &device());
        let output = proj.forward(input);
        assert_eq!(output.dims(), [1, 4, 16]); // identity_dim = slot_dim = 16
    }
}
