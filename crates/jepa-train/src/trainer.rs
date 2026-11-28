//! JEPA 训练步编排。
//!
//! [`JepaComponents`] 打包全部 JEPA 组件（编码器、预测器、
//! 能量函数、正则化器、掩码）并暴露
//! [`forward_step`](JepaComponents::forward_step) /
//! [`try_forward_step`](JepaComponents::try_forward_step)，用于运行
//! 完整的前向传播并返回分解后的损失项。
//!
//! **编码后掩码（Post-encoder masking）：** 由于 [`Encoder::Input`] 是不透明的，
//! 该编排器在编码*之后*才过滤 token。若需要严格的编码前掩码，
//! 请使用 `jepa-vision` 中的模态专用辅助函数。

use burn::tensor::{backend::Backend, Tensor, TensorData};

use jepa_core::collapse::CollapseRegularizer;
use jepa_core::ema::Ema;
use jepa_core::energy::EnergyFn;
use jepa_core::masking::MaskingStrategy;
use jepa_core::types::{Energy, InputShape, MaskError, MaskSpec, Representation};
use jepa_core::{Encoder, Predictor};

use crate::schedule::LrSchedule;

/// JEPA 前向传播的输出（反向传播之前）。
///
/// 包含分解后的损失项，供调用方用于梯度计算与日志记录。
#[derive(Debug)]
pub struct JepaForwardOutput<B: Backend> {
    /// 预测能量（主损失信号）。形状：`[1]`
    pub energy: Energy<B>,
    /// 防止坍缩的正则化损失。形状：`[1]`
    pub regularization: Tensor<B, 1>,
    /// 总损失（能量 + 加权正则化）。形状：`[1]`
    pub total_loss: Tensor<B, 1>,
    /// 本步使用的掩码（用于日志记录/调试）。
    pub mask: MaskSpec,
    /// 预测的目标表示。
    pub predicted: Representation<B>,
    /// 实际的目标表示（来自目标编码器，已分离）。
    pub target: Representation<B>,
}

/// 由 [`JepaComponents::try_forward_step`] 返回的错误。
#[derive(Debug, thiserror::Error)]
pub enum JepaForwardError {
    #[error(transparent)]
    InvalidMask(#[from] MaskError),
}

/// 打包训练步所需的全部 JEPA 组件。
///
/// 该结构借用执行单次 JEPA 前向传播所需的模型组件与配置。
/// 使用结构体可避免函数参数过多。
pub struct JepaComponents<'a, B, E, P, EF, CR, M>
where
    B: Backend,
    E: Encoder<B>,
    P: Predictor<B>,
    EF: EnergyFn<B>,
    CR: CollapseRegularizer<B>,
    M: MaskingStrategy,
{
    /// 上下文编码器（通过梯度下降训练）。
    pub context_encoder: &'a E,
    /// 目标编码器（通过 EMA 更新，而非梯度）。
    pub target_encoder: &'a E,
    /// 预测器网络。
    pub predictor: &'a P,
    /// 用于衡量预测质量的能量函数。
    pub energy_fn: &'a EF,
    /// 坍缩防止正则化器。
    pub regularizer: &'a CR,
    /// 用于生成上下文/目标划分的掩码策略。
    pub masking: &'a M,
    /// 正则化损失项的权重。
    pub reg_weight: f64,
    /// 后端类型的标记。
    _backend: std::marker::PhantomData<B>,
}

impl<'a, B, E, P, EF, CR, M> JepaComponents<'a, B, E, P, EF, CR, M>
where
    B: Backend,
    E: Encoder<B>,
    P: Predictor<B>,
    EF: EnergyFn<B>,
    CR: CollapseRegularizer<B>,
    M: MaskingStrategy,
{
    /// 创建一组新的 JEPA 训练组件。
    pub fn new(
        context_encoder: &'a E,
        target_encoder: &'a E,
        predictor: &'a P,
        energy_fn: &'a EF,
        regularizer: &'a CR,
        masking: &'a M,
        reg_weight: f64,
    ) -> Self {
        Self {
            context_encoder,
            target_encoder,
            predictor,
            energy_fn,
            regularizer,
            masking,
            reg_weight,
            _backend: std::marker::PhantomData,
        }
    }

    /// 执行单次 JEPA 训练步的前向传播。
    ///
    /// 编排完整的 JEPA 训练流水线：
    /// 1. 生成掩码，将输入划分为上下文/目标
    /// 2. 用上下文编码器编码上下文（梯度可流过）
    /// 3. 用目标编码器编码目标（不更新梯度 —— 仅 EMA）
    /// 4. 使用预测器从上下文预测目标表示
    /// 5. 计算预测目标与实际目标之间的能量（预测损失）
    /// 6. 计算坍缩防止正则化损失
    /// 7. 合并为总损失
    ///
    /// 该辅助函数是对严格 JEPA 掩码语义的近似：
    /// 在收集上下文切片之前，上下文编码器仍会看到完整的 token 序列。
    /// 当隐藏 token 的隔离性很重要时，请优先使用编码器专用的严格辅助函数。
    ///
    /// # Panics
    ///
    /// 若配置的掩码策略产生无效掩码则会 panic。当掩码策略或输入形状
    /// 由调用方控制时，请使用 [`JepaComponents::try_forward_step`]。
    ///
    /// 调用方负责：
    /// - 对 `total_loss` 运行反向传播
    /// - 推进优化器
    /// - 执行目标编码器的 EMA 更新
    pub fn forward_step(
        &self,
        input: &E::Input,
        input_shape: &InputShape,
        rng: &mut impl rand::Rng,
    ) -> JepaForwardOutput<B> {
        self.try_forward_step(input, input_shape, rng).expect(
            "JepaComponents::forward_step failed — masking strategy produced an invalid \
                 mask; use try_forward_step for error handling",
        )
    }

    /// 执行单次 JEPA 训练步，并对掩码进行类型化校验。
    pub fn try_forward_step(
        &self,
        input: &E::Input,
        input_shape: &InputShape,
        rng: &mut impl rand::Rng,
    ) -> Result<JepaForwardOutput<B>, JepaForwardError> {
        // 1. 生成并校验掩码
        let mask = self.masking.generate_mask(input_shape, rng);
        mask.validate()?;

        // 2. 用上下文编码器编码完整输入（梯度可流过）。
        //    通用编码器 trait 不允许训练器在编码器注意力运行前移除被掩码的
        //    token，因此该编排层在编码后立即过滤 token。当严格 JEPA 语义
        //    很重要时，编码器专用的训练代码应优先采用编码前掩码。
        let context_repr = self.context_encoder.encode(input);
        let context_slice = context_repr.gather(&mask.context_indices);

        // 3. 用目标编码器编码完整输入（不更新梯度）。
        //    梯度分离（detach）由调用方通过 burn 的自动微分负责。
        let target_repr = self.target_encoder.encode(input);
        let target_slice = target_repr.gather(&mask.target_indices);

        // 4. 根据上下文预测目标表示
        let batch = context_slice.batch_size();
        let num_targets = mask.target_indices.len();
        let device = context_slice.embeddings.device();
        let target_positions = target_positions_tensor::<B>(&mask.target_indices, batch, &device);

        let predicted = self
            .predictor
            .predict(&context_slice, &target_positions, None);

        // 5. 计算能量（预测损失）
        let energy = self.energy_fn.compute(&predicted, &target_slice);

        // 6. 计算坍缩防止正则化
        //    为 VICReg 展平为 [batch * seq_len, embed_dim]
        let embed_dim = target_slice.embed_dim();
        let pred_flat = predicted
            .embeddings
            .clone()
            .reshape([batch * num_targets, embed_dim]);
        let target_flat = target_slice
            .embeddings
            .clone()
            .reshape([batch * num_targets, embed_dim]);
        let regularization = self.regularizer.loss(&pred_flat, &target_flat);

        // 7. 合并损失
        let total_loss = energy.value.clone() + regularization.clone() * self.reg_weight;

        Ok(JepaForwardOutput {
            energy,
            regularization,
            total_loss,
            mask,
            predicted,
            target: target_slice,
        })
    }
}

/// 已完成训练步的元数据（在优化器步进 + EMA 更新之后）。
#[derive(Debug, Clone)]
pub struct StepReport {
    /// 训练步编号。
    pub step: usize,
    /// 能量（预测损失）值。
    pub energy: f64,
    /// 正则化损失值。
    pub regularization: f64,
    /// 总损失值。
    pub total_loss: f64,
    /// 本步使用的学习率。
    pub learning_rate: f64,
    /// 本步使用的 EMA 动量。
    pub ema_momentum: f64,
    /// 掩码比例（作为目标被掩码的 token 占比）。
    pub mask_ratio: f64,
}

/// 计算给定步的学习率与 EMA 动量。
///
/// 供训练循环查询调度值的便捷函数。
pub fn schedule_values(lr_schedule: &dyn LrSchedule, ema: &Ema, step: usize) -> (f64, f64) {
    (lr_schedule.get_lr(step), ema.get_momentum(step))
}

fn target_positions_tensor<B: Backend>(
    indices: &[usize],
    batch: usize,
    device: &B::Device,
) -> Tensor<B, 2> {
    let num_targets = indices.len();
    let mut position_data = Vec::with_capacity(batch * num_targets);
    for _ in 0..batch {
        position_data.extend(indices.iter().map(|&index| index as f32));
    }

    Tensor::from_floats(TensorData::new(position_data, [batch, num_targets]), device)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::ElementConversion;
    use burn_ndarray::NdArray;
    use rand::SeedableRng;

    use jepa_core::collapse::VICReg;
    use jepa_core::energy::L2Energy;
    use jepa_core::masking::BlockMasking;

    type TestBackend = NdArray<f32>;

    fn device() -> burn_ndarray::NdArrayDevice {
        burn_ndarray::NdArrayDevice::Cpu
    }

    /// 用于测试训练步的简单编码器。
    struct TestEncoder {
        embed_dim: usize,
    }

    impl Encoder<TestBackend> for TestEncoder {
        type Input = Tensor<TestBackend, 4>;

        fn encode(&self, input: &Self::Input) -> Representation<TestBackend> {
            let [batch, _c, h, w] = input.dims();
            let seq_len = h * w;
            Representation::new(Tensor::ones(
                [batch, seq_len, self.embed_dim],
                &input.device(),
            ))
        }

        fn embed_dim(&self) -> usize {
            self.embed_dim
        }
    }

    /// 用于测试的简单预测器。
    struct TestPredictor {
        embed_dim: usize,
    }

    impl Predictor<TestBackend> for TestPredictor {
        fn predict(
            &self,
            _context: &Representation<TestBackend>,
            target_positions: &Tensor<TestBackend, 2>,
            _latent: Option<&Tensor<TestBackend, 2>>,
        ) -> Representation<TestBackend> {
            let [batch, num_targets] = target_positions.dims();
            Representation::new(Tensor::ones(
                [batch, num_targets, self.embed_dim],
                &target_positions.device(),
            ))
        }
    }

    struct PositionAwarePredictor;

    impl Predictor<TestBackend> for PositionAwarePredictor {
        fn predict(
            &self,
            _context: &Representation<TestBackend>,
            target_positions: &Tensor<TestBackend, 2>,
            _latent: Option<&Tensor<TestBackend, 2>>,
        ) -> Representation<TestBackend> {
            let [batch, num_targets] = target_positions.dims();
            Representation::new(target_positions.clone().reshape([batch, num_targets, 1]))
        }
    }

    struct FixedMasking {
        mask: MaskSpec,
    }

    impl MaskingStrategy for FixedMasking {
        fn generate_mask(&self, _shape: &InputShape, _rng: &mut impl rand::Rng) -> MaskSpec {
            self.mask.clone()
        }
    }

    fn make_components<'a>(
        context_encoder: &'a TestEncoder,
        target_encoder: &'a TestEncoder,
        predictor: &'a TestPredictor,
        energy_fn: &'a L2Energy,
        regularizer: &'a VICReg,
        masking: &'a BlockMasking,
        reg_weight: f64,
    ) -> JepaComponents<'a, TestBackend, TestEncoder, TestPredictor, L2Energy, VICReg, BlockMasking>
    {
        JepaComponents::new(
            context_encoder,
            target_encoder,
            predictor,
            energy_fn,
            regularizer,
            masking,
            reg_weight,
        )
    }

    #[test]
    fn test_jepa_forward_step_runs() {
        let embed_dim = 16;
        let context_encoder = TestEncoder { embed_dim };
        let target_encoder = TestEncoder { embed_dim };
        let predictor = TestPredictor { embed_dim };
        let energy_fn = L2Energy;
        let regularizer = VICReg::default();
        let masking = BlockMasking {
            num_targets: 2,
            target_scale: (0.15, 0.3),
            target_aspect_ratio: (0.75, 1.5),
        };

        let components = make_components(
            &context_encoder,
            &target_encoder,
            &predictor,
            &energy_fn,
            &regularizer,
            &masking,
            1.0,
        );

        let input: Tensor<TestBackend, 4> = Tensor::ones([2, 1, 4, 4], &device());
        let input_shape = InputShape::Image {
            height: 4,
            width: 4,
        };

        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);
        let output = components.forward_step(&input, &input_shape, &mut rng);

        // 能量应为有限值
        let energy_val: f32 = output.energy.value.into_scalar().elem();
        assert!(
            energy_val.is_finite(),
            "energy should be finite: {energy_val}"
        );

        // 正则化应为有限值
        let reg_val: f32 = output.regularization.into_scalar().elem();
        assert!(
            reg_val.is_finite(),
            "regularization should be finite: {reg_val}"
        );

        // 总损失应为有限值
        let total_val: f32 = output.total_loss.into_scalar().elem();
        assert!(
            total_val.is_finite(),
            "total loss should be finite: {total_val}"
        );

        // 掩码应有效
        assert!(output.mask.validate().is_ok());
    }

    #[test]
    fn test_jepa_forward_step_passes_real_target_positions() {
        let embed_dim = 1;
        let context_encoder = TestEncoder { embed_dim };
        let target_encoder = TestEncoder { embed_dim };
        let predictor = PositionAwarePredictor;
        let energy_fn = L2Energy;
        let regularizer = VICReg::default();
        let masking = FixedMasking {
            mask: MaskSpec {
                context_indices: vec![0, 2],
                target_indices: vec![1, 3],
                total_tokens: 4,
            },
        };

        let components = JepaComponents::new(
            &context_encoder,
            &target_encoder,
            &predictor,
            &energy_fn,
            &regularizer,
            &masking,
            0.0,
        );

        let input: Tensor<TestBackend, 4> = Tensor::ones([1, 1, 2, 2], &device());
        let input_shape = InputShape::Image {
            height: 2,
            width: 2,
        };

        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(7);
        let output = components.forward_step(&input, &input_shape, &mut rng);
        let values: Vec<f32> = output.predicted.embeddings.into_data().to_vec().unwrap();

        assert_eq!(values.len(), 2);
        assert!((values[0] - 1.0).abs() < 1e-6);
        assert!((values[1] - 3.0).abs() < 1e-6);
    }

    #[test]
    fn test_jepa_try_forward_step_rejects_invalid_mask() {
        let embed_dim = 8;
        let context_encoder = TestEncoder { embed_dim };
        let target_encoder = TestEncoder { embed_dim };
        let predictor = TestPredictor { embed_dim };
        let energy_fn = L2Energy;
        let regularizer = VICReg::default();
        let masking = FixedMasking {
            mask: MaskSpec {
                context_indices: vec![],
                target_indices: vec![0],
                total_tokens: 4,
            },
        };

        let components = JepaComponents::new(
            &context_encoder,
            &target_encoder,
            &predictor,
            &energy_fn,
            &regularizer,
            &masking,
            0.0,
        );
        let input: Tensor<TestBackend, 4> = Tensor::ones([1, 1, 2, 2], &device());
        let input_shape = InputShape::Image {
            height: 2,
            width: 2,
        };
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(3);

        let err = components
            .try_forward_step(&input, &input_shape, &mut rng)
            .unwrap_err();
        assert!(matches!(
            err,
            JepaForwardError::InvalidMask(MaskError::EmptyContext)
        ));
    }

    #[test]
    fn test_jepa_forward_step_energy_is_non_negative() {
        let embed_dim = 8;
        let context_encoder = TestEncoder { embed_dim };
        let target_encoder = TestEncoder { embed_dim };
        let predictor = TestPredictor { embed_dim };
        let energy_fn = L2Energy;
        let regularizer = VICReg::default();
        let masking = BlockMasking {
            num_targets: 1,
            target_scale: (0.1, 0.3),
            target_aspect_ratio: (0.5, 2.0),
        };

        let components = make_components(
            &context_encoder,
            &target_encoder,
            &predictor,
            &energy_fn,
            &regularizer,
            &masking,
            0.0,
        );

        let input: Tensor<TestBackend, 4> = Tensor::ones([1, 1, 4, 4], &device());
        let input_shape = InputShape::Image {
            height: 4,
            width: 4,
        };

        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(123);
        let output = components.forward_step(&input, &input_shape, &mut rng);

        let energy_val: f32 = output.energy.value.into_scalar().elem();
        assert!(
            energy_val >= 0.0,
            "L2 energy should be >= 0, got {energy_val}"
        );
    }

    #[test]
    fn test_jepa_forward_step_predicted_shape() {
        let embed_dim = 16;
        let context_encoder = TestEncoder { embed_dim };
        let target_encoder = TestEncoder { embed_dim };
        let predictor = TestPredictor { embed_dim };
        let energy_fn = L2Energy;
        let regularizer = VICReg::default();
        let masking = BlockMasking {
            num_targets: 2,
            target_scale: (0.15, 0.3),
            target_aspect_ratio: (0.75, 1.5),
        };

        let batch = 3;
        let components = make_components(
            &context_encoder,
            &target_encoder,
            &predictor,
            &energy_fn,
            &regularizer,
            &masking,
            1.0,
        );

        let input: Tensor<TestBackend, 4> = Tensor::ones([batch, 1, 4, 4], &device());
        let input_shape = InputShape::Image {
            height: 4,
            width: 4,
        };

        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(99);
        let output = components.forward_step(&input, &input_shape, &mut rng);

        assert_eq!(output.predicted.batch_size(), batch);
        assert_eq!(output.predicted.embed_dim(), embed_dim);
        assert_eq!(output.target.batch_size(), batch);
        assert_eq!(output.target.embed_dim(), embed_dim);
        assert_eq!(output.predicted.seq_len(), output.target.seq_len());
    }

    #[test]
    fn test_schedule_values() {
        use crate::schedule::WarmupCosineSchedule;

        let lr_schedule = WarmupCosineSchedule::new(1e-3, 1000, 10000);
        let ema = Ema::with_cosine_schedule(0.996, 10000);

        let (lr, momentum) = schedule_values(&lr_schedule, &ema, 0);
        assert!(lr.abs() < 1e-10, "lr at step 0 should be ~0");
        assert!(
            (momentum - 0.996).abs() < 1e-6,
            "momentum at step 0 should be ~0.996"
        );

        let (lr, momentum) = schedule_values(&lr_schedule, &ema, 1000);
        assert!((lr - 1e-3).abs() < 1e-6, "lr at warmup end should be peak");
        assert!(momentum > 0.996, "momentum should increase over training");
    }

    #[test]
    fn test_jepa_forward_step_with_reg_weight_zero() {
        let embed_dim = 8;
        let context_encoder = TestEncoder { embed_dim };
        let target_encoder = TestEncoder { embed_dim };
        let predictor = TestPredictor { embed_dim };
        let energy_fn = L2Energy;
        let regularizer = VICReg::default();
        let masking = BlockMasking {
            num_targets: 1,
            target_scale: (0.1, 0.3),
            target_aspect_ratio: (0.5, 2.0),
        };

        let components = make_components(
            &context_encoder,
            &target_encoder,
            &predictor,
            &energy_fn,
            &regularizer,
            &masking,
            0.0,
        );

        let input: Tensor<TestBackend, 4> = Tensor::ones([1, 1, 4, 4], &device());
        let input_shape = InputShape::Image {
            height: 4,
            width: 4,
        };

        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(7);
        let output = components.forward_step(&input, &input_shape, &mut rng);

        // 当 reg_weight 为 0 时，总损失应等于能量
        let energy_val: f32 = output.energy.value.into_scalar().elem();
        let total_val: f32 = output.total_loss.into_scalar().elem();
        assert!(
            (energy_val - total_val).abs() < 1e-6,
            "with reg_weight=0, total should equal energy: {energy_val} vs {total_val}"
        );
    }

    #[test]
    fn test_jepa_forward_step_with_cosine_energy() {
        use jepa_core::energy::CosineEnergy;

        let embed_dim = 16;
        let context_encoder = TestEncoder { embed_dim };
        let target_encoder = TestEncoder { embed_dim };
        let predictor = TestPredictor { embed_dim };
        let energy_fn = CosineEnergy;
        let regularizer = VICReg::default();
        let masking = BlockMasking {
            num_targets: 2,
            target_scale: (0.15, 0.3),
            target_aspect_ratio: (0.75, 1.5),
        };

        let components = JepaComponents::new(
            &context_encoder,
            &target_encoder,
            &predictor,
            &energy_fn,
            &regularizer,
            &masking,
            1.0,
        );

        let input: Tensor<TestBackend, 4> = Tensor::ones([2, 1, 4, 4], &device());
        let input_shape = InputShape::Image {
            height: 4,
            width: 4,
        };

        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);
        let output = components.forward_step(&input, &input_shape, &mut rng);

        let energy_val: f32 = output.energy.value.into_scalar().elem();
        assert!(
            energy_val.is_finite(),
            "cosine energy should be finite: {energy_val}"
        );

        let total_val: f32 = output.total_loss.into_scalar().elem();
        assert!(
            total_val.is_finite(),
            "total loss with cosine energy should be finite: {total_val}"
        );
    }

    #[test]
    fn test_jepa_forward_step_with_smooth_l1_energy() {
        use jepa_core::energy::SmoothL1Energy;

        let embed_dim = 16;
        let context_encoder = TestEncoder { embed_dim };
        let target_encoder = TestEncoder { embed_dim };
        let predictor = TestPredictor { embed_dim };
        let energy_fn = SmoothL1Energy::new(1.0);
        let regularizer = VICReg::default();
        let masking = BlockMasking {
            num_targets: 2,
            target_scale: (0.15, 0.3),
            target_aspect_ratio: (0.75, 1.5),
        };

        let components = JepaComponents::new(
            &context_encoder,
            &target_encoder,
            &predictor,
            &energy_fn,
            &regularizer,
            &masking,
            1.0,
        );

        let input: Tensor<TestBackend, 4> = Tensor::ones([2, 1, 4, 4], &device());
        let input_shape = InputShape::Image {
            height: 4,
            width: 4,
        };

        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);
        let output = components.forward_step(&input, &input_shape, &mut rng);

        let energy_val: f32 = output.energy.value.into_scalar().elem();
        assert!(
            energy_val.is_finite(),
            "smooth L1 energy should be finite: {energy_val}"
        );
        assert!(
            energy_val >= 0.0,
            "smooth L1 energy should be non-negative: {energy_val}"
        );
    }

    #[test]
    fn test_jepa_forward_step_with_barlow_twins_regularizer() {
        use jepa_core::collapse::BarlowTwins;

        let embed_dim = 16;
        let context_encoder = TestEncoder { embed_dim };
        let target_encoder = TestEncoder { embed_dim };
        let predictor = TestPredictor { embed_dim };
        let energy_fn = L2Energy;
        let regularizer = BarlowTwins::default();
        let masking = BlockMasking {
            num_targets: 2,
            target_scale: (0.15, 0.3),
            target_aspect_ratio: (0.75, 1.5),
        };

        let components = JepaComponents::new(
            &context_encoder,
            &target_encoder,
            &predictor,
            &energy_fn,
            &regularizer,
            &masking,
            1.0,
        );

        let input: Tensor<TestBackend, 4> = Tensor::ones([2, 1, 4, 4], &device());
        let input_shape = InputShape::Image {
            height: 4,
            width: 4,
        };

        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);
        let output = components.forward_step(&input, &input_shape, &mut rng);

        let total_val: f32 = output.total_loss.into_scalar().elem();
        assert!(
            total_val.is_finite(),
            "total loss with Barlow Twins should be finite: {total_val}"
        );
    }
}
