//! JEPA 的预测器 trait。
//!
//! 预测器是 JEPA 的*生成*组件。给定上下文编码器的输出与一组目标位置，
//! 它预测目标编码器在这些位置上会产生的输出。
//!
//! ```text
//! context representation ──┐
//!                          ▼
//!                    ┌────────────┐
//!    target_pos ────►│  Predictor │──► predicted target representation
//!    z (optional) ──►│            │
//!                    └────────────┘
//! ```
//!
//! 在 I-JEPA 与 V-JEPA 中，预测器是一个窄 Transformer，它从可学习的预测
//! token 交叉注意力到上下文。可选的潜变量 `z` 支持随机（基于能量的）
//! 预测，使模型能够刻画多模态不确定性。
//!
//! 度量预测质量的函数见 [`crate::energy`]。

use burn::tensor::{backend::Backend, Tensor};

use crate::types::Representation;

/// JEPA 预测器的 trait。
///
/// 预测器接收上下文编码器的输出，并预测目标编码器在指定位置上的输出。
/// 这是 JEPA 的核心生成组件——在标准 JEPA 循环中唯一使用梯度训练的部分。
///
/// 具体实现：
/// - [`jepa_vision::TransformerPredictor`](../../jepa_vision/image/struct.TransformerPredictor.html) — 窄交叉注意力预测器（I-JEPA / V-JEPA）
///
/// # 类型参数
///
/// - `B` — burn 后端
pub trait Predictor<B: Backend> {
    /// 根据上下文表示预测目标表示。
    ///
    /// # 参数
    /// * `context` - 来自上下文编码器的表示。形状：`[batch, ctx_seq_len, embed_dim]`
    /// * `target_positions` - 待预测目标 token 的位置。形状：`[batch, num_targets]`
    /// * `latent` - 用于随机预测的可选潜变量 z。形状：`[batch, latent_dim]`
    ///
    /// # 返回值
    /// 目标位置上的预测表示。形状：`[batch, num_targets, embed_dim]`
    fn predict(
        &self,
        context: &Representation<B>,
        target_positions: &Tensor<B, 2>,
        latent: Option<&Tensor<B, 2>>,
    ) -> Representation<B>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Tensor;
    use burn_ndarray::NdArray;

    type TestBackend = NdArray<f32>;

    /// 用于测试的简单预测器，返回全零。
    struct ZeroPredictor {
        embed_dim: usize,
    }

    impl Predictor<TestBackend> for ZeroPredictor {
        fn predict(
            &self,
            _context: &Representation<TestBackend>,
            target_positions: &Tensor<TestBackend, 2>,
            _latent: Option<&Tensor<TestBackend, 2>>,
        ) -> Representation<TestBackend> {
            let [batch, num_targets] = target_positions.dims();
            let device = target_positions.device();
            Representation::new(Tensor::zeros([batch, num_targets, self.embed_dim], &device))
        }
    }

    #[test]
    fn test_predictor_trait_is_implementable() {
        let predictor = ZeroPredictor { embed_dim: 64 };
        let device = burn_ndarray::NdArrayDevice::Cpu;
        let context = Representation::new(Tensor::zeros([2, 8, 64], &device));
        let target_pos: Tensor<TestBackend, 2> = Tensor::zeros([2, 4], &device);
        let predicted = predictor.predict(&context, &target_pos, None);
        assert_eq!(predicted.batch_size(), 2);
        assert_eq!(predicted.seq_len(), 4);
        assert_eq!(predicted.embed_dim(), 64);
    }

    #[test]
    fn test_predictor_with_latent() {
        let predictor = ZeroPredictor { embed_dim: 64 };
        let device = burn_ndarray::NdArrayDevice::Cpu;
        let context = Representation::new(Tensor::zeros([2, 8, 64], &device));
        let target_pos: Tensor<TestBackend, 2> = Tensor::zeros([2, 4], &device);
        let latent: Tensor<TestBackend, 2> = Tensor::zeros([2, 16], &device);
        let predicted = predictor.predict(&context, &target_pos, Some(&latent));
        assert_eq!(predicted.batch_size(), 2);
        assert_eq!(predicted.seq_len(), 4);
    }
}
