//! JEPA 的编码器 trait。
//!
//! 编码器将原始输入（图像、视频或已嵌入的 token）映射为嵌入空间中的
//! [`Representation`]。
//!
//! 在 JEPA 训练循环中同时存在两个编码器实例：
//!
//! | 角色 | 梯度 | 权重更新 |
//! |------|-----------|---------------|
//! | 上下文编码器（θ） | 有 | 反向传播 |
//! | 目标编码器（ξ） | 无 | θ 的 EMA（见 [`crate::ema::Ema`]） |
//!
//! 两者共享相同架构。这种非对称更新规则
//! （对目标应用 EMA）正是防止坍缩的原因。

use burn::tensor::backend::Backend;

use crate::types::Representation;

/// JEPA 编码器的 trait。
///
/// 编码器将原始输入映射为形状
/// `[batch, seq_len, embed_dim]` 的 [`Representation`]。具体实现包括：
///
/// - [`jepa_vision::VitEncoder`](../../jepa_vision/vit/struct.VitEncoder.html) — 用于图像的视觉 Transformer
/// - [`jepa_vision::VitVideoEncoder`](../../jepa_vision/video/struct.VitVideoEncoder.html) — 用于视频的视觉 Transformer
///
/// # 类型参数
///
/// - `B` — burn 后端（如 `NdArray`、`Wgpu`、`Tch`）
///
/// # 关联类型
///
/// - `Input` — 该编码器接受的原始输入类型。对于视觉
///   编码器，通常是 `Tensor<B, 4>`（图像）或
///   `Tensor<B, 5>`（视频）。更高层的包装器可接受
///   [`Representation<B>`]，以便层次结构中的各层级能够串联。
pub trait Encoder<B: Backend> {
    /// 该编码器接受的输入类型。
    type Input;

    /// 将输入编码为表示。
    ///
    /// # 参数
    /// * `input` - 要编码的原始输入
    ///
    /// # 返回值
    /// 形状为 `[batch, seq_len, embed_dim]` 的 [`Representation`]
    fn encode(&self, input: &Self::Input) -> Representation<B>;

    /// 获取输出的嵌入维度。
    fn embed_dim(&self) -> usize;
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Tensor;
    use burn_ndarray::NdArray;

    type TestBackend = NdArray<f32>;

    /// 用于测试 trait 定义的简单编码器。
    struct IdentityEncoder {
        dim: usize,
    }

    impl Encoder<TestBackend> for IdentityEncoder {
        type Input = Tensor<TestBackend, 3>;

        fn encode(&self, input: &Self::Input) -> Representation<TestBackend> {
            Representation::new(input.clone())
        }

        fn embed_dim(&self) -> usize {
            self.dim
        }
    }

    #[test]
    fn test_encoder_trait_is_implementable() {
        let encoder = IdentityEncoder { dim: 64 };
        let device = burn_ndarray::NdArrayDevice::Cpu;
        let input: Tensor<TestBackend, 3> = Tensor::zeros([2, 8, 64], &device);
        let repr = encoder.encode(&input);
        assert_eq!(repr.batch_size(), 2);
        assert_eq!(repr.seq_len(), 8);
        assert_eq!(repr.embed_dim(), 64);
        assert_eq!(encoder.embed_dim(), 64);
    }
}
