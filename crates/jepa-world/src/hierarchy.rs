//! 用于多尺度预测的分层（hierarchical）JEPA（H-JEPA）。
//!
//! H-JEPA 堆叠多个 JEPA 层级，每层在不同的时间和空间抽象尺度上运行：
//!
//! ```text
//! Level 2 (coarsest) ─── stride 24 ──── long-horizon plans
//! Level 1             ─── stride 6  ──── medium-horizon
//! Level 0 (finest)    ─── stride 2  ──── short-horizon, detailed
//! ```
//!
//! 更高层级以更粗的空间分辨率在更长的时间范围上预测。第 *k* 层的
//! 有效时间步长是所有截至并包含第 *k* 层步长的乘积。

use burn::tensor::backend::Backend;

use jepa_core::types::Representation;
use jepa_core::{Encoder, Predictor};

/// H-JEPA 层级中的单个层级。
///
/// 每个层级拥有自己的编码器（encoder）和预测器，并在特定的时间步长和
/// 空间分辨率上运行。
pub struct JepaLevel<B: Backend> {
    /// 本层的编码器。
    pub encoder: Box<dyn Encoder<B, Input = Representation<B>>>,
    /// 本层的预测器。
    pub predictor: Box<dyn Predictor<B>>,
    /// 时间抽象因子。
    /// 本层的一个步对应多少个低层步。
    pub temporal_stride: usize,
}

/// 具有多个抽象层级的分层 JEPA。
///
/// 通过一叠 JEPA 层级处理表示，每个层级在逐渐变粗的时间和
/// 空间尺度上运行。
///
/// # 示例
///
/// ```
/// use jepa_world::hierarchy::HierarchicalJepa;
/// use burn_ndarray::NdArray;
///
/// type B = NdArray<f32>;
///
/// // An empty hierarchy is valid (zero levels)
/// let hjepa = HierarchicalJepa::<B>::new(vec![]);
/// assert_eq!(hjepa.num_levels(), 0);
/// ```
pub struct HierarchicalJepa<B: Backend> {
    /// JEPA 层级栈，从最细（索引 0）到最粗。
    pub levels: Vec<JepaLevel<B>>,
}

impl<B: Backend> HierarchicalJepa<B> {
    /// 使用给定层级创建新的分层 JEPA。
    pub fn new(levels: Vec<JepaLevel<B>>) -> Self {
        Self { levels }
    }

    /// 获取层级数量。
    pub fn num_levels(&self) -> usize {
        self.levels.len()
    }

    /// 通过层级的所有层编码输入。
    ///
    /// 返回每一层的表示，从最细到最粗。
    ///
    /// # 参数
    /// * `input` - 输入表示（通常来自基础编码器）
    ///
    /// # 返回
    /// 表示向量，每个层级一个
    pub fn encode_all_levels(&self, input: &Representation<B>) -> Vec<Representation<B>> {
        let mut representations = Vec::with_capacity(self.levels.len());
        let mut current = input.clone();

        for level in &self.levels {
            let repr = level.encoder.encode(&current);
            representations.push(repr.clone());
            current = repr;
        }

        representations
    }

    /// 获取特定层级的时间步长。
    ///
    /// 有效步长是所有截至并包含给定层级步长的乘积。
    ///
    /// # Panics（恐慌）
    ///
    /// 若 `level_idx >= self.num_levels()` 则会恐慌。当索引来自
    /// 调用者控制的输入时，请使用
    /// [`try_effective_stride`](Self::try_effective_stride)。
    pub fn effective_stride(&self, level_idx: usize) -> usize {
        self.try_effective_stride(level_idx).unwrap_or_else(|e| {
            panic!("{e}");
        })
    }

    /// 获取特定层级的时间步长，若索引越界则返回错误。
    pub fn try_effective_stride(&self, level_idx: usize) -> Result<usize, HierarchyError> {
        if level_idx >= self.levels.len() {
            return Err(HierarchyError::LevelOutOfBounds {
                index: level_idx,
                num_levels: self.levels.len(),
            });
        }
        Ok(self.levels[..=level_idx]
            .iter()
            .map(|l| l.temporal_stride)
            .product())
    }
}

/// 层级操作产生的错误。
#[derive(Debug, thiserror::Error)]
pub enum HierarchyError {
    #[error("level index {index} out of bounds for hierarchy with {num_levels} levels")]
    LevelOutOfBounds { index: usize, num_levels: usize },
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Tensor;
    use burn_ndarray::NdArray;

    type TestBackend = NdArray<f32>;

    fn device() -> burn_ndarray::NdArrayDevice {
        burn_ndarray::NdArrayDevice::Cpu
    }

    /// 用于测试层级的恒等编码器。
    struct IdentityHierarchyEncoder {
        dim: usize,
    }

    impl Encoder<TestBackend> for IdentityHierarchyEncoder {
        type Input = Representation<TestBackend>;

        fn encode(&self, input: &Self::Input) -> Representation<TestBackend> {
            input.clone()
        }

        fn embed_dim(&self) -> usize {
            self.dim
        }
    }

    /// 用于测试层级的零预测器。
    struct ZeroPredictorH {
        embed_dim: usize,
    }

    impl Predictor<TestBackend> for ZeroPredictorH {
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

    fn make_level(dim: usize, stride: usize) -> JepaLevel<TestBackend> {
        JepaLevel {
            encoder: Box::new(IdentityHierarchyEncoder { dim }),
            predictor: Box::new(ZeroPredictorH { embed_dim: dim }),
            temporal_stride: stride,
        }
    }

    #[test]
    fn test_hierarchy_num_levels() {
        let hjepa = HierarchicalJepa::new(vec![
            make_level(64, 1),
            make_level(64, 2),
            make_level(64, 4),
        ]);
        assert_eq!(hjepa.num_levels(), 3);
    }

    #[test]
    fn test_hierarchy_encode_all_levels() {
        let hjepa = HierarchicalJepa::new(vec![make_level(32, 1), make_level(32, 2)]);

        let input = Representation::new(Tensor::ones([1, 8, 32], &device()));
        let reprs = hjepa.encode_all_levels(&input);

        assert_eq!(reprs.len(), 2);
        assert_eq!(reprs[0].seq_len(), 8);
        assert_eq!(reprs[1].seq_len(), 8); // 恒等编码器保持形状
    }

    #[test]
    #[should_panic(expected = "level index 3 out of bounds")]
    fn test_effective_stride_out_of_bounds() {
        let hjepa = HierarchicalJepa::new(vec![
            make_level(64, 2),
            make_level(64, 3),
            make_level(64, 4),
        ]);
        let _ = hjepa.effective_stride(3);
    }

    #[test]
    fn test_effective_stride() {
        let hjepa = HierarchicalJepa::new(vec![
            make_level(64, 2),
            make_level(64, 3),
            make_level(64, 4),
        ]);

        assert_eq!(hjepa.effective_stride(0), 2);
        assert_eq!(hjepa.effective_stride(1), 6); // 2 * 3
        assert_eq!(hjepa.effective_stride(2), 24); // 2 * 3 * 4
    }
}
