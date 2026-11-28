//! JEPA 的语义张量包装类型与核心数据类型。
//!
//! | 类型 | 形状 | 作用 |
//! |------|-------|------|
//! | [`Representation`] | `[B, S, D]` | 编码器/预测器输出，可带有效性掩码 |
//! | [`Energy`] | `[1]` | 表示空间中的标量距离（越低越好） |
//! | [`MaskSpec`] | — | 互不相交的上下文/目标索引划分 |
//! | [`InputShape`] | — | 二维图像或三维视频的图块（patch）网格维度 |
//! | [`MaskError`] | — | [`MaskSpec`] 的校验错误 |
//!
//! 所有承载张量的类型均对 `B: Backend` 泛型化。

use burn::tensor::{backend::Backend, Int, Tensor, TensorData};

/// 由编码器产生的表示。
///
/// 为张量赋予语义。表示是输入的压缩、抽象形式，在保留关键特征的同时丢弃
/// 无关细节。
///
/// 形状：`[batch_size, sequence_length, embed_dim]`
///
/// 可选的掩码张量指示哪些位置有效，从而支持变长序列与掩码操作。
#[derive(Debug, Clone)]
pub struct Representation<B: Backend> {
    /// 嵌入张量。形状：`[batch, seq_len, embed_dim]`
    pub embeddings: Tensor<B, 3>,
    /// 可选掩码，指示哪些位置有效。
    /// 形状：`[batch, seq_len]`。值为 1.0 表示有效，0.0 表示填充。
    pub mask: Option<Tensor<B, 2>>,
}

impl<B: Backend> Representation<B> {
    /// 从张量创建新的表示（不带掩码）。
    pub fn new(embeddings: Tensor<B, 3>) -> Self {
        Self {
            embeddings,
            mask: None,
        }
    }

    /// 创建带显式有效性掩码的新表示。
    ///
    /// # 参数
    /// * `embeddings` - 嵌入张量。形状：`[batch, seq_len, embed_dim]`
    /// * `mask` - 有效性掩码。形状：`[batch, seq_len]`。1.0 = 有效，0.0 = 填充。
    pub fn with_mask(embeddings: Tensor<B, 3>, mask: Tensor<B, 2>) -> Self {
        Self {
            embeddings,
            mask: Some(mask),
        }
    }

    /// 创建用于测试的随机表示。
    ///
    /// 生成的嵌入服从标准正态分布 N(0, 1)。
    ///
    /// # 参数
    /// * `shape` - `[batch, seq_len, embed_dim]`
    /// * `device` - 用于创建张量的设备
    pub fn random(shape: [usize; 3], device: &B::Device) -> Self {
        Self {
            embeddings: Tensor::random(shape, burn::tensor::Distribution::Normal(0.0, 1.0), device),
            mask: None,
        }
    }

    /// 创建用于测试的全零表示。
    ///
    /// # 参数
    /// * `shape` - `[batch, seq_len, embed_dim]`
    /// * `device` - 用于创建张量的设备
    pub fn zeros(shape: [usize; 3], device: &B::Device) -> Self {
        Self {
            embeddings: Tensor::zeros(shape, device),
            mask: None,
        }
    }

    /// 若该表示带有有效性掩码，则返回 `true`。
    pub fn has_mask(&self) -> bool {
        self.mask.is_some()
    }

    /// 获取批大小。
    pub fn batch_size(&self) -> usize {
        self.embeddings.dims()[0]
    }

    /// 获取序列长度（token/图块的数量）。
    pub fn seq_len(&self) -> usize {
        self.embeddings.dims()[1]
    }

    /// 获取嵌入维度。
    pub fn embed_dim(&self) -> usize {
        self.embeddings.dims()[2]
    }

    /// 从每个批次元素中按给定序列索引收集 token。
    ///
    /// 按索引提取 token 子集，生成 `seq_len = indices.len()` 的新表示。用于
    /// 依据 [`MaskSpec`] 提取上下文或目标 token。
    ///
    /// # 参数
    /// * `indices` - 要收集的 token 索引。必须全部小于 `self.seq_len()`。
    ///
    /// # 返回值
    /// 形状为 `[batch, indices.len(), embed_dim]` 的新表示。
    ///
    /// 若源表示带有有效性掩码，则收集后的表示会保留对应的掩码条目。
    pub fn gather(&self, indices: &[usize]) -> Self {
        let [batch, _seq_len, embed_dim] = self.embeddings.dims();
        let num_indices = indices.len();
        let device = self.embeddings.device();

        if num_indices == 0 {
            let embeddings = Tensor::zeros([batch, 0, embed_dim], &device);
            let mask = self
                .mask
                .as_ref()
                .map(|_| Tensor::zeros([batch, 0], &device));
            return Self { embeddings, mask };
        }

        let index_data: Vec<i64> = indices.iter().map(|&index| index as i64).collect();
        let index_tensor =
            Tensor::<B, 1, Int>::from_data(TensorData::new(index_data, [num_indices]), &device);

        let embeddings = self.embeddings.clone().select(1, index_tensor.clone());
        let mask = self
            .mask
            .as_ref()
            .map(|mask| mask.clone().select(1, index_tensor));

        Self { embeddings, mask }
    }
}

/// 度量两个表示之间相容性的能量标量。
///
/// 能量越低表示相容性越高（预测越好）。
/// 这是 JEPA 训练所最小化的核心量。
#[derive(Debug, Clone)]
pub struct Energy<B: Backend> {
    /// 能量值。形状：标量 `[1]`
    pub value: Tensor<B, 1>,
}

/// 规定哪些 token 属于上下文（可见）以及哪些属于目标（隐藏）。
///
/// 由 [`MaskingStrategy`](crate::masking::MaskingStrategy) 生成，并由训练循环消费，
/// 以将输入划分为上下文与预测目标。
#[derive(Debug, Clone)]
pub struct MaskSpec {
    /// 上下文（可见）token 的索引。
    pub context_indices: Vec<usize>,
    /// 待预测的目标（隐藏）token 的索引。
    pub target_indices: Vec<usize>,
    /// 输入中的 token 总数。
    pub total_tokens: usize,
}

impl MaskSpec {
    /// 校验掩码格式是否正确。
    pub fn validate(&self) -> Result<(), MaskError> {
        use std::collections::HashSet;

        // 不允许空分区
        if self.context_indices.is_empty() {
            return Err(MaskError::EmptyContext);
        }
        if self.target_indices.is_empty() {
            return Err(MaskError::EmptyTarget);
        }

        // 不允许重复索引
        let mut seen = HashSet::with_capacity(self.total_tokens);
        for &idx in self
            .context_indices
            .iter()
            .chain(self.target_indices.iter())
        {
            if idx >= self.total_tokens {
                return Err(MaskError::IndexOutOfBounds {
                    index: idx,
                    total: self.total_tokens,
                });
            }
            if !seen.insert(idx) {
                return Err(MaskError::DuplicateIndex(idx));
            }
        }

        Ok(())
    }

    /// 被掩码为目标 token 的比例。
    ///
    /// 若 `total_tokens` 为零则返回 0.0（避免除零）。
    pub fn mask_ratio(&self) -> f64 {
        if self.total_tokens == 0 {
            return 0.0;
        }
        self.target_indices.len() as f64 / self.total_tokens as f64
    }
}

/// 与掩码校验相关的错误。
#[derive(Debug, Clone, thiserror::Error)]
pub enum MaskError {
    #[error("context indices are empty, need at least one visible token")]
    EmptyContext,
    #[error("target indices are empty, need at least one token to predict")]
    EmptyTarget,
    #[error("index {index} is out of bounds for {total} total tokens")]
    IndexOutOfBounds { index: usize, total: usize },
    #[error("duplicate index {0} found in mask")]
    DuplicateIndex(usize),
}

/// 掩码策略的输入形状。
#[derive(Debug, Clone)]
pub enum InputShape {
    /// 图块（patch）的二维网格（用于图像）。
    Image {
        /// 图块行数。
        height: usize,
        /// 图块列数。
        width: usize,
    },
    /// tubelet 的三维网格（用于视频）。
    Video {
        /// 时间位置的数量。
        frames: usize,
        /// 每帧的图块行数。
        height: usize,
        /// 每帧的图块列数。
        width: usize,
    },
}

impl InputShape {
    /// token 总数。
    pub fn total_tokens(&self) -> usize {
        match self {
            InputShape::Image { height, width } => height * width,
            InputShape::Video {
                frames,
                height,
                width,
            } => frames * height * width,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::ElementConversion;
    use burn_ndarray::NdArray;

    type TestBackend = NdArray<f32>;

    fn device() -> burn_ndarray::NdArrayDevice {
        burn_ndarray::NdArrayDevice::Cpu
    }

    #[test]
    fn test_representation_gather_selects_correct_tokens() {
        // 创建具有已知值的表示：token i 的所有值均为 i
        let data: Vec<f32> = (0..12)
            .map(|i| {
                let token = i / 4; // 3 个 token，embed_dim=4
                token as f32
            })
            .collect();
        let tensor = Tensor::<TestBackend, 3>::from_floats(
            burn::tensor::TensorData::new(data, [1, 3, 4]),
            &device(),
        );
        let repr = Representation::new(tensor);

        // 收集 token 0 和 2（跳过 token 1）
        let gathered = repr.gather(&[0, 2]);
        assert_eq!(gathered.batch_size(), 1);
        assert_eq!(gathered.seq_len(), 2);
        assert_eq!(gathered.embed_dim(), 4);

        let vals: Vec<f32> = gathered.embeddings.into_data().to_vec().unwrap();
        // token 0 的所有值为 0.0，token 2 的所有值为 2.0
        assert!((vals[0] - 0.0).abs() < 1e-6);
        assert!((vals[4] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn test_representation_gather_preserves_batch() {
        let tensor = Tensor::<TestBackend, 3>::ones([3, 8, 16], &device());
        let repr = Representation::new(tensor);
        let gathered = repr.gather(&[1, 3, 5]);
        assert_eq!(gathered.batch_size(), 3);
        assert_eq!(gathered.seq_len(), 3);
        assert_eq!(gathered.embed_dim(), 16);
    }

    #[test]
    fn test_representation_gather_single_index() {
        let tensor = Tensor::<TestBackend, 3>::ones([2, 4, 8], &device());
        let repr = Representation::new(tensor);
        let gathered = repr.gather(&[2]);
        assert_eq!(gathered.seq_len(), 1);
    }

    #[test]
    fn test_representation_with_mask() {
        let embeddings = Tensor::<TestBackend, 3>::ones([2, 4, 8], &device());
        let mask = Tensor::<TestBackend, 2>::ones([2, 4], &device());
        let repr = Representation::with_mask(embeddings, mask);
        assert!(repr.has_mask());
        assert_eq!(repr.batch_size(), 2);
        assert_eq!(repr.seq_len(), 4);
        assert_eq!(repr.embed_dim(), 8);
    }

    #[test]
    fn test_representation_new_has_no_mask() {
        let repr = Representation::new(Tensor::<TestBackend, 3>::ones([1, 2, 4], &device()));
        assert!(!repr.has_mask());
    }

    #[test]
    fn test_representation_random() {
        let repr = Representation::<TestBackend>::random([2, 8, 16], &device());
        assert_eq!(repr.batch_size(), 2);
        assert_eq!(repr.seq_len(), 8);
        assert_eq!(repr.embed_dim(), 16);
        assert!(!repr.has_mask());
        // 应包含非零值（随机）
        let sum: f32 = repr.embeddings.abs().sum().into_scalar().elem();
        assert!(
            sum > 0.0,
            "random representation should have non-zero values"
        );
    }

    #[test]
    fn test_representation_zeros() {
        let repr = Representation::<TestBackend>::zeros([1, 4, 8], &device());
        assert_eq!(repr.batch_size(), 1);
        let sum: f32 = repr.embeddings.abs().sum().into_scalar().elem();
        assert!(sum < 1e-6, "zeros representation should be all zeros");
    }

    #[test]
    fn test_representation_gather_preserves_no_mask() {
        let repr = Representation::new(Tensor::<TestBackend, 3>::ones([1, 4, 8], &device()));
        let gathered = repr.gather(&[0, 2]);
        assert!(!gathered.has_mask());
    }

    #[test]
    fn test_representation_gather_preserves_mask() {
        let embeddings = Tensor::<TestBackend, 3>::ones([1, 4, 2], &device());
        let mask = Tensor::<TestBackend, 2>::from_floats([[1.0, 0.0, 1.0, 0.0]], &device());
        let repr = Representation::with_mask(embeddings, mask);

        let gathered = repr.gather(&[2, 1]);
        let gathered_mask = gathered
            .mask
            .expect("gathered representation should keep its mask");
        let values: Vec<f32> = gathered_mask.into_data().to_vec().unwrap();

        assert_eq!(values.len(), 2);
        assert!((values[0] - 1.0).abs() < 1e-6);
        assert!((values[1] - 0.0).abs() < 1e-6);
    }

    #[test]
    fn test_mask_spec_validate_valid() {
        let mask = MaskSpec {
            context_indices: vec![0, 1, 2],
            target_indices: vec![3, 4, 5],
            total_tokens: 6,
        };
        assert!(mask.validate().is_ok());
    }

    #[test]
    fn test_mask_spec_validate_empty_context() {
        let mask = MaskSpec {
            context_indices: vec![],
            target_indices: vec![0, 1],
            total_tokens: 2,
        };
        assert!(matches!(mask.validate(), Err(MaskError::EmptyContext)));
    }

    #[test]
    fn test_mask_spec_validate_duplicate() {
        let mask = MaskSpec {
            context_indices: vec![0, 1],
            target_indices: vec![1, 2],
            total_tokens: 3,
        };
        assert!(matches!(mask.validate(), Err(MaskError::DuplicateIndex(1))));
    }

    #[test]
    fn test_mask_spec_validate_out_of_bounds() {
        let mask = MaskSpec {
            context_indices: vec![0],
            target_indices: vec![5],
            total_tokens: 3,
        };
        assert!(matches!(
            mask.validate(),
            Err(MaskError::IndexOutOfBounds { .. })
        ));
    }

    #[test]
    fn test_mask_ratio() {
        let mask = MaskSpec {
            context_indices: vec![0, 1, 2, 3],
            target_indices: vec![4, 5],
            total_tokens: 6,
        };
        assert!((mask.mask_ratio() - 1.0 / 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_mask_ratio_zero_total_tokens() {
        let mask = MaskSpec {
            context_indices: vec![],
            target_indices: vec![],
            total_tokens: 0,
        };
        // 应返回 0.0，而非 NaN/panic
        assert_eq!(mask.mask_ratio(), 0.0);
    }

    #[test]
    fn test_representation_gather_empty_indices() {
        let tensor = Tensor::<TestBackend, 3>::ones([2, 4, 8], &device());
        let repr = Representation::new(tensor);
        let gathered = repr.gather(&[]);
        assert_eq!(gathered.batch_size(), 2);
        assert_eq!(gathered.seq_len(), 0);
        assert_eq!(gathered.embed_dim(), 8);
    }

    #[test]
    fn test_representation_gather_all_indices() {
        let tensor = Tensor::<TestBackend, 3>::ones([1, 3, 4], &device());
        let repr = Representation::new(tensor);
        let gathered = repr.gather(&[0, 1, 2]);
        assert_eq!(gathered.seq_len(), 3);
    }

    #[test]
    fn test_representation_gather_with_mask_empty_indices() {
        let embeddings = Tensor::<TestBackend, 3>::ones([1, 4, 2], &device());
        let mask = Tensor::<TestBackend, 2>::ones([1, 4], &device());
        let repr = Representation::with_mask(embeddings, mask);
        let gathered = repr.gather(&[]);
        assert_eq!(gathered.seq_len(), 0);
        assert!(gathered.has_mask());
    }

    #[test]
    fn test_mask_spec_validate_single_context_single_target() {
        let mask = MaskSpec {
            context_indices: vec![0],
            target_indices: vec![1],
            total_tokens: 2,
        };
        assert!(mask.validate().is_ok());
        assert!((mask.mask_ratio() - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_input_shape_total_tokens() {
        assert_eq!(
            InputShape::Image {
                height: 14,
                width: 14
            }
            .total_tokens(),
            196
        );
        assert_eq!(
            InputShape::Video {
                frames: 8,
                height: 14,
                width: 14
            }
            .total_tokens(),
            1568
        );
    }
}
