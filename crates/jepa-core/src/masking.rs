//! JEPA 的掩码（masking）策略。
//!
//! 掩码决定了哪些输入 token 构成**上下文**（对上下文编码器可见），
//! 哪些构成**目标**（由预测器预测、由目标编码器编码）。掩码策略定义了
//! 前置任务（pretext task），并直接控制模型学习预测的内容。
//!
//! | 策略 | 领域 | 参考 |
//! |----------|--------|-----------|
//! | [`BlockMasking`] | 图像 | Assran 等（2023），I-JEPA §3.2 |
//! | [`SpatiotemporalMasking`] | 视频 | Bardes 等（2024），V-JEPA §3 |
//! | [`MultiBlockMasking`] | 图像 / 视频 | Bardes 等（2025），V-JEPA 2 |
//! | [`ObjectMasking`] | 对象槽位 | Nam 等（2025），C-JEPA |
//!
//! 所有策略均保证上下文与目标划分互不相交且非空
//! （见 [`MaskSpec::validate`](crate::types::MaskSpec::validate)）。

use std::collections::HashSet;

use rand::{Rng, RngExt as _};

use crate::types::{InputShape, MaskSpec};

/// 根据一组目标索引构建 [`MaskSpec`]，保证上下文与目标划分非空。
///
/// 若 `target_set` 覆盖全部 token，则任取一个目标移入上下文。
/// 若 `target_set` 为空，则随机选择一个 token 作为目标。
fn finalize_mask(mut target_set: HashSet<usize>, total: usize, rng: &mut impl Rng) -> MaskSpec {
    // 确保上下文非空
    if target_set.len() >= total {
        if let Some(&first) = target_set.iter().next() {
            target_set.remove(&first);
        }
    }
    // 确保目标非空
    if target_set.is_empty() {
        target_set.insert(rng.random_range(0..total));
    }

    let mut target_indices: Vec<usize> = target_set.into_iter().collect();
    target_indices.sort_unstable();

    let target_lookup: HashSet<usize> = target_indices.iter().copied().collect();
    let context_indices: Vec<usize> = (0..total).filter(|i| !target_lookup.contains(i)).collect();

    MaskSpec {
        context_indices,
        target_indices,
        total_tokens: total,
    }
}

/// 掩码策略的 trait。
///
/// 掩码策略生成 [`MaskSpec`]，将输入 token 划分为上下文（可见）集合
/// 与目标（隐藏）集合。
///
/// # 示例
///
/// ```
/// use jepa_core::masking::{MaskingStrategy, BlockMasking};
/// use jepa_core::types::InputShape;
/// use rand::SeedableRng;
/// use rand_chacha::ChaCha8Rng;
///
/// let masking = BlockMasking {
///     num_targets: 4,
///     target_scale: (0.15, 0.2),
///     target_aspect_ratio: (0.75, 1.5),
/// };
/// let shape = InputShape::Image { height: 14, width: 14 };
/// let mut rng = ChaCha8Rng::seed_from_u64(42);
/// let mask = masking.generate_mask(&shape, &mut rng);
///
/// assert!(mask.validate().is_ok());
/// assert_eq!(mask.context_indices.len() + mask.target_indices.len(), 196);
/// ```
pub trait MaskingStrategy {
    /// 为给定输入形状生成掩码。
    ///
    /// # 参数
    /// * `shape` - 输入形状（图像网格或视频网格）
    /// * `rng` - 用于随机掩码的随机数生成器
    ///
    /// # 返回值
    /// 含互不相交的上下文与目标索引集合的 [`MaskSpec`]
    fn generate_mask(&self, shape: &InputShape, rng: &mut impl Rng) -> MaskSpec;
}

/// 用于图像的块掩码（I-JEPA 风格）。
///
/// 采样 `num_targets` 个连续矩形块作为目标。每块的面积在
/// `target_scale`（占全部图块网格的比例）中均匀抽取，其宽高比则从
/// `target_aspect_ratio` 中抽取。其余图块构成上下文。
///
/// 这迫使模型从部分观测中预测大范围语义区域——这是 I-JEPA 的关键归纳偏置。
///
/// 参考：Assran 等（2023），§3.2 —— “我们采样四个目标块，
/// 每块覆盖 15%–20% 的图块，宽高比在 [0.75, 1.5] 之间。”
#[derive(Debug, Clone)]
pub struct BlockMasking {
    /// 要掩码的目标块数量。
    pub num_targets: usize,
    /// 目标块面积占全部图块的比例：`(min, max)`。
    pub target_scale: (f64, f64),
    /// 目标块的宽高比范围：`(min, max)`。
    pub target_aspect_ratio: (f64, f64),
}

impl MaskingStrategy for BlockMasking {
    fn generate_mask(&self, shape: &InputShape, rng: &mut impl Rng) -> MaskSpec {
        let (height, width) = match shape {
            InputShape::Image { height, width } => (*height, *width),
            InputShape::Video {
                height,
                width,
                frames: _,
            } => (*height, *width),
        };
        let total = height * width;

        let mut target_set = HashSet::new();

        for _ in 0..self.num_targets {
            // 采样面积比例与宽高比
            let scale = self.target_scale.0
                + rng.random::<f64>() * (self.target_scale.1 - self.target_scale.0);
            let aspect = self.target_aspect_ratio.0
                + rng.random::<f64>() * (self.target_aspect_ratio.1 - self.target_aspect_ratio.0);

            // 计算块尺寸
            let num_patches = (total as f64 * scale / self.num_targets as f64).round() as usize;
            let block_h = ((num_patches as f64 * aspect).sqrt()).round() as usize;
            let block_w = if block_h > 0 {
                (num_patches / block_h).max(1)
            } else {
                1
            };

            let block_h = block_h.clamp(1, height);
            let block_w = block_w.clamp(1, width);

            // 随机左上角
            let top = rng.random_range(0..=(height - block_h));
            let left = rng.random_range(0..=(width - block_w));

            for r in top..(top + block_h) {
                for c in left..(left + block_w) {
                    target_set.insert(r * width + c);
                }
            }
        }

        finalize_mask(target_set, total, rng)
    }
}

/// 用于视频的时空掩码（V-JEPA 风格）。
///
/// 掩码跨 `temporal_extent` 帧、每帧 `spatial_scale` 比例的连续三维管状区域，
/// 迫使模型联合预测空间结构与时间动力学。
///
/// 参考：Bardes 等（2024），§3 —— 用于潜视频预测的时空管状掩码。
#[derive(Debug, Clone)]
pub struct SpatiotemporalMasking {
    /// 要掩码的目标管数量。
    pub num_targets: usize,
    /// 每个管的时间跨度（帧）范围：`(min, max)`。
    pub temporal_extent: (usize, usize),
    /// 每个管的空间比例（占单帧面积的比例）：`(min, max)`。
    pub spatial_scale: (f64, f64),
}

impl MaskingStrategy for SpatiotemporalMasking {
    fn generate_mask(&self, shape: &InputShape, rng: &mut impl Rng) -> MaskSpec {
        let (frames, height, width) = match shape {
            InputShape::Video {
                frames,
                height,
                width,
            } => (*frames, *height, *width),
            InputShape::Image { height, width } => (1, *height, *width),
        };
        let total = frames * height * width;
        let frame_area = height * width;

        let mut target_set = HashSet::new();

        for _ in 0..self.num_targets {
            // 采样时间跨度
            let t_extent = rng.random_range(self.temporal_extent.0..=self.temporal_extent.1);
            let t_extent = t_extent.clamp(1, frames);

            // 采样空间块
            let scale = self.spatial_scale.0
                + rng.random::<f64>() * (self.spatial_scale.1 - self.spatial_scale.0);
            let num_spatial = (frame_area as f64 * scale).round() as usize;
            let block_side = (num_spatial as f64).sqrt().round() as usize;
            let block_h = block_side.clamp(1, height);
            let block_w = block_side.clamp(1, width);

            let t_start = rng.random_range(0..=(frames - t_extent));
            let top = rng.random_range(0..=(height - block_h));
            let left = rng.random_range(0..=(width - block_w));

            for t in t_start..(t_start + t_extent) {
                for r in top..(top + block_h) {
                    for c in left..(left + block_w) {
                        target_set.insert(t * frame_area + r * width + c);
                    }
                }
            }
        }

        finalize_mask(target_set, total, rng)
    }
}

/// 多块掩码（V-JEPA 2 风格）。
///
/// 将 `mask_ratio × total_tokens` 个目标 token 分配到 `num_blocks` 个
/// 近似方形的块中，相比单块掩码提供更均匀的空间覆盖。
#[derive(Debug, Clone)]
pub struct MultiBlockMasking {
    /// 目标掩码比例（被掩码 token 所占比例）。
    pub mask_ratio: f64,
    /// 掩码块的数量。
    pub num_blocks: usize,
}

impl MaskingStrategy for MultiBlockMasking {
    fn generate_mask(&self, shape: &InputShape, rng: &mut impl Rng) -> MaskSpec {
        let (height, width) = match shape {
            InputShape::Image { height, width } => (*height, *width),
            InputShape::Video {
                height,
                width,
                frames: _,
            } => (*height, *width),
        };
        let total = shape.total_tokens();
        let target_count = ((total as f64) * self.mask_ratio).round() as usize;
        let per_block = (target_count / self.num_blocks).max(1);

        let mut target_set = HashSet::new();

        for _ in 0..self.num_blocks {
            let block_side = (per_block as f64).sqrt().round() as usize;
            let block_h = block_side.clamp(1, height);
            let block_w = block_side.clamp(1, width);

            let top = rng.random_range(0..=(height - block_h));
            let left = rng.random_range(0..=(width - block_w));

            for r in top..(top + block_h) {
                for c in left..(left + block_w) {
                    target_set.insert(r * width + c);
                }
            }
        }

        finalize_mask(target_set, total, rng)
    }
}

/// 用于 C-JEPA（因果 JEPA）的对象级掩码。
///
/// 掩码整个对象槽位，而非空间图块。给定每帧 `num_slots` 个对象槽位，
/// 将它们随机划分为上下文（可见）与目标（被掩码的）子集。
///
/// 这迫使预测器推理对象间的交互，并通过潜空间干预引入因果归纳偏置。
///
/// `InputShape` 参数被忽略——token 总数由 `num_slots` 决定。
///
/// 参考：Nam 等（2025），*Causal-JEPA: Learning World Models
/// through Object-Level Latent Interventions*。
///
/// # 示例
///
/// ```
/// use jepa_core::masking::{MaskingStrategy, ObjectMasking};
/// use jepa_core::types::InputShape;
/// use rand::SeedableRng;
/// use rand_chacha::ChaCha8Rng;
///
/// let masking = ObjectMasking {
///     num_slots: 7,
///     mask_range: (2, 4),
/// };
/// // InputShape is unused; any shape works
/// let shape = InputShape::Image { height: 1, width: 7 };
/// let mut rng = ChaCha8Rng::seed_from_u64(42);
/// let mask = masking.generate_mask(&shape, &mut rng);
///
/// assert!(mask.validate().is_ok());
/// assert!(mask.target_indices.len() >= 2 && mask.target_indices.len() <= 4);
/// ```
#[derive(Debug, Clone)]
pub struct ObjectMasking {
    /// 每帧对象槽位的总数。
    pub num_slots: usize,
    /// 每帧要掩码的对象数量范围 `[min, max]`（含端点）。
    pub mask_range: (usize, usize),
}

impl MaskingStrategy for ObjectMasking {
    fn generate_mask(&self, _shape: &InputShape, rng: &mut impl Rng) -> MaskSpec {
        let total = self.num_slots;

        // 采样要掩码的对象数量，并限定到有效范围
        let min_mask = self.mask_range.0.min(total.saturating_sub(1)).max(1);
        let max_mask = self.mask_range.1.min(total.saturating_sub(1)).max(min_mask);
        let num_to_mask = rng.random_range(min_mask..=max_mask);

        // 使用 Fisher-Yates 部分洗牌来选择要掩码的槽位
        let mut indices: Vec<usize> = (0..total).collect();
        for i in 0..num_to_mask {
            let j = rng.random_range(i..total);
            indices.swap(i, j);
        }

        let target_set: HashSet<usize> = indices[..num_to_mask].iter().copied().collect();
        finalize_mask(target_set, total, rng)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    fn rng(seed: u64) -> ChaCha8Rng {
        ChaCha8Rng::seed_from_u64(seed)
    }

    #[test]
    fn test_block_masking_partitions_all_patches() {
        let masking = BlockMasking {
            num_targets: 4,
            target_scale: (0.15, 0.2),
            target_aspect_ratio: (0.75, 1.5),
        };
        let shape = InputShape::Image {
            height: 14,
            width: 14,
        };
        let mask = masking.generate_mask(&shape, &mut rng(42));

        // 上下文 + 目标应覆盖全部 token（构造上已保证无重叠）
        assert!(mask.validate().is_ok());
        assert_eq!(mask.context_indices.len() + mask.target_indices.len(), 196);
    }

    #[test]
    fn test_block_masking_non_empty_partitions() {
        let masking = BlockMasking {
            num_targets: 4,
            target_scale: (0.15, 0.2),
            target_aspect_ratio: (0.75, 1.5),
        };
        let shape = InputShape::Image {
            height: 14,
            width: 14,
        };
        let mask = masking.generate_mask(&shape, &mut rng(42));
        assert!(!mask.context_indices.is_empty());
        assert!(!mask.target_indices.is_empty());
    }

    #[test]
    fn test_block_masking_no_overlap() {
        let masking = BlockMasking {
            num_targets: 4,
            target_scale: (0.15, 0.2),
            target_aspect_ratio: (0.75, 1.5),
        };
        let shape = InputShape::Image {
            height: 14,
            width: 14,
        };
        let mask = masking.generate_mask(&shape, &mut rng(42));
        let context_set: std::collections::HashSet<_> = mask.context_indices.iter().collect();
        for t in &mask.target_indices {
            assert!(!context_set.contains(t), "overlap at index {t}");
        }
    }

    #[test]
    fn test_masking_reproducible_with_same_seed() {
        let masking = BlockMasking {
            num_targets: 4,
            target_scale: (0.15, 0.2),
            target_aspect_ratio: (0.75, 1.5),
        };
        let shape = InputShape::Image {
            height: 14,
            width: 14,
        };
        let mask1 = masking.generate_mask(&shape, &mut rng(42));
        let mask2 = masking.generate_mask(&shape, &mut rng(42));
        assert_eq!(mask1.context_indices, mask2.context_indices);
        assert_eq!(mask1.target_indices, mask2.target_indices);
    }

    #[test]
    fn test_masking_different_with_different_seeds() {
        let masking = BlockMasking {
            num_targets: 4,
            target_scale: (0.15, 0.2),
            target_aspect_ratio: (0.75, 1.5),
        };
        let shape = InputShape::Image {
            height: 14,
            width: 14,
        };
        let mask1 = masking.generate_mask(&shape, &mut rng(42));
        let mask2 = masking.generate_mask(&shape, &mut rng(43));
        assert_ne!(mask1.target_indices, mask2.target_indices);
    }

    #[test]
    fn test_spatiotemporal_masking_valid() {
        let masking = SpatiotemporalMasking {
            num_targets: 2,
            temporal_extent: (2, 4),
            spatial_scale: (0.1, 0.2),
        };
        let shape = InputShape::Video {
            frames: 8,
            height: 14,
            width: 14,
        };
        let mask = masking.generate_mask(&shape, &mut rng(42));
        assert!(mask.validate().is_ok());
        assert!(!mask.context_indices.is_empty());
        assert!(!mask.target_indices.is_empty());
    }

    #[test]
    fn test_multi_block_masking_valid() {
        let masking = MultiBlockMasking {
            mask_ratio: 0.5,
            num_blocks: 4,
        };
        let shape = InputShape::Image {
            height: 14,
            width: 14,
        };
        let mask = masking.generate_mask(&shape, &mut rng(42));
        assert!(mask.validate().is_ok());
        assert!(!mask.context_indices.is_empty());
        assert!(!mask.target_indices.is_empty());
    }

    // --- 边界情况测试 ---

    #[test]
    fn test_block_masking_minimum_grid_2x2() {
        // 块掩码能同时产生上下文与目标的最小网格
        let masking = BlockMasking {
            num_targets: 1,
            target_scale: (0.25, 0.5),
            target_aspect_ratio: (1.0, 1.0),
        };
        let shape = InputShape::Image {
            height: 2,
            width: 2,
        };
        let mask = masking.generate_mask(&shape, &mut rng(42));
        assert!(mask.validate().is_ok());
        assert!(!mask.context_indices.is_empty());
        assert!(!mask.target_indices.is_empty());
        assert_eq!(mask.context_indices.len() + mask.target_indices.len(), 4);
    }

    #[test]
    fn test_block_masking_maximum_coverage() {
        // 多个高比例目标——测试上下文非空的保证
        let masking = BlockMasking {
            num_targets: 10,
            target_scale: (0.8, 0.99),
            target_aspect_ratio: (0.5, 2.0),
        };
        let shape = InputShape::Image {
            height: 4,
            width: 4,
        };
        let mask = masking.generate_mask(&shape, &mut rng(42));
        assert!(mask.validate().is_ok());
        assert!(
            !mask.context_indices.is_empty(),
            "must always have at least one context token"
        );
    }

    #[test]
    fn test_multi_block_masking_very_high_ratio() {
        // mask_ratio 接近 1.0——测试上下文非空的保证
        let masking = MultiBlockMasking {
            mask_ratio: 0.99,
            num_blocks: 8,
        };
        let shape = InputShape::Image {
            height: 4,
            width: 4,
        };
        let mask = masking.generate_mask(&shape, &mut rng(42));
        assert!(mask.validate().is_ok());
        assert!(!mask.context_indices.is_empty());
        assert!(!mask.target_indices.is_empty());
    }

    #[test]
    fn test_spatiotemporal_masking_single_frame() {
        // 仅 1 帧的视频——退化为类似图像的行为
        let masking = SpatiotemporalMasking {
            num_targets: 1,
            temporal_extent: (1, 1),
            spatial_scale: (0.1, 0.2),
        };
        let shape = InputShape::Video {
            frames: 1,
            height: 8,
            width: 8,
        };
        let mask = masking.generate_mask(&shape, &mut rng(42));
        assert!(mask.validate().is_ok());
        assert_eq!(mask.context_indices.len() + mask.target_indices.len(), 64);
    }

    #[test]
    fn test_spatiotemporal_masking_on_image_shape() {
        // 将图像形状传给时空掩码（回退为 1 帧）
        let masking = SpatiotemporalMasking {
            num_targets: 2,
            temporal_extent: (1, 1),
            spatial_scale: (0.1, 0.2),
        };
        let shape = InputShape::Image {
            height: 8,
            width: 8,
        };
        let mask = masking.generate_mask(&shape, &mut rng(42));
        assert!(mask.validate().is_ok());
        assert_eq!(mask.context_indices.len() + mask.target_indices.len(), 64);
    }

    // --- ObjectMasking 测试 ---

    #[test]
    fn test_object_masking_valid() {
        let masking = ObjectMasking {
            num_slots: 7,
            mask_range: (2, 4),
        };
        let shape = InputShape::Image {
            height: 1,
            width: 7,
        };
        let mask = masking.generate_mask(&shape, &mut rng(42));
        assert!(mask.validate().is_ok());
        assert!(mask.target_indices.len() >= 2 && mask.target_indices.len() <= 4);
        assert_eq!(mask.total_tokens, 7);
        assert_eq!(mask.context_indices.len() + mask.target_indices.len(), 7);
    }

    #[test]
    fn test_object_masking_disjoint() {
        let masking = ObjectMasking {
            num_slots: 5,
            mask_range: (1, 3),
        };
        let shape = InputShape::Image {
            height: 1,
            width: 5,
        };
        let mask = masking.generate_mask(&shape, &mut rng(42));
        let context_set: std::collections::HashSet<_> = mask.context_indices.iter().collect();
        for t in &mask.target_indices {
            assert!(!context_set.contains(t), "overlap at index {t}");
        }
    }

    #[test]
    fn test_object_masking_reproducible() {
        let masking = ObjectMasking {
            num_slots: 7,
            mask_range: (2, 4),
        };
        let shape = InputShape::Image {
            height: 1,
            width: 7,
        };
        let mask1 = masking.generate_mask(&shape, &mut rng(42));
        let mask2 = masking.generate_mask(&shape, &mut rng(42));
        assert_eq!(mask1.context_indices, mask2.context_indices);
        assert_eq!(mask1.target_indices, mask2.target_indices);
    }

    #[test]
    fn test_object_masking_mask_range_clamped() {
        // mask_range 超过 num_slots——仍应生成有效掩码
        let masking = ObjectMasking {
            num_slots: 3,
            mask_range: (1, 100),
        };
        let shape = InputShape::Image {
            height: 1,
            width: 3,
        };
        let mask = masking.generate_mask(&shape, &mut rng(42));
        assert!(mask.validate().is_ok());
        assert!(
            !mask.context_indices.is_empty(),
            "must keep at least one context"
        );
        assert!(
            !mask.target_indices.is_empty(),
            "must mask at least one target"
        );
    }

    #[test]
    fn test_object_masking_minimum_slots() {
        let masking = ObjectMasking {
            num_slots: 2,
            mask_range: (1, 1),
        };
        let shape = InputShape::Image {
            height: 1,
            width: 2,
        };
        let mask = masking.generate_mask(&shape, &mut rng(42));
        assert!(mask.validate().is_ok());
        assert_eq!(mask.context_indices.len(), 1);
        assert_eq!(mask.target_indices.len(), 1);
    }

    // --- 属性测试 ---

    proptest! {
        #[test]
        fn prop_block_mask_always_valid(
            seed in 0u64..100000,
            grid_h in 4usize..20,
            grid_w in 4usize..20,
            num_targets in 1usize..6,
        ) {
            let masking = BlockMasking {
                num_targets,
                target_scale: (0.1, 0.3),
                target_aspect_ratio: (0.75, 1.5),
            };
            let shape = InputShape::Image { height: grid_h, width: grid_w };
            let mask = masking.generate_mask(&shape, &mut rng(seed));

            // 掩码应始终有效
            prop_assert!(mask.validate().is_ok());

            // 上下文 + 目标 = 总数，无重叠
            let total = grid_h * grid_w;
            prop_assert_eq!(mask.context_indices.len() + mask.target_indices.len(), total);
            prop_assert!(!mask.context_indices.is_empty());
            prop_assert!(!mask.target_indices.is_empty());

            // 上下文无重复索引
            let mut ctx = mask.context_indices.clone();
            ctx.sort_unstable();
            ctx.dedup();
            prop_assert_eq!(ctx.len(), mask.context_indices.len());

            // 目标无重复索引
            let mut tgt = mask.target_indices.clone();
            tgt.sort_unstable();
            tgt.dedup();
            prop_assert_eq!(tgt.len(), mask.target_indices.len());

            // 所有索引均在界内
            for &i in &mask.context_indices {
                prop_assert!(i < total);
            }
            for &i in &mask.target_indices {
                prop_assert!(i < total);
            }
        }

        #[test]
        fn prop_spatiotemporal_mask_always_valid(
            seed in 0u64..100000,
            frames in 4usize..12,
            grid_h in 4usize..12,
            grid_w in 4usize..12,
        ) {
            let masking = SpatiotemporalMasking {
                num_targets: 2,
                temporal_extent: (2, 3),
                spatial_scale: (0.05, 0.15),
            };
            let shape = InputShape::Video { frames, height: grid_h, width: grid_w };
            let mask = masking.generate_mask(&shape, &mut rng(seed));

            prop_assert!(mask.validate().is_ok());

            let total = frames * grid_h * grid_w;
            prop_assert_eq!(mask.context_indices.len() + mask.target_indices.len(), total);
            prop_assert!(!mask.context_indices.is_empty());
            prop_assert!(!mask.target_indices.is_empty());
        }

        #[test]
        fn prop_multi_block_mask_always_valid(
            seed in 0u64..100000,
            grid_h in 4usize..16,
            grid_w in 4usize..16,
            mask_ratio in 0.1f64..0.8,
            num_blocks in 1usize..6,
        ) {
            let masking = MultiBlockMasking { mask_ratio, num_blocks };
            let shape = InputShape::Image { height: grid_h, width: grid_w };
            let mask = masking.generate_mask(&shape, &mut rng(seed));

            prop_assert!(mask.validate().is_ok());
            prop_assert!(!mask.context_indices.is_empty());
            prop_assert!(!mask.target_indices.is_empty());
        }

        #[test]
        fn prop_object_mask_always_valid(
            seed in 0u64..100000,
            num_slots in 2usize..20,
            min_mask in 1usize..10,
        ) {
            let max_mask = min_mask + 2;
            let masking = ObjectMasking {
                num_slots,
                mask_range: (min_mask, max_mask),
            };
            let shape = InputShape::Image { height: 1, width: num_slots };
            let mask = masking.generate_mask(&shape, &mut rng(seed));

            prop_assert!(mask.validate().is_ok());
            prop_assert_eq!(mask.context_indices.len() + mask.target_indices.len(), num_slots);
            prop_assert!(!mask.context_indices.is_empty());
            prop_assert!(!mask.target_indices.is_empty());
            prop_assert_eq!(mask.total_tokens, num_slots);

            // 所有索引均在界内
            for &i in &mask.context_indices {
                prop_assert!(i < num_slots);
            }
            for &i in &mask.target_indices {
                prop_assert!(i < num_slots);
            }
        }

        #[test]
        fn prop_masking_is_deterministic(seed in 0u64..100000) {
            let masking = BlockMasking {
                num_targets: 4,
                target_scale: (0.15, 0.2),
                target_aspect_ratio: (0.75, 1.5),
            };
            let shape = InputShape::Image { height: 14, width: 14 };
            let mask1 = masking.generate_mask(&shape, &mut rng(seed));
            let mask2 = masking.generate_mask(&shape, &mut rng(seed));
            prop_assert_eq!(mask1.context_indices, mask2.context_indices);
            prop_assert_eq!(mask1.target_indices, mask2.target_indices);
        }
    }
}
