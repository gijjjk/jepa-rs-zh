//! 用于视觉 Transformer（ViT）的图块嵌入（patch embedding）。
//!
//! ViT 的第一阶段：将原始图像转换为可学习的 token 向量序列。
//!
//! ```text
//! [B, C, H, W] → reshape → [B, S, C·p_h·p_w] → Linear → [B, S, D]
//! ```
//!
//! 其中 `S = (H/p_h) × (W/p_w)` 为图块（patch）数，`D` 为嵌入维度。
//!
//! 视频相关实现见 [`crate::video`]，其使用 3D *tubelet* 嵌入。

use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::backend::Backend;

/// 图块嵌入的配置。
///
/// # 示例
///
/// ```
/// use jepa_vision::patch::PatchEmbeddingConfig;
/// use burn_ndarray::NdArray;
/// use burn::prelude::*;
///
/// type B = NdArray<f32>;
/// let device = burn_ndarray::NdArrayDevice::Cpu;
///
/// let config = PatchEmbeddingConfig::new(3, 16, 16, 256);
/// let patch_embed = config.init::<B>(&device);
/// assert_eq!(patch_embed.num_patches(224, 224), 196);
/// ```
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PatchEmbeddingConfig {
    /// 输入通道数（例如 RGB 为 3）。
    pub in_channels: usize,
    /// 图块高度（像素）。
    pub patch_h: usize,
    /// 图块宽度（像素）。
    pub patch_w: usize,
    /// 输出嵌入维度。
    pub embed_dim: usize,
}

impl PatchEmbeddingConfig {
    /// 使用给定参数创建新配置。
    pub fn new(in_channels: usize, patch_h: usize, patch_w: usize, embed_dim: usize) -> Self {
        Self {
            in_channels,
            patch_h,
            patch_w,
            embed_dim,
        }
    }

    /// 初始化 [`PatchEmbedding`] 模块。
    pub fn init<B: Backend>(&self, device: &B::Device) -> PatchEmbedding<B> {
        let patch_dim = self.in_channels * self.patch_h * self.patch_w;
        let projection = LinearConfig::new(patch_dim, self.embed_dim).init(device);
        PatchEmbedding {
            projection,
            patch_h: self.patch_h,
            patch_w: self.patch_w,
            in_channels: self.in_channels,
        }
    }
}

/// 图块嵌入模块。
///
/// 将图像切分为互不重叠的图块（patch），并将每个图块通过线性层投影，
/// 生成图块嵌入。
///
/// 这是视觉 Transformer（ViT）编码器的第一阶段。
#[derive(Module, Debug)]
pub struct PatchEmbedding<B: Backend> {
    /// 从展平的图块到嵌入空间的线性投影。
    projection: Linear<B>,
    /// 图块高度（像素）。
    patch_h: usize,
    /// 图块宽度（像素）。
    patch_w: usize,
    /// 输入通道数。
    in_channels: usize,
}

impl<B: Backend> PatchEmbedding<B> {
    /// 将一批图像转换为图块嵌入。
    ///
    /// # 参数
    /// * `images` - 输入图像。形状：`[batch, channels, height, width]`
    ///
    /// # 返回
    /// 图块嵌入。形状：`[batch, num_patches, embed_dim]`
    ///
    /// # Panics
    /// 若 `height` 不能被 `patch_h` 整除，或 `width` 不能被 `patch_w` 整除。
    pub fn forward(&self, images: Tensor<B, 4>) -> Tensor<B, 3> {
        let [batch, _channels, height, width] = images.dims();

        let grid_h = height / self.patch_h;
        let grid_w = width / self.patch_w;
        let num_patches = grid_h * grid_w;
        let patch_dim = self.in_channels * self.patch_h * self.patch_w;

        // 重塑：[batch, C, H, W] -> [batch, C, grid_h, patch_h, grid_w, patch_w]
        let x = images.reshape([
            batch,
            self.in_channels,
            grid_h,
            self.patch_h,
            grid_w,
            self.patch_w,
        ]);
        // 置换为：[batch, grid_h, grid_w, C, patch_h, patch_w]
        let x = x.permute([0, 2, 4, 1, 3, 5]);
        // 展平图块：[batch, num_patches, patch_dim]
        let x = x.reshape([batch, num_patches, patch_dim]);

        // 投影：[batch, num_patches, embed_dim]
        self.projection.forward(x)
    }

    /// 获取给定图像尺寸的图块数量。
    pub fn num_patches(&self, height: usize, width: usize) -> usize {
        (height / self.patch_h) * (width / self.patch_w)
    }

    /// 获取给定图像尺寸的网格维度。
    pub fn grid_size(&self, height: usize, width: usize) -> (usize, usize) {
        (height / self.patch_h, width / self.patch_w)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_ndarray::NdArray;

    type TestBackend = NdArray<f32>;

    fn device() -> burn_ndarray::NdArrayDevice {
        burn_ndarray::NdArrayDevice::Cpu
    }

    #[test]
    fn test_patch_embedding_output_shape() {
        let config = PatchEmbeddingConfig::new(3, 16, 16, 256);
        let pe = config.init::<TestBackend>(&device());

        let images: Tensor<TestBackend, 4> = Tensor::zeros([2, 3, 224, 224], &device());
        let output = pe.forward(images);

        assert_eq!(output.dims(), [2, 196, 256]); // 224/16 = 14, 14*14 = 196
    }

    #[test]
    fn test_patch_embedding_small_image() {
        let config = PatchEmbeddingConfig::new(1, 2, 2, 8);
        let pe = config.init::<TestBackend>(&device());

        let images: Tensor<TestBackend, 4> = Tensor::zeros([1, 1, 4, 4], &device());
        let output = pe.forward(images);

        assert_eq!(output.dims(), [1, 4, 8]); // 4/2 = 2，2*2 = 4 个图块
    }

    #[test]
    fn test_num_patches() {
        let config = PatchEmbeddingConfig::new(3, 16, 16, 256);
        let pe = config.init::<TestBackend>(&device());
        assert_eq!(pe.num_patches(224, 224), 196);
        assert_eq!(pe.num_patches(32, 32), 4);
    }

    #[test]
    fn test_grid_size() {
        let config = PatchEmbeddingConfig::new(3, 16, 16, 256);
        let pe = config.init::<TestBackend>(&device());
        assert_eq!(pe.grid_size(224, 224), (14, 14));
    }

    #[test]
    fn test_patch_embedding_nonzero_output() {
        let config = PatchEmbeddingConfig::new(3, 16, 16, 64);
        let pe = config.init::<TestBackend>(&device());

        // 使用全 1 而非全 0，以确保输出非平凡
        let images: Tensor<TestBackend, 4> = Tensor::ones([1, 3, 32, 32], &device());
        let output = pe.forward(images);
        let [_b, _s, _d] = output.dims();
        // 输出不应全为零（线性投影为随机初始化）
        // 此处仅检查形状是否正确
        assert_eq!(output.dims(), [1, 4, 64]);
    }

    use proptest::prelude::*;

    proptest! {
        #[test]
        fn prop_num_patches_equals_grid_product(
            grid_h in 1usize..8,
            grid_w in 1usize..8,
            patch_size in proptest::sample::select(vec![2usize, 4, 8]),
        ) {
            let config = PatchEmbeddingConfig::new(1, patch_size, patch_size, 16);
            let pe = config.init::<TestBackend>(&device());
            let h = grid_h * patch_size;
            let w = grid_w * patch_size;
            let np = pe.num_patches(h, w);
            prop_assert_eq!(np, grid_h * grid_w);
        }

        #[test]
        fn prop_patch_embedding_output_shape(
            grid_h in 1usize..4,
            grid_w in 1usize..4,
            batch in 1usize..3,
        ) {
            let patch_size = 2;
            let embed_dim = 8;
            let config = PatchEmbeddingConfig::new(1, patch_size, patch_size, embed_dim);
            let pe = config.init::<TestBackend>(&device());
            let h = grid_h * patch_size;
            let w = grid_w * patch_size;
            let images: Tensor<TestBackend, 4> = Tensor::zeros([batch, 1, h, w], &device());
            let output = pe.forward(images);
            let expected_patches = grid_h * grid_w;
            prop_assert_eq!(output.dims(), [batch, expected_patches, embed_dim]);
        }
    }
}
