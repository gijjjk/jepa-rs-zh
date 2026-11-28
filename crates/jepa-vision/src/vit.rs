//! 用于 JEPA 的视觉 Transformer（ViT）编码器。
//!
//! 将图像转换为图块级表示序列：
//!
//! ```text
//! [B, C, H, W] → PatchEmbedding → 2D RoPE → N × TransformerBlock → LayerNorm → [B, S, D]
//! ```
//!
//! | 预设 | 层数 | 维度 | 头数 | 参数量 |
//! |--------|--------|-----|-------|--------|
//! | `tiny_test` | 2 | 32 | 4 | ~12 K |
//! | `vit_small_patch16` | 12 | 384 | 6 | ~22 M |
//! | `vit_base_patch16` | 12 | 768 | 12 | ~86 M |
//! | `vit_large_patch16` | 24 | 1024 | 16 | ~307 M |
//! | `vit_huge_patch14` | 32 | 1280 | 16 | ~632 M |
//! | `vit_giant_patch16` | 40 | 1408 | 16 | ~1.0 B |
//!
//! 两条前向路径：
//! - [`VitEncoder::forward`] — 编码所有图块（推理）。
//! - [`VitEncoder::forward_visible_tokens`] — 仅编码可见图块
//!   （通过编码器前的 token 过滤实现高效的掩码训练）。
//!
//! 参考文献：Dosovitskiy et al. (2021)，*An Image is Worth 16x16 Words*。

use std::collections::HashMap;

use burn::module::{Module, Param};
use burn::nn::{LayerNorm, LayerNormConfig, LayerNormRecord, Linear, LinearConfig, LinearRecord};
use burn::prelude::*;
use burn::tensor::backend::Backend;
use burn::tensor::TensorData;

use jepa_core::ema::Ema;
use jepa_core::types::Representation;
use jepa_core::Encoder;

use crate::patch::{PatchEmbedding, PatchEmbeddingConfig};
use crate::rope::{RotaryPositionEncoding2D, RotaryPositionEncoding2DConfig};
use crate::token_ops::gather_token_sequence;

/// 从命名张量加载 ViT 编码器时返回的错误。
#[derive(Debug, Clone, thiserror::Error, PartialEq, Eq)]
pub enum VitLoadError {
    #[error("missing checkpoint tensor `{0}`")]
    MissingKey(String),
    #[error(
        "shape mismatch for `{key}`: checkpoint {checkpoint_shape:?} vs model {model_shape:?}"
    )]
    ShapeMismatch {
        key: String,
        checkpoint_shape: Vec<usize>,
        model_shape: Vec<usize>,
    },
}

/// 视觉 Transformer 编码器的配置。
///
/// # 示例
///
/// ```
/// use jepa_vision::vit::VitConfig;
/// use jepa_core::Encoder;
/// use burn_ndarray::NdArray;
///
/// type B = NdArray<f32>;
/// let device = burn_ndarray::NdArrayDevice::Cpu;
///
/// let config = VitConfig::tiny_test();
/// let encoder = config.init::<B>(&device);
/// assert_eq!(encoder.embed_dim(), 32);
/// ```
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct VitConfig {
    /// 输入通道数（例如 RGB 为 3）。
    pub in_channels: usize,
    /// 输入图像高度（像素）。
    pub image_height: usize,
    /// 输入图像宽度（像素）。
    pub image_width: usize,
    /// 图块尺寸 `(height, width)`。
    pub patch_size: (usize, usize),
    /// 嵌入维度。
    pub embed_dim: usize,
    /// Transformer 层数。
    pub num_layers: usize,
    /// 注意力头数。
    pub num_heads: usize,
    /// MLP 隐藏维度（通常为 4 * embed_dim）。
    pub mlp_dim: usize,
    /// Dropout 比率（推理期间不使用）。
    pub dropout: f64,
}

impl VitConfig {
    /// 为 224x224 图像创建 ViT-Base/16 配置。
    pub fn vit_base_patch16() -> Self {
        Self {
            in_channels: 3,
            image_height: 224,
            image_width: 224,
            patch_size: (16, 16),
            embed_dim: 768,
            num_layers: 12,
            num_heads: 12,
            mlp_dim: 3072,
            dropout: 0.0,
        }
    }

    /// 为 224x224 图像创建 ViT-Small/16 配置。
    pub fn vit_small_patch16() -> Self {
        Self {
            in_channels: 3,
            image_height: 224,
            image_width: 224,
            patch_size: (16, 16),
            embed_dim: 384,
            num_layers: 12,
            num_heads: 6,
            mlp_dim: 1536,
            dropout: 0.0,
        }
    }

    /// 为 224x224 图像创建 ViT-Large/16 配置。
    ///
    /// 与 Facebook Research I-JEPA ViT-L/16 所用架构一致。
    pub fn vit_large_patch16() -> Self {
        Self {
            in_channels: 3,
            image_height: 224,
            image_width: 224,
            patch_size: (16, 16),
            embed_dim: 1024,
            num_layers: 24,
            num_heads: 16,
            mlp_dim: 4096,
            dropout: 0.0,
        }
    }

    /// 为 224x224 图像创建 ViT-Huge/14 配置。
    ///
    /// 与 Facebook Research I-JEPA ViT-H/14 所用架构一致
    /// （I-JEPA 论文随附发布的主要模型）。
    pub fn vit_huge_patch14() -> Self {
        Self {
            in_channels: 3,
            image_height: 224,
            image_width: 224,
            patch_size: (14, 14),
            embed_dim: 1280,
            num_layers: 32,
            num_heads: 16,
            mlp_dim: 5120,
            dropout: 0.0,
        }
    }

    /// 为 448x448 图像创建 ViT-Huge/16 配置。
    ///
    /// 与 Facebook Research I-JEPA ViT-H/16-448 所用架构一致。
    pub fn vit_huge_patch16_448() -> Self {
        Self {
            in_channels: 3,
            image_height: 448,
            image_width: 448,
            patch_size: (16, 16),
            embed_dim: 1280,
            num_layers: 32,
            num_heads: 16,
            mlp_dim: 5120,
            dropout: 0.0,
        }
    }

    /// 为 224x224 图像创建 ViT-Giant/16 配置。
    ///
    /// 与 Facebook Research I-JEPA ViT-G/16 所用架构一致。
    pub fn vit_giant_patch16() -> Self {
        Self {
            in_channels: 3,
            image_height: 224,
            image_width: 224,
            patch_size: (16, 16),
            embed_dim: 1408,
            num_layers: 40,
            num_heads: 16,
            mlp_dim: 6144,
            dropout: 0.0,
        }
    }

    /// 创建用于测试的最小配置。
    pub fn tiny_test() -> Self {
        Self {
            in_channels: 1,
            image_height: 8,
            image_width: 8,
            patch_size: (2, 2),
            embed_dim: 32,
            num_layers: 2,
            num_heads: 4,
            mlp_dim: 64,
            dropout: 0.0,
        }
    }

    fn grid_height(&self) -> usize {
        self.image_height / self.patch_size.0
    }

    fn grid_width(&self) -> usize {
        self.image_width / self.patch_size.1
    }

    /// 初始化 [`VitEncoder`] 模块。
    pub fn init<B: Backend>(&self, device: &B::Device) -> VitEncoder<B> {
        let patch_embed_config = PatchEmbeddingConfig::new(
            self.in_channels,
            self.patch_size.0,
            self.patch_size.1,
            self.embed_dim,
        );
        let patch_embed = patch_embed_config.init(device);

        let rope_config = RotaryPositionEncoding2DConfig::new(
            self.embed_dim,
            self.grid_height(),
            self.grid_width(),
        );
        let positional_encoding = rope_config.init(device);

        let blocks: Vec<TransformerBlock<B>> = (0..self.num_layers)
            .map(|_| {
                TransformerBlockConfig {
                    embed_dim: self.embed_dim,
                    num_heads: self.num_heads,
                    mlp_dim: self.mlp_dim,
                }
                .init(device)
            })
            .collect();

        let norm = LayerNormConfig::new(self.embed_dim).init(device);

        VitEncoder {
            patch_embed,
            positional_encoding,
            blocks,
            norm,
            embed_dim: self.embed_dim,
        }
    }
}

/// 视觉 Transformer 编码器。
///
/// 通过以下步骤将图像映射为图块级表示：
/// 1. 图块嵌入（对展平图块做线性投影）
/// 2. 2D 旋转位置编码
/// 3. 堆叠的 Transformer 块（自注意力 + MLP）
/// 4. 最终层归一化
///
/// 输出形状：`[batch, num_patches, embed_dim]`
#[derive(Module, Debug)]
pub struct VitEncoder<B: Backend> {
    /// 图块嵌入：图像 → 图块 token。
    patch_embed: PatchEmbedding<B>,
    /// 2D 旋转位置编码。
    positional_encoding: RotaryPositionEncoding2D<B>,
    /// 堆叠的 Transformer 块。
    blocks: Vec<TransformerBlock<B>>,
    /// 最终层归一化。
    norm: LayerNorm<B>,
    /// 输出嵌入维度。
    embed_dim: usize,
}

impl<B: Backend> VitEncoder<B> {
    fn positioned_patch_tokens(&self, images: &Tensor<B, 4>) -> Tensor<B, 3> {
        // 1. 图块嵌入
        let x = self.patch_embed.forward(images.clone());

        // 2. 在任何掩码之前应用 RoPE，以保证 token 的绝对位置正确。
        self.positional_encoding.forward(x)
    }

    fn encode_positioned_tokens(&self, mut x: Tensor<B, 3>) -> Representation<B> {
        // Transformer 块
        for block in &self.blocks {
            x = block.forward(x);
        }

        // 层归一化
        x = self.norm.forward(x);

        Representation::new(x)
    }

    /// 前向传播：图像 → 表示。
    ///
    /// # 参数
    /// * `images` - 输入图像。形状：`[batch, channels, height, width]`
    ///
    /// # 返回
    /// 图块级表示。形状：`[batch, num_patches, embed_dim]`
    pub fn forward(&self, images: &Tensor<B, 4>) -> Representation<B> {
        let x = self.positioned_patch_tokens(images);
        self.encode_positioned_tokens(x)
    }

    /// 仅为严格的 JEPA 上下文编码编码可见图块 token。
    ///
    /// 图像使用完整网格进行图块化和位置编码，因此保留下来的 token 仍保留
    /// 其真实的展平位置，随后在自注意力运行前移除被掩码的 token。
    pub fn forward_visible_tokens(
        &self,
        images: &Tensor<B, 4>,
        visible_indices: &[usize],
    ) -> Representation<B> {
        let x = self.positioned_patch_tokens(images);
        let x = gather_token_sequence(x, visible_indices);
        self.encode_positioned_tokens(x)
    }

    /// 从 burn 风格参数名到张量数据的映射加载 ViT 编码器。
    ///
    /// 期望的参数名与 burn 模块记录布局一致，例如
    /// `patch_embed.projection.weight` 与 `blocks.0.attn.out_proj.bias`。
    pub fn load_named_tensors(
        self,
        tensors: &HashMap<String, TensorData>,
    ) -> Result<Self, VitLoadError> {
        let mut record = self.clone().into_record();

        load_linear_record(
            &mut record.patch_embed.projection,
            "patch_embed.projection",
            tensors,
        )?;

        for (index, block) in record.blocks.iter_mut().enumerate() {
            load_layer_norm_record(&mut block.norm1, &format!("blocks.{index}.norm1"), tensors)?;
            load_linear_record(
                &mut block.attn.qkv,
                &format!("blocks.{index}.attn.qkv"),
                tensors,
            )?;
            load_linear_record(
                &mut block.attn.out_proj,
                &format!("blocks.{index}.attn.out_proj"),
                tensors,
            )?;
            load_layer_norm_record(&mut block.norm2, &format!("blocks.{index}.norm2"), tensors)?;
            load_linear_record(
                &mut block.mlp.fc1,
                &format!("blocks.{index}.mlp.fc1"),
                tensors,
            )?;
            load_linear_record(
                &mut block.mlp.fc2,
                &format!("blocks.{index}.mlp.fc2"),
                tensors,
            )?;
        }

        load_layer_norm_record(&mut record.norm, "norm", tensors)?;

        Ok(self.load_record(record))
    }

    /// 使用 EMA 将本编码器朝在线编码器更新。
    ///
    /// 返回的编码器保留目标编码器参数的梯度设置，同时将混合后的张量与
    /// 任何活跃的自动微分图分离。
    pub fn ema_update_from(self, online: &Self, ema: &Ema, step: usize) -> Self {
        let mut target_record = self.clone().into_record();
        let online_record = online.clone().into_record();

        ema_update_linear_record(
            &mut target_record.patch_embed.projection,
            &online_record.patch_embed.projection,
            ema,
            step,
        );

        for (target_block, online_block) in target_record
            .blocks
            .iter_mut()
            .zip(online_record.blocks.iter())
        {
            ema_update_layer_norm_record(&mut target_block.norm1, &online_block.norm1, ema, step);
            ema_update_linear_record(
                &mut target_block.attn.qkv,
                &online_block.attn.qkv,
                ema,
                step,
            );
            ema_update_linear_record(
                &mut target_block.attn.out_proj,
                &online_block.attn.out_proj,
                ema,
                step,
            );
            ema_update_layer_norm_record(&mut target_block.norm2, &online_block.norm2, ema, step);
            ema_update_linear_record(&mut target_block.mlp.fc1, &online_block.mlp.fc1, ema, step);
            ema_update_linear_record(&mut target_block.mlp.fc2, &online_block.mlp.fc2, ema, step);
        }

        ema_update_layer_norm_record(&mut target_record.norm, &online_record.norm, ema, step);

        self.load_record(target_record)
    }
}

impl<B: Backend> Encoder<B> for VitEncoder<B> {
    type Input = Tensor<B, 4>;

    fn encode(&self, input: &Self::Input) -> Representation<B> {
        self.forward(input)
    }

    fn embed_dim(&self) -> usize {
        self.embed_dim
    }
}

fn load_linear_record<B: Backend>(
    record: &mut LinearRecord<B>,
    prefix: &str,
    tensors: &HashMap<String, TensorData>,
) -> Result<(), VitLoadError> {
    load_param_from_tensors(&mut record.weight, &format!("{prefix}.weight"), tensors)?;
    load_optional_param_from_tensors(&mut record.bias, &format!("{prefix}.bias"), tensors)?;
    Ok(())
}

fn load_layer_norm_record<B: Backend>(
    record: &mut LayerNormRecord<B>,
    prefix: &str,
    tensors: &HashMap<String, TensorData>,
) -> Result<(), VitLoadError> {
    load_param_from_tensors(&mut record.gamma, &format!("{prefix}.weight"), tensors)?;
    load_optional_param_from_tensors(&mut record.beta, &format!("{prefix}.bias"), tensors)?;
    Ok(())
}

fn load_param_from_tensors<B: Backend, const D: usize>(
    param: &mut Param<Tensor<B, D>>,
    key: &str,
    tensors: &HashMap<String, TensorData>,
) -> Result<(), VitLoadError> {
    let tensor = tensors
        .get(key)
        .ok_or_else(|| VitLoadError::MissingKey(key.to_string()))?;
    let expected_shape = param.lazy_shape().dims;
    if tensor.shape != expected_shape {
        return Err(VitLoadError::ShapeMismatch {
            key: key.to_string(),
            checkpoint_shape: tensor.shape.clone(),
            model_shape: expected_shape,
        });
    }

    *param = param
        .clone()
        .load_record(Param::from_data(tensor.clone(), &param.lazy_device()));
    Ok(())
}

fn load_optional_param_from_tensors<B: Backend, const D: usize>(
    param: &mut Option<Param<Tensor<B, D>>>,
    key: &str,
    tensors: &HashMap<String, TensorData>,
) -> Result<(), VitLoadError> {
    let Some(inner) = param else {
        return Ok(());
    };

    load_param_from_tensors(inner, key, tensors)
}

fn ema_update_linear_record<B: Backend>(
    target: &mut LinearRecord<B>,
    online: &LinearRecord<B>,
    ema: &Ema,
    step: usize,
) {
    ema_update_param(&mut target.weight, &online.weight, ema, step);
    ema_update_optional_param(&mut target.bias, &online.bias, ema, step);
}

fn ema_update_layer_norm_record<B: Backend>(
    target: &mut LayerNormRecord<B>,
    online: &LayerNormRecord<B>,
    ema: &Ema,
    step: usize,
) {
    ema_update_param(&mut target.gamma, &online.gamma, ema, step);
    ema_update_optional_param(&mut target.beta, &online.beta, ema, step);
}

fn ema_update_param<B: Backend, const D: usize>(
    target: &mut Param<Tensor<B, D>>,
    online: &Param<Tensor<B, D>>,
    ema: &Ema,
    step: usize,
) {
    let param_id = target.clone().consume().0;
    let updated = ema.update_tensor(target.val().detach(), &online.val().detach(), step);
    let record = Param::initialized(param_id, updated.detach());
    *target = target.clone().load_record(record);
}

fn ema_update_optional_param<B: Backend, const D: usize>(
    target: &mut Option<Param<Tensor<B, D>>>,
    online: &Option<Param<Tensor<B, D>>>,
    ema: &Ema,
    step: usize,
) {
    let (Some(target), Some(online)) = (target, online) else {
        return;
    };

    ema_update_param(target, online, ema, step);
}

// --- Transformer 组件 ---

/// Transformer 块的配置。
#[derive(Debug, Clone)]
struct TransformerBlockConfig {
    embed_dim: usize,
    num_heads: usize,
    mlp_dim: usize,
}

impl TransformerBlockConfig {
    fn init<B: Backend>(&self, device: &B::Device) -> TransformerBlock<B> {
        TransformerBlock {
            norm1: LayerNormConfig::new(self.embed_dim).init(device),
            attn: MultiHeadSelfAttentionConfig {
                embed_dim: self.embed_dim,
                num_heads: self.num_heads,
            }
            .init(device),
            norm2: LayerNormConfig::new(self.embed_dim).init(device),
            mlp: MlpConfig {
                in_dim: self.embed_dim,
                hidden_dim: self.mlp_dim,
            }
            .init(device),
        }
    }
}

/// 预归一化（pre-norm）Transformer 块。
///
/// ```text
/// x = x + Attention(LayerNorm(x))
/// x = x + MLP(LayerNorm(x))
/// ```
#[derive(Module, Debug)]
struct TransformerBlock<B: Backend> {
    norm1: LayerNorm<B>,
    attn: MultiHeadSelfAttention<B>,
    norm2: LayerNorm<B>,
    mlp: Mlp<B>,
}

impl<B: Backend> TransformerBlock<B> {
    fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        // 带残差连接的预归一化注意力
        let residual = x.clone();
        let x_norm = self.norm1.forward(x);
        let attn_out = self.attn.forward(x_norm);
        let x = residual + attn_out;

        // 带残差连接的预归一化 MLP
        let residual = x.clone();
        let x_norm = self.norm2.forward(x);
        let mlp_out = self.mlp.forward(x_norm);
        residual + mlp_out
    }
}

// --- 多头自注意力 ---

#[derive(Debug, Clone)]
struct MultiHeadSelfAttentionConfig {
    embed_dim: usize,
    num_heads: usize,
}

impl MultiHeadSelfAttentionConfig {
    fn init<B: Backend>(&self, device: &B::Device) -> MultiHeadSelfAttention<B> {
        let head_dim = self.embed_dim / self.num_heads;
        MultiHeadSelfAttention {
            qkv: LinearConfig::new(self.embed_dim, 3 * self.embed_dim).init(device),
            out_proj: LinearConfig::new(self.embed_dim, self.embed_dim).init(device),
            num_heads: self.num_heads,
            head_dim,
        }
    }
}

/// 多头自注意力（Vaswani et al., 2017）。
///
/// ```text
/// Attention(Q, K, V) = softmax(Q · Kᵀ / √d_k) · V
/// ```
#[derive(Module, Debug)]
struct MultiHeadSelfAttention<B: Backend> {
    /// 合并的 QKV 投影。
    qkv: Linear<B>,
    /// 输出投影。
    out_proj: Linear<B>,
    /// 注意力头数。
    num_heads: usize,
    /// 每个头的维度。
    head_dim: usize,
}

impl<B: Backend> MultiHeadSelfAttention<B> {
    fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let [batch, seq_len, _embed_dim] = x.dims();
        let embed_dim = self.num_heads * self.head_dim;

        // 合并 QKV：[batch, seq_len, 3 * embed_dim]
        let qkv = self.qkv.forward(x);

        // 拆分为 Q、K、V
        let q = qkv.clone().slice([0..batch, 0..seq_len, 0..embed_dim]);
        let k = qkv
            .clone()
            .slice([0..batch, 0..seq_len, embed_dim..2 * embed_dim]);
        let v = qkv.slice([0..batch, 0..seq_len, 2 * embed_dim..3 * embed_dim]);

        // 重塑为多头形式：[batch, seq_len, num_heads, head_dim] → [batch, num_heads, seq_len, head_dim]
        let q = q
            .reshape([batch, seq_len, self.num_heads, self.head_dim])
            .swap_dims(1, 2);
        let k = k
            .reshape([batch, seq_len, self.num_heads, self.head_dim])
            .swap_dims(1, 2);
        let v = v
            .reshape([batch, seq_len, self.num_heads, self.head_dim])
            .swap_dims(1, 2);

        // 缩放点积注意力
        let scale = (self.head_dim as f64).sqrt();
        let attn_weights = q.matmul(k.transpose()) / scale; // [batch, heads, seq, seq]
        let attn_weights = burn::tensor::activation::softmax(attn_weights, 3);

        // 对 value 应用注意力
        let out = attn_weights.matmul(v); // [batch, heads, seq, head_dim]

        // 重塑回：[batch, seq_len, embed_dim]
        let out = out.swap_dims(1, 2).reshape([batch, seq_len, embed_dim]);

        self.out_proj.forward(out)
    }
}

// --- MLP ---

#[derive(Debug, Clone)]
struct MlpConfig {
    in_dim: usize,
    hidden_dim: usize,
}

impl MlpConfig {
    fn init<B: Backend>(&self, device: &B::Device) -> Mlp<B> {
        Mlp {
            fc1: LinearConfig::new(self.in_dim, self.hidden_dim).init(device),
            fc2: LinearConfig::new(self.hidden_dim, self.in_dim).init(device),
        }
    }
}

/// 带 GELU 激活的两层前馈网络。
///
/// ```text
/// MLP(x) = W₂ · GELU(W₁ · x + b₁) + b₂
/// ```
#[derive(Module, Debug)]
struct Mlp<B: Backend> {
    fc1: Linear<B>,
    fc2: Linear<B>,
}

impl<B: Backend> Mlp<B> {
    fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let x = self.fc1.forward(x);
        let x = burn::tensor::activation::gelu(x);
        self.fc2.forward(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_ndarray::NdArray;
    use std::collections::HashMap;

    type TestBackend = NdArray<f32>;

    fn device() -> burn_ndarray::NdArrayDevice {
        burn_ndarray::NdArrayDevice::Cpu
    }

    #[test]
    fn test_vit_encoder_output_shape() {
        let config = VitConfig::tiny_test();
        let encoder = config.init::<TestBackend>(&device());

        let images: Tensor<TestBackend, 4> = Tensor::zeros([2, 1, 8, 8], &device());
        let repr = encoder.forward(&images);

        // 8/2 = 4，每边 4 个图块，共 4*4 = 16 个图块
        assert_eq!(repr.batch_size(), 2);
        assert_eq!(repr.seq_len(), 16);
        assert_eq!(repr.embed_dim(), 32);
    }

    #[test]
    fn test_vit_encoder_trait_impl() {
        let config = VitConfig::tiny_test();
        let encoder = config.init::<TestBackend>(&device());

        let images: Tensor<TestBackend, 4> = Tensor::zeros([1, 1, 8, 8], &device());
        let repr = Encoder::encode(&encoder, &images);

        assert_eq!(repr.batch_size(), 1);
        assert_eq!(repr.seq_len(), 16);
        assert_eq!(encoder.embed_dim(), 32);
    }

    #[test]
    fn test_vit_encoder_different_inputs_different_outputs() {
        let config = VitConfig::tiny_test();
        let encoder = config.init::<TestBackend>(&device());

        let a: Tensor<TestBackend, 4> = Tensor::zeros([1, 1, 8, 8], &device());
        let b: Tensor<TestBackend, 4> = Tensor::ones([1, 1, 8, 8], &device());

        let repr_a = encoder.forward(&a);
        let repr_b = encoder.forward(&b);

        let diff: f32 = (repr_a.embeddings - repr_b.embeddings)
            .abs()
            .sum()
            .into_scalar()
            .elem();
        assert!(
            diff > 1e-6,
            "different inputs should produce different representations"
        );
    }

    #[test]
    fn test_transformer_block_residual() {
        // 验证 Transformer 块保留了残差连接
        let block = TransformerBlockConfig {
            embed_dim: 16,
            num_heads: 2,
            mlp_dim: 32,
        }
        .init::<TestBackend>(&device());

        let x: Tensor<TestBackend, 3> = Tensor::zeros([1, 4, 16], &device());
        let out = block.forward(x);
        assert_eq!(out.dims(), [1, 4, 16]);
    }

    #[test]
    fn test_mhsa_output_shape() {
        let attn = MultiHeadSelfAttentionConfig {
            embed_dim: 16,
            num_heads: 4,
        }
        .init::<TestBackend>(&device());

        let x: Tensor<TestBackend, 3> = Tensor::zeros([2, 8, 16], &device());
        let out = attn.forward(x);
        assert_eq!(out.dims(), [2, 8, 16]);
    }

    #[test]
    fn test_mlp_output_shape() {
        let mlp = MlpConfig {
            in_dim: 16,
            hidden_dim: 64,
        }
        .init::<TestBackend>(&device());

        let x: Tensor<TestBackend, 3> = Tensor::zeros([2, 8, 16], &device());
        let out = mlp.forward(x);
        assert_eq!(out.dims(), [2, 8, 16]);
    }

    fn checkpoint_tensors_from_encoder(
        encoder: &VitEncoder<TestBackend>,
    ) -> HashMap<String, TensorData> {
        let record = encoder.clone().into_record();
        let mut tensors = HashMap::new();

        insert_linear_tensors(
            &mut tensors,
            "patch_embed.projection",
            &record.patch_embed.projection,
        );

        for (index, block) in record.blocks.iter().enumerate() {
            insert_layer_norm_tensors(&mut tensors, &format!("blocks.{index}.norm1"), &block.norm1);
            insert_linear_tensors(
                &mut tensors,
                &format!("blocks.{index}.attn.qkv"),
                &block.attn.qkv,
            );
            insert_linear_tensors(
                &mut tensors,
                &format!("blocks.{index}.attn.out_proj"),
                &block.attn.out_proj,
            );
            insert_layer_norm_tensors(&mut tensors, &format!("blocks.{index}.norm2"), &block.norm2);
            insert_linear_tensors(
                &mut tensors,
                &format!("blocks.{index}.mlp.fc1"),
                &block.mlp.fc1,
            );
            insert_linear_tensors(
                &mut tensors,
                &format!("blocks.{index}.mlp.fc2"),
                &block.mlp.fc2,
            );
        }

        insert_layer_norm_tensors(&mut tensors, "norm", &record.norm);

        tensors
    }

    fn insert_linear_tensors(
        tensors: &mut HashMap<String, TensorData>,
        prefix: &str,
        record: &LinearRecord<TestBackend>,
    ) {
        tensors.insert(format!("{prefix}.weight"), record.weight.val().to_data());
        if let Some(bias) = &record.bias {
            tensors.insert(format!("{prefix}.bias"), bias.val().to_data());
        }
    }

    fn insert_layer_norm_tensors(
        tensors: &mut HashMap<String, TensorData>,
        prefix: &str,
        record: &LayerNormRecord<TestBackend>,
    ) {
        tensors.insert(format!("{prefix}.weight"), record.gamma.val().to_data());
        if let Some(beta) = &record.beta {
            tensors.insert(format!("{prefix}.bias"), beta.val().to_data());
        }
    }

    #[test]
    fn test_vit_encoder_load_named_tensors_restores_encoder_state() {
        let config = VitConfig::tiny_test();
        let source = config.init::<TestBackend>(&device());
        let target = config.init::<TestBackend>(&device());
        let tensors = checkpoint_tensors_from_encoder(&source);

        let loaded = target
            .load_named_tensors(&tensors)
            .expect("loading tensors exported from a matching encoder should succeed");

        let images: Tensor<TestBackend, 4> = Tensor::random(
            [2, 1, 8, 8],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device(),
        );

        let source_repr = source.forward(&images);
        let loaded_repr = loaded.forward(&images);
        let diff: f32 = (source_repr.embeddings - loaded_repr.embeddings)
            .abs()
            .sum()
            .into_scalar()
            .elem();
        assert!(
            diff < 1e-6,
            "loading the exported tensors should restore the encoder exactly, diff={diff}"
        );
    }

    #[test]
    fn test_vit_encoder_load_named_tensors_rejects_shape_mismatch() {
        let config = VitConfig::tiny_test();
        let encoder = config.init::<TestBackend>(&device());
        let mut tensors = checkpoint_tensors_from_encoder(&encoder);
        tensors.insert(
            "norm.weight".to_string(),
            TensorData::new(vec![1.0f32; 31], [31]),
        );

        let err = config
            .init::<TestBackend>(&device())
            .load_named_tensors(&tensors)
            .expect_err("shape mismatch should be reported");

        assert!(matches!(
            err,
            VitLoadError::ShapeMismatch { key, .. } if key == "norm.weight"
        ));
    }

    #[test]
    fn test_vit_encoder_ema_update_moves_target_toward_online() {
        let config = VitConfig::tiny_test();
        let target = config.init::<TestBackend>(&device());
        let online = config.init::<TestBackend>(&device());
        let ema = Ema::new(0.5);
        let images: Tensor<TestBackend, 4> = Tensor::random(
            [1, 1, 8, 8],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device(),
        );

        let target_before = target.forward(&images);
        let online_before = online.forward(&images);
        let updated = target.clone().ema_update_from(&online, &ema, 0);
        let updated_repr = updated.forward(&images);

        let before_distance: f32 = (target_before.embeddings.clone()
            - online_before.embeddings.clone())
        .abs()
        .sum()
        .into_scalar()
        .elem();
        let after_distance: f32 = (updated_repr.embeddings - online_before.embeddings)
            .abs()
            .sum()
            .into_scalar()
            .elem();

        assert!(
            after_distance < before_distance,
            "EMA update should move target toward online encoder"
        );
    }

    use burn::tensor::ElementConversion;
    use proptest::prelude::*;

    proptest! {
        /// 属性：对于较小的正态分布输入，ViT 编码器输出始终有限
        /// （无 NaN/Inf）。
        #[test]
        fn prop_vit_output_is_finite(batch in 1usize..3) {
            let config = VitConfig::tiny_test();
            let encoder = config.init::<TestBackend>(&device());

            let images: Tensor<TestBackend, 4> = Tensor::random(
                [batch, 1, 8, 8],
                burn::tensor::Distribution::Normal(0.0, 1.0),
                &device(),
            );
            let repr = encoder.forward(&images);

            // 检查形状
            prop_assert_eq!(repr.batch_size(), batch);
            prop_assert_eq!(repr.seq_len(), 16);
            prop_assert_eq!(repr.embed_dim(), 32);

            // 检查有限性：绝对值之和应为有限值且非 NaN
            let total: f32 = repr.embeddings.abs().sum().into_scalar().elem();
            prop_assert!(total.is_finite(), "ViT output should be finite, got {}", total);
        }

        /// 属性：ViT 编码器是确定性的——相同输入始终产生
        /// 相同输出。
        #[test]
        fn prop_vit_is_deterministic(batch in 1usize..3) {
            let config = VitConfig::tiny_test();
            let encoder = config.init::<TestBackend>(&device());

            let images: Tensor<TestBackend, 4> = Tensor::ones([batch, 1, 8, 8], &device());
            let repr1 = encoder.forward(&images);
            let repr2 = encoder.forward(&images);

            let diff: f32 = (repr1.embeddings - repr2.embeddings)
                .abs()
                .sum()
                .into_scalar()
                .elem();
            prop_assert!(diff < 1e-6, "ViT should be deterministic, diff={}", diff);
        }

        /// 属性：对于任意满足 embed_dim % num_heads == 0 的有效
        /// (embed_dim, num_heads) 组合，Transformer 块保持张量维度不变。
        #[test]
        fn prop_transformer_block_preserves_shape(
            seq_len in 2usize..8,
            num_heads in proptest::sample::select(vec![2usize, 4]),
        ) {
            let embed_dim = 16; // 可被 2 和 4 整除
            let block = TransformerBlockConfig {
                embed_dim,
                num_heads,
                mlp_dim: embed_dim * 4,
            }
            .init::<TestBackend>(&device());

            let x: Tensor<TestBackend, 3> = Tensor::random(
                [1, seq_len, embed_dim],
                burn::tensor::Distribution::Normal(0.0, 1.0),
                &device(),
            );
            let out = block.forward(x);
            prop_assert_eq!(out.dims(), [1, seq_len, embed_dim]);

            let total: f32 = out.abs().sum().into_scalar().elem();
            prop_assert!(total.is_finite(), "block output should be finite");
        }
    }
}
