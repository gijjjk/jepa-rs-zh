//! 带 3D tubelet 与 3D RoPE 的 V-JEPA 视频编码器。
//!
//! 将 I-JEPA 从图像扩展到视频：用 3D **tubelet** 取代 2D 图块，
//! 并使用 3D 旋转位置编码：
//!
//! ```text
//! [B, C, T, H, W] → TubeletEmbedding → 3D RoPE → N × TransformerBlock → LayerNorm → [B, S, D]
//! ```
//!
//! 其中对于尺寸为 `(t, h, w)` 的 tubelet，`S = (T/t) × (H/h) × (W/w)`。
//!
//! [`VJepa`] 提供完整的 V-JEPA 流水线，`forward_step_strict`
//! 用于带编码器前 token 过滤的掩码训练。
//!
//! 参考文献：
//! - Bardes et al. (2024)，*V-JEPA: Latent Video Prediction for Visual
//!   Representation Learning*。
//! - Bardes et al. (2025)，*V-JEPA 2: Self-Supervised Video Models Enable
//!   Understanding, Generation, and Planning*。

use burn::nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::backend::Backend;

use jepa_core::types::{Energy, MaskError, MaskSpec, Representation};
use jepa_core::{CollapseRegularizer, Encoder, EnergyFn};

use crate::token_ops::gather_token_sequence;

/// V-JEPA 视频编码器的配置。
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct VitVideoConfig {
    /// 输入通道数（例如 RGB 为 3）。
    pub in_channels: usize,
    /// 输入帧数。
    pub num_frames: usize,
    /// 帧高度（像素）。
    pub frame_height: usize,
    /// 帧宽度（像素）。
    pub frame_width: usize,
    /// Tubelet 尺寸 `(temporal, height, width)`。
    pub tubelet_size: (usize, usize, usize),
    /// 嵌入维度。
    pub embed_dim: usize,
    /// Transformer 层数。
    pub num_layers: usize,
    /// 注意力头数。
    pub num_heads: usize,
    /// MLP 隐藏维度（通常为 4 * embed_dim）。
    pub mlp_dim: usize,
}

impl VitVideoConfig {
    /// tubelet 嵌入后的网格维度 `(temporal, height, width)`。
    pub fn grid_dims(&self) -> (usize, usize, usize) {
        (
            self.num_frames / self.tubelet_size.0,
            self.frame_height / self.tubelet_size.1,
            self.frame_width / self.tubelet_size.2,
        )
    }

    /// tubelet 总数。
    pub fn num_tubelets(&self) -> usize {
        let (gt, gh, gw) = self.grid_dims();
        gt * gh * gw
    }

    /// 创建用于测试的微型配置。
    pub fn tiny_test() -> Self {
        Self {
            in_channels: 1,
            num_frames: 4,
            frame_height: 8,
            frame_width: 8,
            tubelet_size: (2, 2, 2),
            embed_dim: 32,
            num_layers: 2,
            num_heads: 4,
            mlp_dim: 64,
        }
    }

    /// 初始化 [`VitVideoEncoder`] 模块。
    pub fn init<B: Backend>(&self, device: &B::Device) -> VitVideoEncoder<B> {
        let tubelet_embed_config = TubeletEmbeddingConfig {
            in_channels: self.in_channels,
            tubelet_t: self.tubelet_size.0,
            tubelet_h: self.tubelet_size.1,
            tubelet_w: self.tubelet_size.2,
            embed_dim: self.embed_dim,
        };
        let tubelet_embed = tubelet_embed_config.init(device);

        let (gt, gh, gw) = self.grid_dims();
        let rope = RotaryPositionEncoding3DConfig::new(self.embed_dim, gt, gh, gw).init(device);

        let blocks: Vec<VideoTransformerBlock<B>> = (0..self.num_layers)
            .map(|_| {
                VideoTransformerBlockConfig {
                    embed_dim: self.embed_dim,
                    num_heads: self.num_heads,
                    mlp_dim: self.mlp_dim,
                }
                .init(device)
            })
            .collect();

        let norm = LayerNormConfig::new(self.embed_dim).init(device);

        VitVideoEncoder {
            tubelet_embed,
            positional_encoding: rope,
            blocks,
            norm,
            embed_dim: self.embed_dim,
        }
    }
}

/// 用于视频的视觉 Transformer 编码器。
///
/// 通过以下步骤将视频片段映射为 tubelet 级表示：
/// 1. Tubelet 嵌入（对 3D 图块做线性投影）
/// 2. 3D 旋转位置编码（时间 + 空间）
/// 3. 堆叠的 Transformer 块
/// 4. 最终层归一化
///
/// 输出形状：`[batch, num_tubelets, embed_dim]`
#[derive(Module, Debug)]
pub struct VitVideoEncoder<B: Backend> {
    /// tubelet 嵌入：视频 → tubelet token。
    tubelet_embed: TubeletEmbedding<B>,
    /// 用于时空位置的 3D 旋转位置编码。
    positional_encoding: RotaryPositionEncoding3D<B>,
    /// 堆叠的 Transformer 块。
    blocks: Vec<VideoTransformerBlock<B>>,
    /// 最终层归一化。
    norm: LayerNorm<B>,
    /// 输出嵌入维度。
    embed_dim: usize,
}

impl<B: Backend> VitVideoEncoder<B> {
    fn positioned_tubelet_tokens(&self, video: &Tensor<B, 5>) -> Tensor<B, 3> {
        // 1. tubelet 嵌入
        let x = self.tubelet_embed.forward(video.clone());

        // 2. 在掩码前应用 3D RoPE，使保留下来的 tubelet 保持
        // 其原始时空坐标。
        self.positional_encoding.forward(x)
    }

    fn encode_positioned_tokens(&self, mut x: Tensor<B, 3>) -> Representation<B> {
        for block in &self.blocks {
            x = block.forward(x);
        }

        x = self.norm.forward(x);

        Representation::new(x)
    }

    /// 前向传播：视频 → 表示。
    ///
    /// # 参数
    /// * `video` - 输入视频。形状：`[batch, channels, frames, height, width]`
    ///
    /// # 返回
    /// Tubelet 级表示。形状：`[batch, num_tubelets, embed_dim]`
    pub fn forward(&self, video: &Tensor<B, 5>) -> Representation<B> {
        let x = self.positioned_tubelet_tokens(video);
        self.encode_positioned_tokens(x)
    }

    /// 仅为严格的 JEPA 上下文编码编码可见 tubelet。
    pub fn forward_visible_tokens(
        &self,
        video: &Tensor<B, 5>,
        visible_indices: &[usize],
    ) -> Representation<B> {
        let x = self.positioned_tubelet_tokens(video);
        let x = gather_token_sequence(x, visible_indices);
        self.encode_positioned_tokens(x)
    }
}

impl<B: Backend> Encoder<B> for VitVideoEncoder<B> {
    type Input = Tensor<B, 5>;

    fn encode(&self, input: &Self::Input) -> Representation<B> {
        self.forward(input)
    }

    fn embed_dim(&self) -> usize {
        self.embed_dim
    }
}

// --- Tubelet 嵌入 ---

/// tubelet 嵌入的配置。
#[derive(Debug, Clone)]
struct TubeletEmbeddingConfig {
    in_channels: usize,
    tubelet_t: usize,
    tubelet_h: usize,
    tubelet_w: usize,
    embed_dim: usize,
}

impl TubeletEmbeddingConfig {
    fn init<B: Backend>(&self, device: &B::Device) -> TubeletEmbedding<B> {
        let tubelet_dim = self.in_channels * self.tubelet_t * self.tubelet_h * self.tubelet_w;
        let projection = LinearConfig::new(tubelet_dim, self.embed_dim).init(device);
        TubeletEmbedding {
            projection,
            tubelet_t: self.tubelet_t,
            tubelet_h: self.tubelet_h,
            tubelet_w: self.tubelet_w,
            in_channels: self.in_channels,
        }
    }
}

/// 用于视频的 tubelet 嵌入。
///
/// 将视频切分为互不重叠的 3D tubelet（时间 × 高度 × 宽度），
/// 并将每个 tubelet 通过线性层投影。
///
/// 输入形状：`[batch, channels, frames, height, width]`
/// 输出形状：`[batch, num_tubelets, embed_dim]`
#[derive(Module, Debug)]
struct TubeletEmbedding<B: Backend> {
    projection: Linear<B>,
    tubelet_t: usize,
    tubelet_h: usize,
    tubelet_w: usize,
    in_channels: usize,
}

impl<B: Backend> TubeletEmbedding<B> {
    /// 将一批视频转换为 tubelet 嵌入。
    ///
    /// # 参数
    /// * `video` - 输入视频。形状：`[batch, channels, frames, height, width]`
    fn forward(&self, video: Tensor<B, 5>) -> Tensor<B, 3> {
        let [batch, _channels, frames, height, width] = video.dims();

        let grid_t = frames / self.tubelet_t;
        let grid_h = height / self.tubelet_h;
        let grid_w = width / self.tubelet_w;
        let num_tubelets = grid_t * grid_h * grid_w;
        let tubelet_dim = self.in_channels * self.tubelet_t * self.tubelet_h * self.tubelet_w;

        // NdArray 最多支持 6 维，因此分两步处理：
        // 第 1 步：拆分时间轴。[B, C, F, H, W] → [B, C, grid_t, tub_t, H, W]
        let x = video.reshape([
            batch,
            self.in_channels,
            grid_t,
            self.tubelet_t,
            height,
            width,
        ]);
        // 置换为 [B, grid_t, C, tub_t, H, W]，然后展平：[B*grid_t, C*tub_t, H, W]
        let x = x.permute([0, 2, 1, 3, 4, 5]);
        let c_t = self.in_channels * self.tubelet_t;
        let x: Tensor<B, 4> = x.reshape([batch * grid_t, c_t, height, width]);

        // 第 2 步：拆分空间轴。[B*grid_t, C*tub_t, H, W] → [B*gt, C*tt, gh, th, gw, tw]
        let x = x.reshape([
            batch * grid_t,
            c_t,
            grid_h,
            self.tubelet_h,
            grid_w,
            self.tubelet_w,
        ]);
        // 置换为 [B*gt, gh, gw, C*tt, th, tw]
        let x = x.permute([0, 2, 4, 1, 3, 5]);
        // 展平：[B*gt, gh*gw, C*tt*th*tw]，然后重塑为 [B, gt*gh*gw, tubelet_dim]
        let spatial_tubelets = grid_h * grid_w;
        let x: Tensor<B, 3> = x.reshape([batch * grid_t, spatial_tubelets, tubelet_dim]);
        let x = x.reshape([batch, num_tubelets, tubelet_dim]);

        // 投影：[B, num_tubelets, embed_dim]
        self.projection.forward(x)
    }
}

// --- 3D 旋转位置编码 ---

/// 3D 旋转位置编码的配置。
#[derive(Debug, Clone)]
pub struct RotaryPositionEncoding3DConfig {
    /// 嵌入维度（须能被 2 整除）。
    pub embed_dim: usize,
    /// 最大时间网格尺寸。
    pub max_t: usize,
    /// 最大空间网格高度。
    pub max_h: usize,
    /// 最大空间网格宽度。
    pub max_w: usize,
    /// 基准频率（默认：10000.0）。
    pub base_freq: f64,
}

impl RotaryPositionEncoding3DConfig {
    /// 创建新配置。
    pub fn new(embed_dim: usize, max_t: usize, max_h: usize, max_w: usize) -> Self {
        Self {
            embed_dim,
            max_t,
            max_h,
            max_w,
            base_freq: 10000.0,
        }
    }

    /// 初始化 3D 位置编码，并预先计算正弦/余弦表。
    pub fn init<B: Backend>(&self, device: &B::Device) -> RotaryPositionEncoding3D<B> {
        let half_dim = self.embed_dim / 2;
        // 将 half_dim 分为 3 部分，分别用于时间、高度、宽度
        // 若不能整除，则时间与高度各多分 1 维
        let sixth = half_dim / 3;
        let dim_t = sixth + (half_dim % 3).min(1);
        let dim_h = sixth + if half_dim % 3 >= 2 { 1 } else { 0 };
        let dim_w = sixth;
        debug_assert_eq!(dim_t + dim_h + dim_w, half_dim);

        let max_seq = self.max_t * self.max_h * self.max_w;

        // 为各轴计算频带
        let freqs_t = compute_freqs(dim_t, self.base_freq, half_dim);
        let freqs_h = compute_freqs(dim_h, self.base_freq, half_dim);
        let freqs_w = compute_freqs(dim_w, self.base_freq, half_dim);

        let mut cos_data = vec![0.0f32; max_seq * half_dim];
        let mut sin_data = vec![0.0f32; max_seq * half_dim];

        for t in 0..self.max_t {
            for h in 0..self.max_h {
                for w in 0..self.max_w {
                    let pos = t * self.max_h * self.max_w + h * self.max_w + w;
                    let mut offset = 0;

                    // 时间频率
                    for (i, &freq) in freqs_t.iter().enumerate() {
                        let angle = t as f64 * freq;
                        cos_data[pos * half_dim + offset + i] = angle.cos() as f32;
                        sin_data[pos * half_dim + offset + i] = angle.sin() as f32;
                    }
                    offset += dim_t;

                    // 高度频率
                    for (i, &freq) in freqs_h.iter().enumerate() {
                        let angle = h as f64 * freq;
                        cos_data[pos * half_dim + offset + i] = angle.cos() as f32;
                        sin_data[pos * half_dim + offset + i] = angle.sin() as f32;
                    }
                    offset += dim_h;

                    // 宽度频率
                    for (i, &freq) in freqs_w.iter().enumerate() {
                        let angle = w as f64 * freq;
                        cos_data[pos * half_dim + offset + i] = angle.cos() as f32;
                        sin_data[pos * half_dim + offset + i] = angle.sin() as f32;
                    }
                }
            }
        }

        let cos_table = Tensor::from_floats(
            burn::tensor::TensorData::new(cos_data, [max_seq, half_dim]),
            device,
        );
        let sin_table = Tensor::from_floats(
            burn::tensor::TensorData::new(sin_data, [max_seq, half_dim]),
            device,
        );

        RotaryPositionEncoding3D {
            cos_table,
            sin_table,
            embed_dim: self.embed_dim,
        }
    }
}

/// 计算 3D RoPE 某一轴的频带。
fn compute_freqs(num_freqs: usize, base_freq: f64, full_half_dim: usize) -> Vec<f64> {
    (0..num_freqs)
        .map(|i| 1.0 / base_freq.powf(2.0 * i as f64 / full_half_dim as f64))
        .collect()
}

/// 用于视频的 3D 旋转位置编码。
///
/// 通过将嵌入维度拆分为三组，并为每个空间/时间轴应用各自的旋转频率，
/// 将 RoPE 扩展到三个维度（时间、高度、宽度）。
#[derive(Module, Debug)]
pub struct RotaryPositionEncoding3D<B: Backend> {
    /// 预计算的余弦表。形状：`[max_seq, half_dim]`
    cos_table: Tensor<B, 2>,
    /// 预计算的正弦表。形状：`[max_seq, half_dim]`
    sin_table: Tensor<B, 2>,
    /// 完整嵌入维度。
    embed_dim: usize,
}

impl<B: Backend> RotaryPositionEncoding3D<B> {
    /// 对张量应用 3D 旋转编码。
    ///
    /// # 参数
    /// * `x` - 输入张量。形状：`[batch, seq_len, embed_dim]`
    ///
    /// # 返回
    /// 编码了 3D 位置信息的旋转后张量，形状与输入相同。
    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let [batch, seq_len, _dim] = x.dims();
        let half_dim = self.embed_dim / 2;

        let cos = self.cos_table.clone().slice([0..seq_len, 0..half_dim]);
        let sin = self.sin_table.clone().slice([0..seq_len, 0..half_dim]);

        let cos = cos.unsqueeze::<3>().expand([batch, seq_len, half_dim]);
        let sin = sin.unsqueeze::<3>().expand([batch, seq_len, half_dim]);

        let x1 = x.clone().slice([0..batch, 0..seq_len, 0..half_dim]);
        let x2 = x
            .clone()
            .slice([0..batch, 0..seq_len, half_dim..self.embed_dim]);

        let out1 = x1.clone() * cos.clone() - x2.clone() * sin.clone();
        let out2 = x1 * sin + x2 * cos;

        Tensor::cat(vec![out1, out2], 2)
    }
}

// --- 视频 Transformer 块 ---

#[derive(Debug, Clone)]
struct VideoTransformerBlockConfig {
    embed_dim: usize,
    num_heads: usize,
    mlp_dim: usize,
}

impl VideoTransformerBlockConfig {
    fn init<B: Backend>(&self, device: &B::Device) -> VideoTransformerBlock<B> {
        let head_dim = self.embed_dim / self.num_heads;
        VideoTransformerBlock {
            norm1: LayerNormConfig::new(self.embed_dim).init(device),
            attn: VideoSelfAttention {
                qkv: LinearConfig::new(self.embed_dim, 3 * self.embed_dim).init(device),
                out_proj: LinearConfig::new(self.embed_dim, self.embed_dim).init(device),
                num_heads: self.num_heads,
                head_dim,
            },
            norm2: LayerNormConfig::new(self.embed_dim).init(device),
            mlp: VideoMlp {
                fc1: LinearConfig::new(self.embed_dim, self.mlp_dim).init(device),
                fc2: LinearConfig::new(self.mlp_dim, self.embed_dim).init(device),
            },
        }
    }
}

/// 视频编码器的预归一化（pre-norm）Transformer 块。
#[derive(Module, Debug)]
struct VideoTransformerBlock<B: Backend> {
    norm1: LayerNorm<B>,
    attn: VideoSelfAttention<B>,
    norm2: LayerNorm<B>,
    mlp: VideoMlp<B>,
}

impl<B: Backend> VideoTransformerBlock<B> {
    fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let residual = x.clone();
        let x_norm = self.norm1.forward(x);
        let attn_out = self.attn.forward(x_norm);
        let x = residual + attn_out;

        let residual = x.clone();
        let x_norm = self.norm2.forward(x);
        let mlp_out = self.mlp.forward(x_norm);
        residual + mlp_out
    }
}

/// 视频 Transformer 的多头自注意力。
#[derive(Module, Debug)]
struct VideoSelfAttention<B: Backend> {
    qkv: Linear<B>,
    out_proj: Linear<B>,
    num_heads: usize,
    head_dim: usize,
}

impl<B: Backend> VideoSelfAttention<B> {
    fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let [batch, seq_len, _] = x.dims();
        let embed_dim = self.num_heads * self.head_dim;

        let qkv = self.qkv.forward(x);
        let q = qkv.clone().slice([0..batch, 0..seq_len, 0..embed_dim]);
        let k = qkv
            .clone()
            .slice([0..batch, 0..seq_len, embed_dim..2 * embed_dim]);
        let v = qkv.slice([0..batch, 0..seq_len, 2 * embed_dim..3 * embed_dim]);

        let q = q
            .reshape([batch, seq_len, self.num_heads, self.head_dim])
            .swap_dims(1, 2);
        let k = k
            .reshape([batch, seq_len, self.num_heads, self.head_dim])
            .swap_dims(1, 2);
        let v = v
            .reshape([batch, seq_len, self.num_heads, self.head_dim])
            .swap_dims(1, 2);

        let scale = (self.head_dim as f64).sqrt();
        let attn = q.matmul(k.transpose()) / scale;
        let attn = burn::tensor::activation::softmax(attn, 3);
        let out = attn.matmul(v);
        let out = out.swap_dims(1, 2).reshape([batch, seq_len, embed_dim]);
        self.out_proj.forward(out)
    }
}

/// 视频 Transformer 中带 GELU 激活的两层 MLP。
#[derive(Module, Debug)]
struct VideoMlp<B: Backend> {
    fc1: Linear<B>,
    fc2: Linear<B>,
}

impl<B: Backend> VideoMlp<B> {
    fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let x = self.fc1.forward(x);
        let x = burn::tensor::activation::gelu(x);
        self.fc2.forward(x)
    }
}

/// 结合视频编码器对与预测器的 V-JEPA 模型。
///
/// 为 V-JEPA 视频流水线提供高层接口（Bardes et al., 2024）。
/// 使用 tubelet 的时空掩码进行视频自监督学习。
#[derive(Module, Debug)]
pub struct VJepa<B: Backend> {
    /// 上下文编码器——通过梯度下降训练。
    pub context_encoder: VitVideoEncoder<B>,
    /// 目标编码器——通过 EMA 更新（无梯度）。
    pub target_encoder: VitVideoEncoder<B>,
    /// 预测器——根据上下文预测目标 tubelet 表示。
    pub predictor: crate::image::TransformerPredictor<B>,
}

/// 严格掩码 V-JEPA 前向步骤的输出。
#[derive(Debug, Clone)]
pub struct StrictVJepaForwardOutput<B: Backend> {
    /// 预测能量（主要损失信号）。形状：`[1]`
    pub energy: Energy<B>,
    /// 防止表示坍缩的正则化损失。形状：`[1]`
    pub regularization: Tensor<B, 1>,
    /// 总损失（能量 + 加权正则化）。形状：`[1]`
    pub total_loss: Tensor<B, 1>,
    /// 本步使用的掩码。
    pub mask: MaskSpec,
    /// 严格编码的上下文表示。
    pub context: Representation<B>,
    /// 预测的目标表示。
    pub predicted: Representation<B>,
    /// 来自目标编码器的实际目标表示。
    pub target: Representation<B>,
}

/// [`VJepa::try_forward_step_strict`] 返回的错误。
#[derive(Debug, Clone, thiserror::Error)]
pub enum StrictVJepaError {
    #[error(transparent)]
    InvalidMask(#[from] MaskError),
    #[error(transparent)]
    Predictor(#[from] crate::image::PredictorError),
}

impl<B: Backend> VJepa<B> {
    /// 在上下文自注意力运行前仅编码可见 tubelet。
    ///
    /// 本方法假定 `context_indices` 对当前 tubelet 网格已有效。
    /// 当索引来自调用方控制的掩码数据时，请使用
    /// [`VJepa::try_forward_step_strict`]。
    pub fn encode_context_strict(
        &self,
        video: &Tensor<B, 5>,
        context_indices: &[usize],
    ) -> Representation<B> {
        self.context_encoder
            .forward_visible_tokens(video, context_indices)
    }

    /// 执行严格掩码的 V-JEPA 前向步骤。
    ///
    /// # Panics
    ///
    /// 若 `mask` 无效，或预测器收到的目标位置超出其配置容量，则会 panic。
    /// 如需带类型的错误报告，请使用
    /// [`VJepa::try_forward_step_strict`]。
    pub fn forward_step_strict<EF, CR>(
        &self,
        video: &Tensor<B, 5>,
        mask: MaskSpec,
        energy_fn: &EF,
        regularizer: &CR,
        reg_weight: f64,
    ) -> StrictVJepaForwardOutput<B>
    where
        EF: EnergyFn<B>,
        CR: CollapseRegularizer<B>,
    {
        self.try_forward_step_strict(video, mask, energy_fn, regularizer, reg_weight)
            .expect(
                "VJepa::forward_step_strict failed — mask must be valid (disjoint, non-empty) \
                 and target count must not exceed predictor capacity; \
                 use try_forward_step_strict for error handling",
            )
    }

    /// 执行严格掩码的 V-JEPA 前向步骤，并提供带类型的错误报告。
    pub fn try_forward_step_strict<EF, CR>(
        &self,
        video: &Tensor<B, 5>,
        mask: MaskSpec,
        energy_fn: &EF,
        regularizer: &CR,
        reg_weight: f64,
    ) -> Result<StrictVJepaForwardOutput<B>, StrictVJepaError>
    where
        EF: EnergyFn<B>,
        CR: CollapseRegularizer<B>,
    {
        mask.validate()?;

        let context = self.encode_context_strict(video, &mask.context_indices);
        let target_full = self.target_encoder.forward(video);
        let target = target_full.gather(&mask.target_indices);

        let batch = video.dims()[0];
        let target_positions = crate::image::target_positions_tensor::<B>(
            &mask.target_indices,
            batch,
            &video.device(),
        );
        let predicted = self.predictor.try_predict(&context, &target_positions)?;

        let num_targets = target.seq_len();
        let embed_dim = target.embed_dim();
        let pred_flat = predicted
            .embeddings
            .clone()
            .reshape([batch * num_targets, embed_dim]);
        let target_flat = target
            .embeddings
            .clone()
            .reshape([batch * num_targets, embed_dim]);

        let energy = energy_fn.compute(&predicted, &target);
        let regularization = regularizer.loss(&pred_flat, &target_flat);
        let total_loss = energy.value.clone() + regularization.clone() * reg_weight;

        Ok(StrictVJepaForwardOutput {
            energy,
            regularization,
            total_loss,
            mask,
            context,
            predicted,
            target,
        })
    }
}

/// V-JEPA 模型的配置。
#[derive(Debug, Clone)]
pub struct VJepaConfig {
    /// 视频编码器配置（由上下文编码器和目标编码器共享）。
    pub encoder: VitVideoConfig,
    /// 预测器配置。
    pub predictor: crate::image::TransformerPredictorConfig,
}

impl VJepaConfig {
    /// 创建适合测试的微型配置。
    pub fn tiny_test() -> Self {
        let encoder = VitVideoConfig::tiny_test();
        Self {
            predictor: crate::image::TransformerPredictorConfig {
                encoder_embed_dim: encoder.embed_dim,
                predictor_embed_dim: 16,
                num_layers: 1,
                num_heads: 2,
                max_target_len: 64,
            },
            encoder,
        }
    }

    /// 初始化 [`VJepa`] 模型。
    pub fn init<B: Backend>(&self, device: &B::Device) -> VJepa<B> {
        VJepa {
            context_encoder: self.encoder.init(device),
            target_encoder: self.encoder.init(device),
            predictor: self.predictor.init(device),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::ElementConversion;
    use burn_ndarray::NdArray;
    use jepa_core::Predictor;

    type TestBackend = NdArray<f32>;

    fn device() -> burn_ndarray::NdArrayDevice {
        burn_ndarray::NdArrayDevice::Cpu
    }

    fn fixed_video_mask() -> MaskSpec {
        MaskSpec {
            context_indices: (0..16).collect(),
            target_indices: (16..32).collect(),
            total_tokens: 32,
        }
    }

    fn video_with_hidden_tubelet_value(
        mask: &MaskSpec,
        hidden_value: f32,
    ) -> Tensor<TestBackend, 5> {
        let frames = 4usize;
        let height = 8usize;
        let width = 8usize;
        let mut data = vec![1.0f32; frames * height * width];

        for &index in &mask.target_indices {
            let temporal_block = index / 16;
            let spatial_index = index % 16;
            let spatial_row = spatial_index / 4;
            let spatial_col = spatial_index % 4;

            let frame_start = temporal_block * 2;
            let row_start = spatial_row * 2;
            let col_start = spatial_col * 2;

            for frame in frame_start..frame_start + 2 {
                for row in row_start..row_start + 2 {
                    for col in col_start..col_start + 2 {
                        data[(frame * height + row) * width + col] = hidden_value;
                    }
                }
            }
        }

        Tensor::from_floats(
            burn::tensor::TensorData::new(data, [1, 1, frames, height, width]),
            &device(),
        )
    }

    #[test]
    fn test_vit_video_output_shape() {
        let config = VitVideoConfig::tiny_test();
        let encoder = config.init::<TestBackend>(&device());

        // [batch=2, channels=1, frames=4, height=8, width=8]
        let video: Tensor<TestBackend, 5> = Tensor::zeros([2, 1, 4, 8, 8], &device());
        let repr = encoder.forward(&video);

        // 网格：(4/2, 8/2, 8/2) = (2, 4, 4) = 32 个 tubelet
        assert_eq!(repr.batch_size(), 2);
        assert_eq!(repr.seq_len(), 32);
        assert_eq!(repr.embed_dim(), 32);
    }

    #[test]
    fn test_vit_video_encoder_trait() {
        let config = VitVideoConfig::tiny_test();
        let encoder = config.init::<TestBackend>(&device());

        let video: Tensor<TestBackend, 5> = Tensor::zeros([1, 1, 4, 8, 8], &device());
        let repr = Encoder::encode(&encoder, &video);

        assert_eq!(repr.batch_size(), 1);
        assert_eq!(repr.seq_len(), 32);
        assert_eq!(encoder.embed_dim(), 32);
    }

    #[test]
    fn test_vit_video_different_inputs_different_outputs() {
        let config = VitVideoConfig::tiny_test();
        let encoder = config.init::<TestBackend>(&device());

        let a: Tensor<TestBackend, 5> = Tensor::zeros([1, 1, 4, 8, 8], &device());
        let b: Tensor<TestBackend, 5> = Tensor::ones([1, 1, 4, 8, 8], &device());

        let repr_a = encoder.forward(&a);
        let repr_b = encoder.forward(&b);

        let diff: f32 = (repr_a.embeddings - repr_b.embeddings)
            .abs()
            .sum()
            .into_scalar()
            .elem();
        assert!(
            diff > 1e-6,
            "different video inputs should produce different representations"
        );
    }

    #[test]
    fn test_tubelet_embedding_shape() {
        let config = TubeletEmbeddingConfig {
            in_channels: 3,
            tubelet_t: 2,
            tubelet_h: 16,
            tubelet_w: 16,
            embed_dim: 256,
        };
        let embed = config.init::<TestBackend>(&device());

        // 16 帧，224x224
        let video: Tensor<TestBackend, 5> = Tensor::zeros([1, 3, 16, 224, 224], &device());
        let out = embed.forward(video);

        // 网格：(16/2, 224/16, 224/16) = (8, 14, 14) = 1568 个 tubelet
        assert_eq!(out.dims(), [1, 1568, 256]);
    }

    #[test]
    fn test_rope3d_output_shape() {
        let config = RotaryPositionEncoding3DConfig::new(64, 2, 4, 4);
        let rope = config.init::<TestBackend>(&device());

        let x: Tensor<TestBackend, 3> = Tensor::ones([2, 32, 64], &device());
        let out = rope.forward(x);
        assert_eq!(out.dims(), [2, 32, 64]);
    }

    #[test]
    fn test_rope3d_preserves_norm() {
        let config = RotaryPositionEncoding3DConfig::new(32, 2, 4, 4);
        let rope = config.init::<TestBackend>(&device());

        let x: Tensor<TestBackend, 3> = Tensor::random(
            [1, 32, 32],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device(),
        );

        let x_norm: f32 = (x.clone() * x.clone()).sum().into_scalar().elem();
        let out = rope.forward(x);
        let out_norm: f32 = (out.clone() * out.clone()).sum().into_scalar().elem();

        let ratio = out_norm / x_norm;
        assert!(
            (ratio - 1.0).abs() < 0.01,
            "3D RoPE should approximately preserve norm, ratio: {ratio}"
        );
    }

    #[test]
    fn test_rope3d_different_positions_give_different_outputs() {
        let config = RotaryPositionEncoding3DConfig::new(16, 2, 2, 2);
        let rope = config.init::<TestBackend>(&device());

        let x: Tensor<TestBackend, 3> = Tensor::ones([1, 8, 16], &device());
        let out = rope.forward(x);

        // 位置 0 与位置 1 应不同（不同的时间/空间位置）
        let pos0 = out.clone().slice([0..1, 0..1, 0..16]);
        let pos1 = out.clone().slice([0..1, 1..2, 0..16]);

        let diff: f32 = (pos0 - pos1).abs().sum().into_scalar().elem();
        assert!(
            diff > 1e-6,
            "different 3D positions should produce different outputs"
        );
    }

    #[test]
    fn test_video_config_grid_dims() {
        let config = VitVideoConfig {
            in_channels: 3,
            num_frames: 16,
            frame_height: 224,
            frame_width: 224,
            tubelet_size: (2, 16, 16),
            embed_dim: 768,
            num_layers: 12,
            num_heads: 12,
            mlp_dim: 3072,
        };
        assert_eq!(config.grid_dims(), (8, 14, 14));
        assert_eq!(config.num_tubelets(), 1568);
    }

    #[test]
    fn test_video_transformer_block_residual() {
        let block = VideoTransformerBlockConfig {
            embed_dim: 16,
            num_heads: 2,
            mlp_dim: 32,
        }
        .init::<TestBackend>(&device());

        let x: Tensor<TestBackend, 3> = Tensor::zeros([1, 8, 16], &device());
        let out = block.forward(x);
        assert_eq!(out.dims(), [1, 8, 16]);
    }

    #[test]
    fn test_video_self_attention_shape() {
        let attn = VideoSelfAttention {
            qkv: LinearConfig::new(16, 48).init::<TestBackend>(&device()),
            out_proj: LinearConfig::new(16, 16).init::<TestBackend>(&device()),
            num_heads: 4,
            head_dim: 4,
        };

        let x: Tensor<TestBackend, 3> = Tensor::zeros([2, 8, 16], &device());
        let out = attn.forward(x);
        assert_eq!(out.dims(), [2, 8, 16]);
    }

    use proptest::prelude::*;

    proptest! {
        #[test]
        fn prop_video_config_num_tubelets(
            grid_t in 1usize..4,
            grid_h in 1usize..4,
            grid_w in 1usize..4,
        ) {
            let tub = 2;
            let config = VitVideoConfig {
                in_channels: 1,
                num_frames: grid_t * tub,
                frame_height: grid_h * tub,
                frame_width: grid_w * tub,
                tubelet_size: (tub, tub, tub),
                embed_dim: 16,
                num_layers: 1,
                num_heads: 2,
                mlp_dim: 32,
            };
            prop_assert_eq!(config.grid_dims(), (grid_t, grid_h, grid_w));
            prop_assert_eq!(config.num_tubelets(), grid_t * grid_h * grid_w);
        }

        #[test]
        fn prop_rope3d_preserves_shape(
            max_t in 1usize..3,
            max_h in 1usize..3,
            max_w in 1usize..3,
        ) {
            let embed_dim = 12; // 可被 2 整除，且每轴 6/3=2
            let config = RotaryPositionEncoding3DConfig::new(embed_dim, max_t, max_h, max_w);
            let rope = config.init::<TestBackend>(&device());
            let seq_len = max_t * max_h * max_w;
            let x: Tensor<TestBackend, 3> = Tensor::ones([1, seq_len, embed_dim], &device());
            let out = rope.forward(x);
            prop_assert_eq!(out.dims(), [1, seq_len, embed_dim]);
        }

        #[test]
        fn prop_rope3d_preserves_norm(
            max_t in 1usize..3,
            max_h in 2usize..4,
            max_w in 2usize..4,
        ) {
            let embed_dim = 12;
            let config = RotaryPositionEncoding3DConfig::new(embed_dim, max_t, max_h, max_w);
            let rope = config.init::<TestBackend>(&device());
            let seq_len = max_t * max_h * max_w;
            let x: Tensor<TestBackend, 3> = Tensor::random(
                [1, seq_len, embed_dim],
                burn::tensor::Distribution::Normal(0.0, 1.0),
                &device(),
            );
            let x_norm: f32 = (x.clone() * x.clone()).sum().into_scalar().elem();
            let out = rope.forward(x);
            let out_norm: f32 = (out.clone() * out.clone()).sum().into_scalar().elem();
            let ratio = out_norm / x_norm;
            prop_assert!((ratio - 1.0).abs() < 0.01, "3D RoPE norm ratio: {}", ratio);
        }
    }

    // ======================================================================
    // V-JEPA 模型测试
    // ======================================================================

    #[test]
    fn test_vjepa_config_tiny() {
        let config = VJepaConfig::tiny_test();
        assert_eq!(config.encoder.embed_dim, 32);
        assert_eq!(config.predictor.predictor_embed_dim, 16);
        assert_eq!(config.predictor.encoder_embed_dim, 32);
    }

    #[test]
    fn test_vjepa_model_init() {
        let config = VJepaConfig::tiny_test();
        let model = config.init::<TestBackend>(&device());

        assert_eq!(model.context_encoder.embed_dim, 32);
        assert_eq!(model.target_encoder.embed_dim, 32);
    }

    #[test]
    fn test_strict_video_context_encoding_ignores_hidden_tubelets() {
        let config = VJepaConfig::tiny_test();
        let model = config.init::<TestBackend>(&device());
        let mask = fixed_video_mask();

        let hidden_low = video_with_hidden_tubelet_value(&mask, 0.0);
        let hidden_high = video_with_hidden_tubelet_value(&mask, 1_000.0);

        let strict_low = model.encode_context_strict(&hidden_low, &mask.context_indices);
        let strict_high = model.encode_context_strict(&hidden_high, &mask.context_indices);

        let diff: f32 = (strict_low.embeddings - strict_high.embeddings)
            .abs()
            .sum()
            .into_scalar()
            .elem();
        assert!(
            diff < 1e-5,
            "strict masked video context should ignore hidden tubelets, diff={diff}"
        );
    }

    #[test]
    fn test_full_video_encoder_context_slice_leaks_hidden_tubelets() {
        let config = VitVideoConfig::tiny_test();
        let encoder = config.init::<TestBackend>(&device());
        let mask = fixed_video_mask();

        let hidden_low = video_with_hidden_tubelet_value(&mask, 0.0);
        let hidden_high = video_with_hidden_tubelet_value(&mask, 1_000.0);

        let approx_low = encoder.forward(&hidden_low).gather(&mask.context_indices);
        let approx_high = encoder.forward(&hidden_high).gather(&mask.context_indices);

        let diff: f32 = (approx_low.embeddings - approx_high.embeddings)
            .abs()
            .sum()
            .into_scalar()
            .elem();
        assert!(
            diff > 1e-3,
            "post-encoder gather path should leak hidden tubelets, diff={diff}"
        );
    }

    #[test]
    fn test_strict_video_forward_step_runs_end_to_end() {
        let config = VJepaConfig::tiny_test();
        let model = config.init::<TestBackend>(&device());
        let mask = fixed_video_mask();
        let video = video_with_hidden_tubelet_value(&mask, 5.0);
        let energy_fn = jepa_core::energy::L2Energy;
        let regularizer = jepa_core::collapse::VICReg::default();

        let output = model.forward_step_strict(&video, mask.clone(), &energy_fn, &regularizer, 1.0);

        assert_eq!(output.context.seq_len(), mask.context_indices.len());
        assert_eq!(output.predicted.seq_len(), mask.target_indices.len());
        assert_eq!(output.target.seq_len(), mask.target_indices.len());

        let total_loss: f32 = output.total_loss.into_scalar().elem();
        assert!(
            total_loss.is_finite(),
            "strict video forward loss should be finite"
        );
    }

    #[test]
    fn test_try_strict_video_forward_step_rejects_invalid_mask() {
        let config = VJepaConfig::tiny_test();
        let model = config.init::<TestBackend>(&device());
        let video = Tensor::ones([1, 1, 4, 8, 8], &device());
        let invalid_mask = MaskSpec {
            context_indices: vec![0],
            target_indices: vec![],
            total_tokens: 32,
        };
        let energy_fn = jepa_core::energy::L2Energy;
        let regularizer = jepa_core::collapse::VICReg::default();

        let err = model
            .try_forward_step_strict(&video, invalid_mask, &energy_fn, &regularizer, 1.0)
            .unwrap_err();
        assert!(matches!(
            err,
            StrictVJepaError::InvalidMask(MaskError::EmptyTarget)
        ));
    }

    /// BDD："带时空掩码的 V-JEPA 完整流水线"
    /// Given 一个包含视频编码器对与预测器的 V-JEPA 模型
    /// When 我编码一段视频、生成时空掩码、
    ///   收集目标 tubelet，并从上下文进行预测
    /// Then 能量应为有限且非负
    #[test]
    fn bdd_vjepa_full_pipeline_with_spatiotemporal_masking() {
        use jepa_core::{CollapseRegularizer, EnergyFn, MaskingStrategy};
        use rand::SeedableRng;

        let config = VJepaConfig::tiny_test();
        let model = config.init::<TestBackend>(&device());

        // 视频：[batch=1, channels=1, frames=4, height=8, width=8]
        let video: Tensor<TestBackend, 5> = Tensor::random(
            [1, 1, 4, 8, 8],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device(),
        );

        // 1. 使用两个编码器进行编码
        let context_repr = model.context_encoder.forward(&video);
        let target_repr = model.target_encoder.forward(&video);

        // 网格：(4/2, 8/2, 8/2) = (2, 4, 4) = 32 个 tubelet
        assert_eq!(context_repr.seq_len(), 32);
        assert_eq!(target_repr.seq_len(), 32);

        // 2. 生成时空掩码
        let masking = jepa_core::masking::SpatiotemporalMasking {
            num_targets: 2,
            temporal_extent: (1, 2),
            spatial_scale: (0.1, 0.2),
        };
        let shape = jepa_core::types::InputShape::Video {
            frames: 2,
            height: 4,
            width: 4,
        };
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);
        let mask = masking.generate_mask(&shape, &mut rng);
        assert!(mask.validate().is_ok());
        assert_eq!(mask.context_indices.len() + mask.target_indices.len(), 32);

        // 3. 收集目标 tubelet
        let target_gathered = target_repr.gather(&mask.target_indices);
        assert_eq!(target_gathered.seq_len(), mask.target_indices.len());

        // 4. 从上下文预测目标
        let num_targets = mask.target_indices.len();
        let target_pos: Tensor<TestBackend, 2> = Tensor::zeros([1, num_targets], &device());
        let predicted = model.predictor.predict(&context_repr, &target_pos, None);
        assert_eq!(predicted.seq_len(), num_targets);
        assert_eq!(predicted.embed_dim(), 32);

        // 5. 计算能量
        let energy = jepa_core::energy::L2Energy.compute(&predicted, &target_gathered);
        let val: f32 = energy.value.into_scalar().elem();
        assert!(val.is_finite(), "energy should be finite, got {val}");
        assert!(val >= 0.0, "L2 energy should be non-negative, got {val}");

        // 6. 表示坍缩正则化
        let embed_dim = predicted.embed_dim();
        let pred_flat = predicted.embeddings.reshape([num_targets, embed_dim]);
        let target_flat = target_gathered.embeddings.reshape([num_targets, embed_dim]);
        let reg: f32 = jepa_core::collapse::VICReg::default()
            .loss(&pred_flat, &target_flat)
            .into_scalar()
            .elem();
        assert!(
            reg.is_finite(),
            "regularization should be finite, got {reg}"
        );
    }
}
