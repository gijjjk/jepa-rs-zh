//! 暴露给 JavaScript 的推理 API。
//!
//! 提供运行 ViT 编码器前向传播的函数，返回嵌入统计信息以及
//! 用于可视化的逐图块表示范数。

use burn::prelude::*;
use burn::tensor::backend::Backend;
use burn::tensor::ElementConversion;
use serde::{Deserialize, Serialize};

use jepa_vision::vit::{VitConfig, VitEncoder};

/// 根据推理输出的嵌入计算得到的统计信息。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferenceResult {
    /// 输出中的图块数量。
    pub num_patches: usize,
    /// 嵌入维度。
    pub embed_dim: usize,
    /// 所有嵌入值的均值。
    pub mean: f64,
    /// 所有嵌入值的标准差。
    pub std_dev: f64,
    /// 嵌入值的最小值。
    pub min: f64,
    /// 嵌入值的最大值。
    pub max: f64,
    /// 逐图块的 L2 范数（用于热力图可视化）。
    pub patch_norms: Vec<f64>,
    /// 网格高度（图块数）。
    pub grid_height: usize,
    /// 网格宽度（图块数）。
    pub grid_width: usize,
    /// 推理延迟，单位为毫秒（由 JS 层填入）。
    pub latency_ms: f64,
}

/// 对单个图像张量执行推理并返回统计信息。
///
/// 输入应为形状 `[1, channels, height, width]`，与编码器
/// 期望的输入维度相匹配。
pub fn run_inference<B: Backend>(
    encoder: &VitEncoder<B>,
    input: &Tensor<B, 4>,
    vit_config: &VitConfig,
) -> InferenceResult {
    let repr = encoder.forward(input);
    let embeddings = repr.embeddings.clone();

    let [_batch, num_patches, embed_dim] = embeddings.dims();

    // 全局统计量 —— 通过 ElementConversion::elem() 转换。
    let flat = embeddings.clone().reshape([num_patches * embed_dim]);
    let mean: f64 = flat.clone().mean().into_scalar().elem();
    let variance: f64 = flat.clone().var(0).into_scalar().elem();
    let std_dev = variance.sqrt();
    let min: f64 = flat.clone().min().into_scalar().elem();
    let max: f64 = flat.max().into_scalar().elem();

    // 用于热力图的逐图块 L2 范数。
    // embeddings 形状：[1, num_patches, embed_dim]
    // 重塑为 [num_patches, embed_dim]，计算逐行 L2 范数。
    let emb_2d = embeddings.reshape([num_patches, embed_dim]);
    let squared = emb_2d.powf_scalar(2.0);
    let summed = squared.sum_dim(1); // [num_patches, 1] 或 [num_patches]
    let norms = summed.sqrt();
    let norms_data: Vec<f32> = norms.into_data().to_vec().unwrap();
    let patch_norms: Vec<f64> = norms_data.into_iter().map(f64::from).collect();

    let (patch_h, patch_w) = vit_config.patch_size;
    let grid_height = vit_config.image_height / patch_h;
    let grid_width = vit_config.image_width / patch_w;

    InferenceResult {
        num_patches,
        embed_dim,
        mean,
        std_dev,
        min,
        max,
        patch_norms,
        grid_height,
        grid_width,
        latency_ms: 0.0,
    }
}

/// 为推理可视化生成合成的演示图案图像。
///
/// 以 `(name, tensor)` 对的形式返回具名图案。每个张量的形状为
/// `[1, channels, height, width]`。
pub fn demo_patterns<B: Backend>(
    vit_config: &VitConfig,
    device: &B::Device,
) -> Vec<(&'static str, Tensor<B, 4>)> {
    let c = vit_config.in_channels;
    let h = vit_config.image_height;
    let w = vit_config.image_width;

    let mut patterns = Vec::new();

    // 1. 渐变图案（从左到右的斜坡）。
    let mut gradient_data = vec![0.0f32; c * h * w];
    for ch in 0..c {
        for row in 0..h {
            for col in 0..w {
                gradient_data[ch * h * w + row * w + col] = col as f32 / w as f32;
            }
        }
    }
    let gradient = Tensor::from_floats(
        burn::tensor::TensorData::new(gradient_data, [1, c, h, w]),
        device,
    );
    patterns.push(("gradient", gradient));

    // 2. 棋盘格图案。
    let mut checker_data = vec![0.0f32; c * h * w];
    let block = 2; // 棋盘格块的像素尺寸
    for ch in 0..c {
        for row in 0..h {
            for col in 0..w {
                let value = if (row / block + col / block) % 2 == 0 {
                    1.0
                } else {
                    0.0
                };
                checker_data[ch * h * w + row * w + col] = value;
            }
        }
    }
    let checker = Tensor::from_floats(
        burn::tensor::TensorData::new(checker_data, [1, c, h, w]),
        device,
    );
    patterns.push(("checkerboard", checker));

    // 3. 同心圆环图案。
    let mut rings_data = vec![0.0f32; c * h * w];
    let center_y = h as f32 / 2.0;
    let center_x = w as f32 / 2.0;
    for ch in 0..c {
        for row in 0..h {
            for col in 0..w {
                let dy = row as f32 - center_y;
                let dx = col as f32 - center_x;
                let dist = (dy * dy + dx * dx).sqrt();
                let value = ((dist * 0.5).sin() + 1.0) / 2.0;
                rings_data[ch * h * w + row * w + col] = value;
            }
        }
    }
    let rings = Tensor::from_floats(
        burn::tensor::TensorData::new(rings_data, [1, c, h, w]),
        device,
    );
    patterns.push(("rings", rings));

    // 4. 随机噪声。
    let noise: Tensor<B, 4> = Tensor::random(
        [1, c, h, w],
        burn::tensor::Distribution::Uniform(0.0, 1.0),
        device,
    );
    patterns.push(("noise", noise));

    patterns
}
