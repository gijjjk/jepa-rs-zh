//! JEPA 架构的配置类型。
//!
//! [`JepaConfig`] 记录了定义编码器、预测器与训练组件形状和规模的超参数。
//! 内置四种标准 ViT 预设（Base/16、Large/16、Huge/14、giant/14），并
//! 提供经过校验的 [`JepaConfigBuilder`] 以支持便捷定制。
//!
//! 所有配置均可 `serde` 序列化，以保证检查点可复现。

use serde::{Deserialize, Serialize};

/// JEPA 架构维度的配置。
///
/// 指定定义编码器、预测器与训练组件形状和规模的超参数。
///
/// # 示例
/// ```
/// use jepa_core::config::JepaConfig;
///
/// let config = JepaConfig {
///     embed_dim: 256,
///     predictor_embed_dim: 128,
///     num_encoder_layers: 12,
///     num_predictor_layers: 6,
///     num_heads: 8,
///     patch_size: (16, 16),
///     tubelet_size: (2, 16, 16),
///     ema_momentum: 0.996,
/// };
/// assert!(config.validate().is_ok());
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JepaConfig {
    /// 编码器输出的嵌入维度。
    pub embed_dim: usize,
    /// 预测器的嵌入维度（可小于编码器）。
    pub predictor_embed_dim: usize,
    /// 编码器中的 Transformer 层数。
    pub num_encoder_layers: usize,
    /// 预测器中的 Transformer 层数。
    pub num_predictor_layers: usize,
    /// 注意力头数（必须能整除 embed_dim）。
    pub num_heads: usize,
    /// 图像的图块（patch）大小 `(height, width)`。
    pub patch_size: (usize, usize),
    /// 视频的 tubelet 大小 `(temporal, height, width)`。
    pub tubelet_size: (usize, usize, usize),
    /// 目标编码器更新所用的 EMA 动量。范围：`[0.0, 1.0]`。
    pub ema_momentum: f64,
}

/// 配置校验产生的错误。
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("embed_dim must be positive, got {0}")]
    ZeroEmbedDim(usize),
    #[error("predictor_embed_dim must be positive, got {0}")]
    ZeroPredictorEmbedDim(usize),
    #[error("num_encoder_layers must be positive, got {0}")]
    ZeroEncoderLayers(usize),
    #[error("num_predictor_layers must be positive, got {0}")]
    ZeroPredictorLayers(usize),
    #[error("num_heads must be positive, got {0}")]
    ZeroHeads(usize),
    #[error("embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")]
    HeadDimMismatch { embed_dim: usize, num_heads: usize },
    #[error("patch_size dimensions must be positive, got ({0}, {1})")]
    ZeroPatchSize(usize, usize),
    #[error("tubelet_size dimensions must be positive, got ({0}, {1}, {2})")]
    ZeroTubeletSize(usize, usize, usize),
    #[error("ema_momentum must be in [0.0, 1.0], got {0}")]
    InvalidMomentum(f64),
}

impl JepaConfig {
    /// 校验所有配置参数。
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.embed_dim == 0 {
            return Err(ConfigError::ZeroEmbedDim(self.embed_dim));
        }
        if self.predictor_embed_dim == 0 {
            return Err(ConfigError::ZeroPredictorEmbedDim(self.predictor_embed_dim));
        }
        if self.num_encoder_layers == 0 {
            return Err(ConfigError::ZeroEncoderLayers(self.num_encoder_layers));
        }
        if self.num_predictor_layers == 0 {
            return Err(ConfigError::ZeroPredictorLayers(self.num_predictor_layers));
        }
        if self.num_heads == 0 {
            return Err(ConfigError::ZeroHeads(self.num_heads));
        }
        if self.embed_dim % self.num_heads != 0 {
            return Err(ConfigError::HeadDimMismatch {
                embed_dim: self.embed_dim,
                num_heads: self.num_heads,
            });
        }
        if self.patch_size.0 == 0 || self.patch_size.1 == 0 {
            return Err(ConfigError::ZeroPatchSize(
                self.patch_size.0,
                self.patch_size.1,
            ));
        }
        if self.tubelet_size.0 == 0 || self.tubelet_size.1 == 0 || self.tubelet_size.2 == 0 {
            return Err(ConfigError::ZeroTubeletSize(
                self.tubelet_size.0,
                self.tubelet_size.1,
                self.tubelet_size.2,
            ));
        }
        if !(0.0..=1.0).contains(&self.ema_momentum) {
            return Err(ConfigError::InvalidMomentum(self.ema_momentum));
        }
        Ok(())
    }

    /// 头维度：`embed_dim / num_heads`。
    pub fn head_dim(&self) -> usize {
        self.embed_dim / self.num_heads
    }
}

impl JepaConfig {
    /// ViT-Base/16 预设：12 层、768 维、12 头、图块 16x16。
    ///
    /// 许多 JEPA 实验采用的标准 ViT-B 配置。
    pub fn vit_base_16() -> Self {
        Self {
            embed_dim: 768,
            predictor_embed_dim: 384,
            num_encoder_layers: 12,
            num_predictor_layers: 6,
            num_heads: 12,
            patch_size: (16, 16),
            tubelet_size: (2, 16, 16),
            ema_momentum: 0.996,
        }
    }

    /// ViT-Large/16 预设：24 层、1024 维、16 头、图块 16x16。
    ///
    /// 用于 V-JEPA ViT-L/16 检查点。
    pub fn vit_large_16() -> Self {
        Self {
            embed_dim: 1024,
            predictor_embed_dim: 512,
            num_encoder_layers: 24,
            num_predictor_layers: 12,
            num_heads: 16,
            patch_size: (16, 16),
            tubelet_size: (2, 16, 16),
            ema_momentum: 0.996,
        }
    }

    /// ViT-Huge/14 预设：32 层、1280 维、16 头、图块 14x14。
    ///
    /// 用于 I-JEPA ViT-H/14 检查点。
    pub fn vit_huge_14() -> Self {
        Self {
            embed_dim: 1280,
            predictor_embed_dim: 640,
            num_encoder_layers: 32,
            num_predictor_layers: 12,
            num_heads: 16,
            patch_size: (14, 14),
            tubelet_size: (2, 14, 14),
            ema_momentum: 0.996,
        }
    }

    /// ViT-giant/14 预设：40 层、1408 维、16 头、图块 14x14。
    ///
    /// 用于 V-JEPA 2 ViT-g 检查点。
    pub fn vit_giant_14() -> Self {
        Self {
            embed_dim: 1408,
            predictor_embed_dim: 704,
            num_encoder_layers: 40,
            num_predictor_layers: 12,
            num_heads: 16,
            patch_size: (14, 14),
            tubelet_size: (2, 14, 14),
            ema_momentum: 0.996,
        }
    }
}

/// 用于 [`JepaConfig`] 的构建器，提供可链式调用的设置方法。
///
/// # 示例
///
/// ```
/// use jepa_core::config::JepaConfigBuilder;
///
/// let config = JepaConfigBuilder::new()
///     .embed_dim(512)
///     .num_heads(8)
///     .num_encoder_layers(12)
///     .build()
///     .expect("config should be valid");
/// assert_eq!(config.embed_dim, 512);
/// assert_eq!(config.head_dim(), 64);
/// ```
#[derive(Debug, Clone)]
pub struct JepaConfigBuilder {
    config: JepaConfig,
}

impl JepaConfigBuilder {
    /// 基于默认配置创建新的构建器。
    pub fn new() -> Self {
        Self {
            config: JepaConfig::default(),
        }
    }

    /// 基于命名预设创建构建器。
    pub fn from_preset(config: JepaConfig) -> Self {
        Self { config }
    }

    /// 设置编码器的嵌入维度。
    pub fn embed_dim(mut self, dim: usize) -> Self {
        self.config.embed_dim = dim;
        self
    }

    /// 设置预测器的嵌入维度。
    pub fn predictor_embed_dim(mut self, dim: usize) -> Self {
        self.config.predictor_embed_dim = dim;
        self
    }

    /// 设置编码器的 Transformer 层数。
    pub fn num_encoder_layers(mut self, n: usize) -> Self {
        self.config.num_encoder_layers = n;
        self
    }

    /// 设置预测器的 Transformer 层数。
    pub fn num_predictor_layers(mut self, n: usize) -> Self {
        self.config.num_predictor_layers = n;
        self
    }

    /// 设置注意力头数。
    pub fn num_heads(mut self, n: usize) -> Self {
        self.config.num_heads = n;
        self
    }

    /// 设置图像的图块大小 `(height, width)`。
    pub fn patch_size(mut self, h: usize, w: usize) -> Self {
        self.config.patch_size = (h, w);
        self
    }

    /// 设置视频的 tubelet 大小 `(temporal, height, width)`。
    pub fn tubelet_size(mut self, t: usize, h: usize, w: usize) -> Self {
        self.config.tubelet_size = (t, h, w);
        self
    }

    /// 设置 EMA 动量。
    pub fn ema_momentum(mut self, m: f64) -> Self {
        self.config.ema_momentum = m;
        self
    }

    /// 构建并校验配置。
    ///
    /// 若校验失败则返回 `Err(ConfigError)`。
    pub fn build(self) -> Result<JepaConfig, ConfigError> {
        self.config.validate()?;
        Ok(self.config)
    }
}

impl Default for JepaConfigBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl Default for JepaConfig {
    fn default() -> Self {
        Self {
            embed_dim: 256,
            predictor_embed_dim: 128,
            num_encoder_layers: 12,
            num_predictor_layers: 6,
            num_heads: 8,
            patch_size: (16, 16),
            tubelet_size: (2, 16, 16),
            ema_momentum: 0.996,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_config_is_valid() {
        let config = JepaConfig::default();
        assert!(config.validate().is_ok());
    }

    #[test]
    fn test_head_dim() {
        let config = JepaConfig::default();
        assert_eq!(config.head_dim(), 32); // 256 / 8
    }

    #[test]
    fn test_zero_embed_dim_rejected() {
        let config = JepaConfig {
            embed_dim: 0,
            ..JepaConfig::default()
        };
        assert!(matches!(
            config.validate(),
            Err(ConfigError::ZeroEmbedDim(0))
        ));
    }

    #[test]
    fn test_head_dim_mismatch_rejected() {
        let config = JepaConfig {
            embed_dim: 255,
            ..JepaConfig::default()
        };
        assert!(matches!(
            config.validate(),
            Err(ConfigError::HeadDimMismatch { .. })
        ));
    }

    #[test]
    fn test_invalid_momentum_rejected() {
        let config = JepaConfig {
            ema_momentum: 1.5,
            ..JepaConfig::default()
        };
        assert!(matches!(
            config.validate(),
            Err(ConfigError::InvalidMomentum(_))
        ));
    }

    #[test]
    fn test_negative_momentum_rejected() {
        let config = JepaConfig {
            ema_momentum: -0.1,
            ..JepaConfig::default()
        };
        assert!(matches!(
            config.validate(),
            Err(ConfigError::InvalidMomentum(_))
        ));
    }

    #[test]
    fn test_zero_patch_size_rejected() {
        let config = JepaConfig {
            patch_size: (0, 16),
            ..JepaConfig::default()
        };
        assert!(matches!(
            config.validate(),
            Err(ConfigError::ZeroPatchSize(0, 16))
        ));
    }

    #[test]
    fn test_config_serialization_roundtrip() {
        let config = JepaConfig::default();
        let json = serde_json::to_string(&config).unwrap();
        let deserialized: JepaConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(deserialized.embed_dim, config.embed_dim);
        assert_eq!(deserialized.num_heads, config.num_heads);
    }

    // --- 预设测试 ---

    #[test]
    fn test_vit_base_16_is_valid() {
        let config = JepaConfig::vit_base_16();
        assert!(config.validate().is_ok());
        assert_eq!(config.embed_dim, 768);
        assert_eq!(config.num_heads, 12);
        assert_eq!(config.head_dim(), 64);
    }

    #[test]
    fn test_vit_large_16_is_valid() {
        let config = JepaConfig::vit_large_16();
        assert!(config.validate().is_ok());
        assert_eq!(config.embed_dim, 1024);
        assert_eq!(config.num_heads, 16);
        assert_eq!(config.head_dim(), 64);
    }

    #[test]
    fn test_vit_huge_14_is_valid() {
        let config = JepaConfig::vit_huge_14();
        assert!(config.validate().is_ok());
        assert_eq!(config.embed_dim, 1280);
        assert_eq!(config.num_encoder_layers, 32);
        assert_eq!(config.patch_size, (14, 14));
    }

    #[test]
    fn test_vit_giant_14_is_valid() {
        let config = JepaConfig::vit_giant_14();
        assert!(config.validate().is_ok());
        assert_eq!(config.embed_dim, 1408);
        assert_eq!(config.num_encoder_layers, 40);
    }

    // --- 构建器测试 ---

    #[test]
    fn test_builder_default_is_valid() {
        let config = JepaConfigBuilder::new().build().unwrap();
        assert_eq!(config.embed_dim, 256);
    }

    #[test]
    fn test_builder_custom_embed_dim() {
        let config = JepaConfigBuilder::new()
            .embed_dim(512)
            .num_heads(8)
            .build()
            .unwrap();
        assert_eq!(config.embed_dim, 512);
        assert_eq!(config.head_dim(), 64);
    }

    #[test]
    fn test_builder_from_preset() {
        let config = JepaConfigBuilder::from_preset(JepaConfig::vit_huge_14())
            .ema_momentum(0.999)
            .build()
            .unwrap();
        assert_eq!(config.embed_dim, 1280);
        assert!((config.ema_momentum - 0.999).abs() < 1e-10);
    }

    #[test]
    fn test_builder_validates_on_build() {
        let result = JepaConfigBuilder::new()
            .embed_dim(255) // 不能被 8 个头整除
            .build();
        assert!(result.is_err());
    }

    #[test]
    fn test_builder_all_setters() {
        let config = JepaConfigBuilder::new()
            .embed_dim(384)
            .predictor_embed_dim(192)
            .num_encoder_layers(6)
            .num_predictor_layers(3)
            .num_heads(6)
            .patch_size(8, 8)
            .tubelet_size(4, 8, 8)
            .ema_momentum(0.999)
            .build()
            .unwrap();
        assert_eq!(config.embed_dim, 384);
        assert_eq!(config.predictor_embed_dim, 192);
        assert_eq!(config.num_encoder_layers, 6);
        assert_eq!(config.num_predictor_layers, 3);
        assert_eq!(config.num_heads, 6);
        assert_eq!(config.patch_size, (8, 8));
        assert_eq!(config.tubelet_size, (4, 8, 8));
        assert!((config.ema_momentum - 0.999).abs() < 1e-10);
    }
}
