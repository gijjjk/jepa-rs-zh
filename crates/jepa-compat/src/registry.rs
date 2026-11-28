//! Facebook Research 预训练 JEPA 模型的注册表。
//!
//! 提供官方预训练 JEPA 模型的元数据、下载 URL 以及对应的架构配置。
//! 使用 [`list_models`] 发现可用模型，使用 [`find_model`] 按名称查找模型。
//!
//! ## 可用模型
//!
//! | 模型 | 架构 | 分辨率 | 参数 | 系列 |
//! |-------|-------------|-----------|--------|--------|
//! | I-JEPA ViT-H/14 | ViT-Huge，图块 14 | 224×224 | 632 M | I-JEPA |
//! | I-JEPA ViT-H/16-448 | ViT-Huge，图块 16 | 448×448 | 632 M | I-JEPA |
//! | I-JEPA ViT-G/16 | ViT-Giant，图块 16 | 224×224 | 1.0 B | I-JEPA |
//! | V-JEPA ViT-L/16 | ViT-Large，图块 16 | 224×224 | 307 M | V-JEPA |
//! | V-JEPA ViT-H/16 | ViT-Huge，图块 16 | 224×224 | 632 M | V-JEPA |
//! | V-JEPA 2 ViT-g/14 | ViT-giant，图块 14 | 224×224 | 1.0 B | V-JEPA 2 |
//!
//! ## 示例
//!
//! ```
//! use jepa_compat::registry::{PretrainedModel, list_models};
//!
//! for model in list_models() {
//!     println!("{}: {} params, {}", model.name, model.param_count_human(), model.architecture);
//! }
//! ```

/// 可供下载的预训练 JEPA 模型。
#[derive(Debug, Clone)]
pub struct PretrainedModel {
    /// 人类可读的模型名称。
    pub name: &'static str,
    /// 模型架构描述。
    pub architecture: &'static str,
    /// 模型系列（I-JEPA、V-JEPA、V-JEPA 2）。
    pub family: ModelFamily,
    /// 输入图像分辨率（高度、宽度）。
    pub resolution: (usize, usize),
    /// 图块大小（高度、宽度）。
    pub patch_size: (usize, usize),
    /// 嵌入维度。
    pub embed_dim: usize,
    /// Transformer 层数。
    pub num_layers: usize,
    /// 注意力（attention）头数。
    pub num_heads: usize,
    /// MLP 隐藏维度。
    pub mlp_dim: usize,
    /// 近似参数数量。
    pub num_params: u64,
    /// HuggingFace 模型中心 URL（若可用）。
    pub huggingface_url: Option<&'static str>,
    /// 权重的直接下载 URL。
    pub weights_url: Option<&'static str>,
    /// 包含参考实现的 GitHub 仓库。
    pub source_repo: &'static str,
    /// 原始权重的检查点格式。
    pub checkpoint_format: CheckpointFormat,
    /// 预训练数据集。
    pub pretrained_on: &'static str,
}

impl PretrainedModel {
    /// 人类可读的参数数量（例如 "632M"、"1.0B"）。
    pub fn param_count_human(&self) -> String {
        if self.num_params >= 1_000_000_000 {
            format!("{:.1}B", self.num_params as f64 / 1e9)
        } else {
            format!("{}M", self.num_params / 1_000_000)
        }
    }

    /// 模型输入分辨率对应的图块数量。
    pub fn num_patches(&self) -> usize {
        let grid_h = self.resolution.0 / self.patch_size.0;
        let grid_w = self.resolution.1 / self.patch_size.1;
        grid_h * grid_w
    }
}

/// JEPA 模型系列。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFamily {
    /// 图像 JEPA（Assran 等，2023）。
    IJepa,
    /// 视频 JEPA（Bardes 等，2024）。
    VJepa,
    /// 视频 JEPA 2（Bardes 等，2025）。
    VJepa2,
    /// 因果 JEPA —— 以对象为中心的世界模型（Nam 等，2025）。
    CJepa,
}

impl std::fmt::Display for ModelFamily {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::IJepa => write!(f, "I-JEPA"),
            Self::VJepa => write!(f, "V-JEPA"),
            Self::VJepa2 => write!(f, "V-JEPA 2"),
            Self::CJepa => write!(f, "C-JEPA"),
        }
    }
}

/// 原始预训练检查点的格式。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckpointFormat {
    /// PyTorch state_dict（`.pth` 或 `.pt`）。
    PyTorchStateDict,
    /// SafeTensors 格式（`.safetensors`）。
    SafeTensors,
}

impl std::fmt::Display for CheckpointFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::PyTorchStateDict => write!(f, "PyTorch (.pth)"),
            Self::SafeTensors => write!(f, "SafeTensors (.safetensors)"),
        }
    }
}

/// 在 ImageNet-1K 上以 224x224 预训练的 I-JEPA ViT-Huge/14。
pub const IJEPA_VIT_H14_IN1K: PretrainedModel = PretrainedModel {
    name: "I-JEPA ViT-H/14 IN1K",
    architecture: "ViT-Huge/14",
    family: ModelFamily::IJepa,
    resolution: (224, 224),
    patch_size: (14, 14),
    embed_dim: 1280,
    num_layers: 32,
    num_heads: 16,
    mlp_dim: 5120,
    num_params: 632_000_000,
    huggingface_url: Some("https://huggingface.co/facebook/ijepa_vith14_1k"),
    weights_url: Some("https://dl.fbaipublicfiles.com/ijepa/IN1K-vit.h.14-300e.pth.tar"),
    source_repo: "https://github.com/facebookresearch/ijepa",
    checkpoint_format: CheckpointFormat::PyTorchStateDict,
    pretrained_on: "ImageNet-1K",
};

/// 在 ImageNet-1K 上以 448x448 预训练的 I-JEPA ViT-Huge/16。
pub const IJEPA_VIT_H16_448_IN1K: PretrainedModel = PretrainedModel {
    name: "I-JEPA ViT-H/16-448 IN1K",
    architecture: "ViT-Huge/16",
    family: ModelFamily::IJepa,
    resolution: (448, 448),
    patch_size: (16, 16),
    embed_dim: 1280,
    num_layers: 32,
    num_heads: 16,
    mlp_dim: 5120,
    num_params: 632_000_000,
    huggingface_url: Some("https://huggingface.co/facebook/ijepa_vith16_448"),
    weights_url: Some("https://dl.fbaipublicfiles.com/ijepa/IN1K-vit.h.16.448-300e.pth.tar"),
    source_repo: "https://github.com/facebookresearch/ijepa",
    checkpoint_format: CheckpointFormat::PyTorchStateDict,
    pretrained_on: "ImageNet-1K",
};

/// 在 ImageNet-22K 上以 224x224 预训练的 I-JEPA ViT-Giant/16。
pub const IJEPA_VIT_G16_IN22K: PretrainedModel = PretrainedModel {
    name: "I-JEPA ViT-G/16 IN22K",
    architecture: "ViT-Giant/16",
    family: ModelFamily::IJepa,
    resolution: (224, 224),
    patch_size: (16, 16),
    embed_dim: 1408,
    num_layers: 40,
    num_heads: 16,
    mlp_dim: 6144,
    num_params: 1_012_000_000,
    huggingface_url: None,
    weights_url: Some("https://dl.fbaipublicfiles.com/ijepa/IN22K-vit.g.16-600e.pth.tar"),
    source_repo: "https://github.com/facebookresearch/ijepa",
    checkpoint_format: CheckpointFormat::PyTorchStateDict,
    pretrained_on: "ImageNet-22K",
};

/// 在 ImageNet-22K 上以 224x224 预训练的 I-JEPA ViT-Huge/14。
pub const IJEPA_VIT_H14_IN22K: PretrainedModel = PretrainedModel {
    name: "I-JEPA ViT-H/14 IN22K",
    architecture: "ViT-Huge/14",
    family: ModelFamily::IJepa,
    resolution: (224, 224),
    patch_size: (14, 14),
    embed_dim: 1280,
    num_layers: 32,
    num_heads: 16,
    mlp_dim: 5120,
    num_params: 632_000_000,
    huggingface_url: None,
    weights_url: Some("https://dl.fbaipublicfiles.com/ijepa/IN22K-vit.h.14-900e.pth.tar"),
    source_repo: "https://github.com/facebookresearch/ijepa",
    checkpoint_format: CheckpointFormat::PyTorchStateDict,
    pretrained_on: "ImageNet-22K",
};

/// 在 VideoMix2M 上预训练的 V-JEPA ViT-Large/16。
pub const VJEPA_VIT_L16: PretrainedModel = PretrainedModel {
    name: "V-JEPA ViT-L/16",
    architecture: "ViT-Large/16",
    family: ModelFamily::VJepa,
    resolution: (224, 224),
    patch_size: (16, 16),
    embed_dim: 1024,
    num_layers: 24,
    num_heads: 16,
    mlp_dim: 4096,
    num_params: 304_000_000,
    huggingface_url: None,
    weights_url: Some("https://dl.fbaipublicfiles.com/jepa/vit.l.16-k400-300e.pth.tar"),
    source_repo: "https://github.com/facebookresearch/jepa",
    checkpoint_format: CheckpointFormat::PyTorchStateDict,
    pretrained_on: "VideoMix2M",
};

/// 在 VideoMix2M 上预训练的 V-JEPA ViT-Huge/16。
pub const VJEPA_VIT_H16: PretrainedModel = PretrainedModel {
    name: "V-JEPA ViT-H/16",
    architecture: "ViT-Huge/16",
    family: ModelFamily::VJepa,
    resolution: (224, 224),
    patch_size: (16, 16),
    embed_dim: 1280,
    num_layers: 32,
    num_heads: 16,
    mlp_dim: 5120,
    num_params: 632_000_000,
    huggingface_url: None,
    weights_url: Some("https://dl.fbaipublicfiles.com/jepa/vit.h.16-k400-300e.pth.tar"),
    source_repo: "https://github.com/facebookresearch/jepa",
    checkpoint_format: CheckpointFormat::PyTorchStateDict,
    pretrained_on: "VideoMix2M",
};

/// 列出所有已知的预训练 JEPA 模型。
pub fn list_models() -> Vec<&'static PretrainedModel> {
    vec![
        &IJEPA_VIT_H14_IN1K,
        &IJEPA_VIT_H16_448_IN1K,
        &IJEPA_VIT_H14_IN22K,
        &IJEPA_VIT_G16_IN22K,
        &VJEPA_VIT_L16,
        &VJEPA_VIT_H16,
    ]
}

/// 仅列出 I-JEPA 模型。
pub fn list_ijepa_models() -> Vec<&'static PretrainedModel> {
    list_models()
        .into_iter()
        .filter(|m| m.family == ModelFamily::IJepa)
        .collect()
}

/// 仅列出 V-JEPA 模型。
pub fn list_vjepa_models() -> Vec<&'static PretrainedModel> {
    list_models()
        .into_iter()
        .filter(|m| m.family == ModelFamily::VJepa)
        .collect()
}

/// 仅列出 C-JEPA 模型。
pub fn list_cjepa_models() -> Vec<&'static PretrainedModel> {
    list_models()
        .into_iter()
        .filter(|m| m.family == ModelFamily::CJepa)
        .collect()
}

/// 按名称查找模型（不区分大小写的子串匹配）。
pub fn find_model(query: &str) -> Option<&'static PretrainedModel> {
    let query_lower = query.to_lowercase();
    list_models()
        .into_iter()
        .find(|m| m.name.to_lowercase().contains(&query_lower))
}

/// 打印包含所有可用模型的格式化表格。
pub fn format_model_table() -> String {
    let mut table = String::new();
    table.push_str(
        "┌─────────────────────────────┬──────────────┬───────────┬────────┬──────────────┐\n",
    );
    table.push_str(
        "│ Model                       │ Architecture │ Params    │ Input  │ Dataset      │\n",
    );
    table.push_str(
        "├─────────────────────────────┼──────────────┼───────────┼────────┼──────────────┤\n",
    );

    for model in list_models() {
        table.push_str(&format!(
            "│ {:<27} │ {:<12} │ {:<9} │ {:>3}x{:<3}│ {:<12} │\n",
            model.name,
            model.architecture,
            model.param_count_human(),
            model.resolution.0,
            model.resolution.1,
            model.pretrained_on,
        ));
    }

    table.push_str(
        "└─────────────────────────────┴──────────────┴───────────┴────────┴──────────────┘\n",
    );
    table
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_list_models_non_empty() {
        assert!(!list_models().is_empty());
    }

    #[test]
    fn test_ijepa_models_are_ijepa() {
        for model in list_ijepa_models() {
            assert_eq!(model.family, ModelFamily::IJepa);
        }
    }

    #[test]
    fn test_vjepa_models_are_vjepa() {
        for model in list_vjepa_models() {
            assert_eq!(model.family, ModelFamily::VJepa);
        }
    }

    #[test]
    fn test_param_count_human_millions() {
        assert_eq!(IJEPA_VIT_H14_IN1K.param_count_human(), "632M");
    }

    #[test]
    fn test_param_count_human_billions() {
        assert_eq!(IJEPA_VIT_G16_IN22K.param_count_human(), "1.0B");
    }

    #[test]
    fn test_num_patches_h14() {
        // 224 / 14 = 16，16 * 16 = 256
        assert_eq!(IJEPA_VIT_H14_IN1K.num_patches(), 256);
    }

    #[test]
    fn test_num_patches_h16_448() {
        // 448 / 16 = 28，28 * 28 = 784
        assert_eq!(IJEPA_VIT_H16_448_IN1K.num_patches(), 784);
    }

    #[test]
    fn test_num_patches_g16() {
        // 224 / 16 = 14，14 * 14 = 196
        assert_eq!(IJEPA_VIT_G16_IN22K.num_patches(), 196);
    }

    #[test]
    fn test_find_model_by_name() {
        let model = find_model("vit-h/14").unwrap();
        assert_eq!(model.embed_dim, 1280);
        assert_eq!(model.patch_size, (14, 14));
    }

    #[test]
    fn test_find_model_case_insensitive() {
        let model = find_model("VIT-G/16").unwrap();
        assert_eq!(model.family, ModelFamily::IJepa);
    }

    #[test]
    fn test_find_model_not_found() {
        assert!(find_model("nonexistent-model-xyz").is_none());
    }

    #[test]
    fn test_all_models_have_source_repo() {
        for model in list_models() {
            assert!(!model.source_repo.is_empty());
        }
    }

    #[test]
    fn test_all_models_have_weights_url() {
        for model in list_models() {
            assert!(model.weights_url.is_some());
        }
    }

    #[test]
    fn test_model_family_display() {
        assert_eq!(format!("{}", ModelFamily::IJepa), "I-JEPA");
        assert_eq!(format!("{}", ModelFamily::VJepa), "V-JEPA");
        assert_eq!(format!("{}", ModelFamily::VJepa2), "V-JEPA 2");
        assert_eq!(format!("{}", ModelFamily::CJepa), "C-JEPA");
    }

    #[test]
    fn test_cjepa_models_are_cjepa() {
        for model in list_cjepa_models() {
            assert_eq!(model.family, ModelFamily::CJepa);
        }
    }

    #[test]
    fn test_checkpoint_format_display() {
        assert_eq!(
            format!("{}", CheckpointFormat::PyTorchStateDict),
            "PyTorch (.pth)"
        );
        assert_eq!(
            format!("{}", CheckpointFormat::SafeTensors),
            "SafeTensors (.safetensors)"
        );
    }

    #[test]
    fn test_format_model_table() {
        let table = format_model_table();
        assert!(table.contains("I-JEPA"));
        assert!(table.contains("V-JEPA"));
        assert!(table.contains("632M"));
    }

    #[test]
    fn test_model_dimensions_consistent() {
        for model in list_models() {
            assert!(model.embed_dim > 0);
            assert!(model.num_layers > 0);
            assert!(model.num_heads > 0);
            assert_eq!(
                model.embed_dim % model.num_heads,
                0,
                "{}: embed_dim must be divisible by num_heads",
                model.name
            );
            assert!(model.resolution.0 % model.patch_size.0 == 0);
            assert!(model.resolution.1 % model.patch_size.1 == 0);
        }
    }
}
