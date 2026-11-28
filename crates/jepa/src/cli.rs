use clap::{Parser, Subcommand, ValueEnum};
use std::path::PathBuf;

/// jepa — jepa-rs 工作区的统一命令行界面（CLI）
///
/// 不指定子命令直接运行将启动交互式终端用户界面（TUI）仪表盘。
#[derive(Parser)]
#[command(
    name = "jepa",
    version,
    about = "JEPA toolkit — train, inspect, and run Joint-Embedding Predictive Architecture models",
    long_about = None,
    after_help = "Run `jepa` with no subcommand to launch the interactive TUI."
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<Command>,
}

#[derive(Subcommand)]
pub enum Command {
    /// 列出注册表中可用的预训练模型
    Models(ModelsArgs),
    /// 检查模型文件（safetensors 或 ONNX 元数据）
    Inspect(InspectArgs),
    /// 检查点操作（检查元数据、转换）
    Checkpoint(CheckpointArgs),
    /// 启动训练运行
    Train(Box<TrainArgs>),
    /// 通过模型编码输入以生成嵌入
    Encode(EncodeArgs),
    /// 启动交互式 TUI 仪表盘
    Tui,
}

#[derive(Parser)]
pub struct ModelsArgs {
    /// 按模型系列筛选
    #[arg(short, long)]
    pub family: Option<ModelFamilyFilter>,

    /// 显示指定模型的完整详情
    #[arg(short, long)]
    pub name: Option<String>,
}

#[derive(Clone, ValueEnum)]
pub enum ModelFamilyFilter {
    Ijepa,
    Vjepa,
    Cjepa,
}

#[derive(Parser)]
pub struct InspectArgs {
    /// 模型文件路径（.safetensors 或 .onnx）
    #[arg(value_name = "FILE")]
    pub path: PathBuf,
}

#[derive(Parser)]
pub struct CheckpointArgs {
    /// 检查点文件路径
    #[arg(value_name = "FILE")]
    pub path: PathBuf,

    /// 加载时应用的键映射预设
    #[arg(short, long, default_value = "ijepa")]
    pub keymap: KeymapPreset,

    /// 显示逐张量详情
    #[arg(long)]
    pub verbose: bool,
}

#[derive(Clone, Debug, ValueEnum)]
pub enum KeymapPreset {
    Ijepa,
    Vjepa,
    None,
}

#[derive(Parser)]
pub struct TrainArgs {
    /// 模型架构预设
    #[arg(short, long, default_value = "vit-base-16")]
    pub preset: ArchPreset,

    /// 训练总步数
    #[arg(long, default_value_t = 1000)]
    pub steps: usize,

    /// 预热步数
    #[arg(long, default_value_t = 100)]
    pub warmup: usize,

    /// 峰值学习率
    #[arg(long, default_value_t = 1e-3)]
    pub lr: f64,

    /// 批大小
    #[arg(long, default_value_t = 1)]
    pub batch_size: usize,

    /// 可选的 safetensors 数据集文件，包含图像张量 `[N, C, H, W]`
    #[arg(long, conflicts_with = "dataset_dir")]
    pub dataset: Option<PathBuf>,

    /// 从 `--dataset` 读取的张量键
    #[arg(long, default_value = "images")]
    pub dataset_key: String,

    /// 可选的图像文件目录/树（`jpg`、`jpeg`、`png`、`webp`）
    #[arg(long, value_name = "PATH", conflicts_with = "dataset")]
    pub dataset_dir: Option<PathBuf>,

    /// 中心裁剪前调整图像短边尺寸（仅 `--dataset-dir`）
    #[arg(long, value_name = "INT", requires = "dataset_dir")]
    pub resize: Option<usize>,

    /// 调整尺寸后的最终方形裁剪尺寸（仅 `--dataset-dir`）
    #[arg(long, value_name = "INT", requires = "dataset_dir")]
    pub crop_size: Option<usize>,

    /// 图像文件夹归一化所需的通道均值 CSV（仅 `--dataset-dir`）
    #[arg(long, value_name = "CSV", requires = "dataset_dir")]
    pub mean: Option<String>,

    /// 图像文件夹归一化所需的通道标准差 CSV（仅 `--dataset-dir`）
    #[arg(long, value_name = "CSV", requires = "dataset_dir")]
    pub std: Option<String>,

    /// 将数据集模式限制为发现后的前 N 个样本
    #[arg(long, value_name = "INT")]
    pub dataset_limit: Option<usize>,

    /// 在数据集模式下于轮次边界打乱数据集顺序
    #[arg(long)]
    pub shuffle: bool,

    /// 掩码策略
    #[arg(long, default_value = "block")]
    pub masking: MaskingChoice,

    /// 能量函数
    #[arg(long, default_value = "l2")]
    pub energy: EnergyChoice,

    /// 坍缩正则化器
    #[arg(long, default_value = "vicreg")]
    pub regularizer: RegularizerChoice,

    /// 正则化权重
    #[arg(long, default_value_t = 0.01)]
    pub reg_weight: f64,

    /// EMA 基础动量
    #[arg(long, default_value_t = 0.996)]
    pub ema_momentum: f64,

    /// 日志间隔（步）
    #[arg(long, default_value_t = 10)]
    pub log_interval: usize,

    /// 检查点间隔（步）
    #[arg(long, default_value_t = 100)]
    pub checkpoint_interval: usize,

    /// 检查点输出目录
    #[arg(short, long, default_value = "./checkpoints")]
    pub output_dir: PathBuf,
}

#[derive(Clone, Debug, PartialEq, Eq, ValueEnum)]
pub enum ArchPreset {
    #[value(name = "vit-base-16", alias = "vit-base16")]
    VitBase16,
    #[value(name = "vit-small-16", alias = "vit-small16")]
    VitSmall16,
    #[value(name = "vit-large-16", alias = "vit-large16")]
    VitLarge16,
    #[value(name = "vit-huge-14", alias = "vit-huge14")]
    VitHuge14,
}

#[derive(Clone, Debug, ValueEnum)]
pub enum MaskingChoice {
    Block,
    MultiBlock,
    Object,
}

#[derive(Clone, Debug, ValueEnum)]
pub enum EnergyChoice {
    L2,
    Cosine,
    SmoothL1,
}

#[derive(Clone, Debug, ValueEnum)]
pub enum RegularizerChoice {
    Vicreg,
    BarlowTwins,
}

#[derive(Parser)]
pub struct EncodeArgs {
    /// 模型文件路径（.onnx 使用运行时，.safetensors 以 burn 原生方式加载，其他格式使用预设演示模式）
    #[arg(short, long)]
    pub model: PathBuf,

    /// 架构预设（用于 burn 原生模型，.onnx 会忽略）
    #[arg(short, long, default_value = "vit-base-16")]
    pub preset: ArchPreset,

    /// 图像尺寸（高度）
    #[arg(long, default_value_t = 224)]
    pub height: usize,

    /// 图像尺寸（宽度）
    #[arg(long, default_value_t = 224)]
    pub width: usize,

    /// 要编码的随机样本数量（演示模式）
    #[arg(long, default_value_t = 1)]
    pub num_samples: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn train_defaults_parse_with_documented_preset_name() {
        let cli = Cli::try_parse_from(["jepa", "train"]).expect("train defaults should parse");

        let Some(Command::Train(args)) = cli.command else {
            panic!("expected train subcommand");
        };
        assert_eq!(args.preset, ArchPreset::VitBase16);
    }

    #[test]
    fn encode_defaults_parse_with_documented_preset_name() {
        let cli = Cli::try_parse_from(["jepa", "encode", "--model", "model.onnx"])
            .expect("encode defaults should parse");

        let Some(Command::Encode(args)) = cli.command else {
            panic!("expected encode subcommand");
        };
        assert_eq!(args.preset, ArchPreset::VitBase16);
    }

    #[test]
    fn arch_preset_accepts_documented_and_legacy_aliases() {
        for preset in [
            "vit-base-16",
            "vit-base16",
            "vit-small-16",
            "vit-small16",
            "vit-large-16",
            "vit-large16",
            "vit-huge-14",
            "vit-huge14",
        ] {
            let cli = Cli::try_parse_from(["jepa", "train", "--preset", preset])
                .unwrap_or_else(|err| panic!("preset `{preset}` should parse: {err}"));

            let Some(Command::Train(_)) = cli.command else {
                panic!("expected train subcommand for preset `{preset}`");
            };
        }
    }

    #[test]
    fn train_accepts_optional_dataset_arguments() {
        let cli = Cli::try_parse_from([
            "jepa",
            "train",
            "--dataset",
            "train.safetensors",
            "--dataset-key",
            "images",
            "--dataset-limit",
            "4",
            "--shuffle",
        ])
        .expect("dataset-backed train flags should parse");

        let Some(Command::Train(args)) = cli.command else {
            panic!("expected train subcommand");
        };
        assert_eq!(
            args.dataset.as_deref(),
            Some(std::path::Path::new("train.safetensors"))
        );
        assert_eq!(args.dataset_key, "images");
        assert_eq!(args.dataset_limit, Some(4));
        assert!(args.shuffle);
    }

    #[test]
    fn train_accepts_image_folder_dataset_arguments() {
        let cli = Cli::try_parse_from([
            "jepa",
            "train",
            "--dataset-dir",
            "images/train",
            "--resize",
            "256",
            "--crop-size",
            "224",
            "--mean",
            "0.485,0.456,0.406",
            "--std",
            "0.229,0.224,0.225",
            "--shuffle",
        ])
        .expect("image-folder train flags should parse");

        let Some(Command::Train(args)) = cli.command else {
            panic!("expected train subcommand");
        };
        assert_eq!(
            args.dataset_dir.as_deref(),
            Some(std::path::Path::new("images/train"))
        );
        assert_eq!(args.resize, Some(256));
        assert_eq!(args.crop_size, Some(224));
        assert_eq!(args.mean.as_deref(), Some("0.485,0.456,0.406"));
        assert_eq!(args.std.as_deref(), Some("0.229,0.224,0.225"));
        assert!(args.shuffle);
    }

    #[test]
    fn train_rejects_multiple_dataset_sources() {
        let result = Cli::try_parse_from([
            "jepa",
            "train",
            "--dataset",
            "train.safetensors",
            "--dataset-dir",
            "images/train",
        ]);
        let err = match result {
            Ok(_) => panic!("multiple dataset sources should be rejected"),
            Err(err) => err,
        };

        let rendered = err.to_string();
        assert!(
            rendered.contains("--dataset") && rendered.contains("--dataset-dir"),
            "unexpected clap error: {rendered}"
        );
    }
}
