//! 针对一个微型生成数据集运行真实的 `jepa train` 图像文件夹路径。
//!
//! 该示例在 `target/example-data/jepa/demo-image-folder` 下创建一个
//! 包含少量 PNG 文件的递归数据集目录，然后将该目录传入
//! CLI 所用的同一严格训练命令。
//!
//! 运行方式：
//!
//! ```bash
//! cargo run -p jepa --example train_image_folder_demo
//! ```

use anyhow::Result;

fn main() -> Result<()> {
    let prepared = jepa::demo::prepare_demo_image_folder()?;

    println!("Using demo image folder dataset:");
    println!("  {}", prepared.root.display());
    println!("  {} images", jepa::demo::DEMO_IMAGE_COUNT);
    println!();

    jepa::commands::train::run(jepa::demo::image_folder_demo_args(prepared.root))
}
