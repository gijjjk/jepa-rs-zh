//! 为 `jepa train --dataset-dir` 生成一个微型递归图像文件夹数据集。
//!
//! 图像创建在 `target/example-data/jepa/demo-image-folder` 下，
//! 因此仓库无需为冒烟演示提交二进制资源。
//!
//! 运行方式：
//!
//! ```bash
//! cargo run -p jepa --example prepare_demo_image_folder
//! ```

use anyhow::Result;

fn main() -> Result<()> {
    let prepared = jepa::demo::prepare_demo_image_folder()?;

    println!("Prepared demo image folder at:");
    println!("  {}", prepared.root.display());
    println!();
    println!("Images:");
    for relative_path in &prepared.files {
        println!("  {}", relative_path);
    }
    println!();
    println!("Direct CLI run:");
    println!("  cargo run -p jepa -- train --preset vit-small-16 --steps 2 --batch-size 2 \\");
    println!(
        "    --dataset-dir {} --resize 256 --crop-size 224 --shuffle --dataset-limit {}",
        prepared.root.display(),
        jepa::demo::DEMO_IMAGE_COUNT
    );

    Ok(())
}
