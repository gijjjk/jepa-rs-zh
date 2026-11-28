//! 运行真实的 `jepa train` 合成数据回退路径。
//!
//! 该示例保留完整的严格掩码图像优化器/EMA 训练循环，但使用随机张量，
//! 而非从磁盘加载数据集。
//!
//! 运行方式：
//!
//! ```bash
//! cargo run -p jepa --example train_synthetic_demo
//! ```

use anyhow::Result;

fn main() -> Result<()> {
    jepa::commands::train::run(jepa::demo::synthetic_demo_args())
}
