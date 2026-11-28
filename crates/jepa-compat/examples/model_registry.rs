//! 浏览 Facebook Research 预训练 JEPA 模型的注册表。
//!
//! 列出所有已知预训练模型及其架构细节、下载 URL 和参数数量。
//!
//! ## 运行
//!
//! ```bash
//! cargo run -p jepa-compat --example model_registry
//! ```

use jepa_compat::registry;

fn main() {
    println!("=== Pretrained JEPA Model Registry ===\n");

    // 打印格式化表格
    print!("{}", registry::format_model_table());
    println!();

    // 显示每个模型的详细信息
    println!("--- Detailed Model Information ---\n");
    for model in registry::list_models() {
        println!("{}", model.name);
        println!("  Family:       {}", model.family);
        println!("  Architecture: {}", model.architecture);
        println!("  Parameters:   {}", model.param_count_human());
        println!(
            "  Resolution:   {}x{}",
            model.resolution.0, model.resolution.1
        );
        println!(
            "  Patch size:   {}x{}",
            model.patch_size.0, model.patch_size.1
        );
        println!("  Patches:      {}", model.num_patches());
        println!("  Embed dim:    {}", model.embed_dim);
        println!("  Layers:       {}", model.num_layers);
        println!("  Heads:        {}", model.num_heads);
        println!("  MLP dim:      {}", model.mlp_dim);
        println!("  Dataset:      {}", model.pretrained_on);
        println!("  Format:       {}", model.checkpoint_format);
        println!("  Source:       {}", model.source_repo);
        if let Some(url) = model.huggingface_url {
            println!("  HuggingFace:  {}", url);
        }
        if let Some(url) = model.weights_url {
            println!("  Weights:      {}", url);
        }
        println!();
    }

    // 演示如何使用搜索
    println!("--- Model Search ---\n");
    let queries = ["vit-h/14", "giant", "v-jepa"];
    for query in &queries {
        match registry::find_model(query) {
            Some(model) => println!("  find_model(\"{}\") -> {}", query, model.name),
            None => println!("  find_model(\"{}\") -> not found", query),
        }
    }
    println!();

    // 显示 I-JEPA 与 V-JEPA 的分类统计
    println!("--- By Family ---\n");
    println!("  I-JEPA models: {}", registry::list_ijepa_models().len());
    println!("  V-JEPA models: {}", registry::list_vjepa_models().len());
}
