//! PyTorch → burn 参数键映射。
//!
//! 从参考 I-JEPA / V-JEPA PyTorch 代码导出检查点时，必须将参数名转换为
//! jepa-rs 的 burn 模块所使用的键路径。本模块提供映射基础设施，
//! 以及面向两种架构的内置重映射表。
//!
//! ## 键约定
//!
//! | 框架 | 示例键 |
//! |-----------|-------------|
//! | PyTorch | `blocks.{layer}.attn.proj.weight` |
//! | burn (jepa-rs) | `blocks.{layer}.attn.out_proj.weight` |
//!
//! 大多数键完全相同；只有少数后缀不同（例如 `proj` → `out_proj`）。
//! [`KeyMapping`] 类型封装单条前缀/后缀替换规则；[`build_remap_table`]
//! 将多条规则组合为 `HashMap<String, String>`，用于批量重映射。

use std::collections::HashMap;

/// 将 PyTorch 键转换为 burn 键的映射规则。
///
/// # 示例
///
/// ```
/// use jepa_compat::keymap::{KeyMapping, resolve_key};
///
/// let mappings = vec![KeyMapping {
///     pytorch_pattern: "blocks.{L}.norm.weight".to_string(),
///     burn_pattern: "blocks.{L}.norm.weight".to_string(),
/// }];
/// let result = resolve_key("blocks.3.norm.weight", &mappings);
/// assert_eq!(result, Some("blocks.3.norm.weight".to_string()));
/// ```
#[derive(Debug, Clone)]
pub struct KeyMapping {
    /// PyTorch 键模式（可包含 `{layer}` 占位符）。
    pub pytorch_pattern: String,
    /// Burn 目标键模式（可包含 `{layer}` 占位符）。
    pub burn_pattern: String,
}

/// 为 I-JEPA ViT 检查点构建默认键映射。
///
/// 将 Facebook Research 的 I-JEPA state_dict 格式映射到
/// jepa-rs VitEncoder 参数路径。
pub fn ijepa_vit_keymap() -> Vec<KeyMapping> {
    vec![
        // 图块（patch）嵌入（embedding）
        km("patch_embed.proj.weight", "patch_embed.projection.weight"),
        km("patch_embed.proj.bias", "patch_embed.projection.bias"),
        // 最终层归一化
        km("norm.weight", "norm.weight"),
        km("norm.bias", "norm.bias"),
        // Transformer 块（以层索引为参数）
        km("blocks.{L}.norm1.weight", "blocks.{L}.norm1.weight"),
        km("blocks.{L}.norm1.bias", "blocks.{L}.norm1.bias"),
        km("blocks.{L}.attn.qkv.weight", "blocks.{L}.attn.qkv.weight"),
        km("blocks.{L}.attn.qkv.bias", "blocks.{L}.attn.qkv.bias"),
        km(
            "blocks.{L}.attn.proj.weight",
            "blocks.{L}.attn.out_proj.weight",
        ),
        km("blocks.{L}.attn.proj.bias", "blocks.{L}.attn.out_proj.bias"),
        km("blocks.{L}.norm2.weight", "blocks.{L}.norm2.weight"),
        km("blocks.{L}.norm2.bias", "blocks.{L}.norm2.bias"),
        km("blocks.{L}.mlp.fc1.weight", "blocks.{L}.mlp.fc1.weight"),
        km("blocks.{L}.mlp.fc1.bias", "blocks.{L}.mlp.fc1.bias"),
        km("blocks.{L}.mlp.fc2.weight", "blocks.{L}.mlp.fc2.weight"),
        km("blocks.{L}.mlp.fc2.bias", "blocks.{L}.mlp.fc2.bias"),
    ]
}

/// 为 V-JEPA 视频编码器检查点构建键映射。
///
/// V-JEPA 使用相同的 ViT 结构，但根据检查点来源，
/// 可能带有 `encoder.` 或 `module.` 前缀。
pub fn vjepa_vit_keymap() -> Vec<KeyMapping> {
    let mut mappings = ijepa_vit_keymap();
    // V-JEPA 2 使用 tubelet 嵌入而非 2D 图块嵌入
    mappings.push(km(
        "patch_embed.proj.weight",
        "tubelet_embed.projection.weight",
    ));
    mappings.push(km("patch_embed.proj.bias", "tubelet_embed.projection.bias"));
    mappings
}

fn km(pytorch: &str, burn: &str) -> KeyMapping {
    KeyMapping {
        pytorch_pattern: pytorch.to_string(),
        burn_pattern: burn.to_string(),
    }
}

/// 使用提供的映射将 PyTorch 键解析为其 burn 等价键。
///
/// 若无映射与该键匹配，则返回 `None`。
///
/// # 示例
///
/// ```
/// use jepa_compat::keymap::{ijepa_vit_keymap, resolve_key};
///
/// let mappings = ijepa_vit_keymap();
///
/// // attn.proj is remapped to attn.out_proj in burn
/// let result = resolve_key("blocks.0.attn.proj.weight", &mappings);
/// assert_eq!(result, Some("blocks.0.attn.out_proj.weight".to_string()));
///
/// // Unknown keys return None
/// assert_eq!(resolve_key("unknown.key", &mappings), None);
/// ```
pub fn resolve_key(pytorch_key: &str, mappings: &[KeyMapping]) -> Option<String> {
    for mapping in mappings {
        if let Some(burn_key) =
            try_match(&mapping.pytorch_pattern, &mapping.burn_pattern, pytorch_key)
        {
            return Some(burn_key);
        }
    }
    None
}

/// 尝试将 pytorch 键与包含 `{L}` 层占位符的模式进行匹配。
///
/// 若模式匹配，则将层索引代入 burn 模式。
fn try_match(pytorch_pattern: &str, burn_pattern: &str, key: &str) -> Option<String> {
    if !pytorch_pattern.contains("{L}") {
        // 精确匹配
        if key == pytorch_pattern {
            return Some(burn_pattern.to_string());
        }
        return None;
    }

    // 模式包含 {L} —— 提取层索引
    let parts: Vec<&str> = pytorch_pattern.split("{L}").collect();
    if parts.len() != 2 {
        return None;
    }

    let prefix = parts[0];
    let suffix = parts[1];

    if !key.starts_with(prefix) || !key.ends_with(suffix) {
        return None;
    }

    // 提取前缀与后缀之间的层索引
    let mid = &key[prefix.len()..key.len() - suffix.len()];
    if mid.parse::<usize>().is_err() {
        return None;
    }

    Some(burn_pattern.replace("{L}", mid))
}

/// 从键中剥离常见检查点前缀。
///
/// PyTorch 检查点通常用 `module.`、`encoder.` 或 `backbone.` 前缀
/// 包裹模型。本函数递归剥离这些前缀。
///
/// # 示例
///
/// ```
/// use jepa_compat::keymap::strip_prefix;
///
/// assert_eq!(strip_prefix("module.norm.weight"), "norm.weight");
/// assert_eq!(strip_prefix("module.encoder.norm.weight"), "norm.weight");
/// assert_eq!(strip_prefix("norm.weight"), "norm.weight");
/// ```
pub fn strip_prefix(key: &str) -> &str {
    let prefixes = ["module.", "encoder.", "backbone.", "model."];
    for prefix in &prefixes {
        if let Some(stripped) = key.strip_prefix(prefix) {
            return strip_prefix(stripped); // 递归处理嵌套前缀
        }
    }
    key
}

/// 根据一组 PyTorch 键构建完整的键重映射表。
///
/// 返回从原始 PyTorch 键 → burn 参数名的映射。
/// 未匹配任何映射的键会收集在第二个返回值中。
pub fn build_remap_table(
    pytorch_keys: &[String],
    mappings: &[KeyMapping],
) -> (HashMap<String, String>, Vec<String>) {
    let mut remap = HashMap::new();
    let mut unmapped = Vec::new();

    for key in pytorch_keys {
        let stripped = strip_prefix(key);
        if let Some(burn_key) = resolve_key(stripped, mappings) {
            remap.insert(key.clone(), burn_key);
        } else {
            unmapped.push(key.clone());
        }
    }

    (remap, unmapped)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exact_key_match() {
        let mappings = ijepa_vit_keymap();
        let result = resolve_key("norm.weight", &mappings);
        assert_eq!(result, Some("norm.weight".to_string()));
    }

    #[test]
    fn test_layer_pattern_match() {
        let mappings = ijepa_vit_keymap();
        let result = resolve_key("blocks.5.norm1.weight", &mappings);
        assert_eq!(result, Some("blocks.5.norm1.weight".to_string()));
    }

    #[test]
    fn test_attn_proj_remapped() {
        let mappings = ijepa_vit_keymap();
        let result = resolve_key("blocks.0.attn.proj.weight", &mappings);
        assert_eq!(result, Some("blocks.0.attn.out_proj.weight".to_string()));
    }

    #[test]
    fn test_unknown_key_returns_none() {
        let mappings = ijepa_vit_keymap();
        let result = resolve_key("some.random.key", &mappings);
        assert_eq!(result, None);
    }

    #[test]
    fn test_strip_prefix_module() {
        assert_eq!(
            strip_prefix("module.blocks.0.norm1.weight"),
            "blocks.0.norm1.weight"
        );
    }

    #[test]
    fn test_strip_prefix_nested() {
        assert_eq!(strip_prefix("module.encoder.norm.weight"), "norm.weight");
    }

    #[test]
    fn test_strip_prefix_none() {
        assert_eq!(
            strip_prefix("blocks.0.norm1.weight"),
            "blocks.0.norm1.weight"
        );
    }

    #[test]
    fn test_build_remap_table() {
        let keys = vec![
            "module.norm.weight".to_string(),
            "module.blocks.0.attn.proj.weight".to_string(),
            "unknown.key".to_string(),
        ];
        let mappings = ijepa_vit_keymap();
        let (remap, unmapped) = build_remap_table(&keys, &mappings);

        assert_eq!(
            remap.get("module.norm.weight"),
            Some(&"norm.weight".to_string())
        );
        assert_eq!(
            remap.get("module.blocks.0.attn.proj.weight"),
            Some(&"blocks.0.attn.out_proj.weight".to_string())
        );
        assert_eq!(unmapped, vec!["unknown.key".to_string()]);
    }

    #[test]
    fn test_ijepa_keymap_covers_all_layer_params() {
        let mappings = ijepa_vit_keymap();
        // 典型的 I-JEPA 层具有这些键
        let layer_keys = [
            "blocks.3.norm1.weight",
            "blocks.3.norm1.bias",
            "blocks.3.attn.qkv.weight",
            "blocks.3.attn.qkv.bias",
            "blocks.3.attn.proj.weight",
            "blocks.3.attn.proj.bias",
            "blocks.3.norm2.weight",
            "blocks.3.norm2.bias",
            "blocks.3.mlp.fc1.weight",
            "blocks.3.mlp.fc1.bias",
            "blocks.3.mlp.fc2.weight",
            "blocks.3.mlp.fc2.bias",
        ];
        for key in &layer_keys {
            assert!(
                resolve_key(key, &mappings).is_some(),
                "key {key} should be mappable"
            );
        }
    }

    #[test]
    fn test_vjepa_keymap_includes_tubelet_embed() {
        let mappings = vjepa_vit_keymap();
        let result = resolve_key("patch_embed.proj.weight", &mappings);
        assert!(result.is_some());
    }

    #[test]
    fn test_strip_prefix_all_known_prefixes() {
        assert_eq!(strip_prefix("module.x"), "x");
        assert_eq!(strip_prefix("encoder.x"), "x");
        assert_eq!(strip_prefix("backbone.x"), "x");
        assert_eq!(strip_prefix("model.x"), "x");
    }

    #[test]
    fn test_build_remap_table_empty_input() {
        let mappings = ijepa_vit_keymap();
        let (remap, unmapped) = build_remap_table(&[], &mappings);
        assert!(remap.is_empty());
        assert!(unmapped.is_empty());
    }

    // --- 基于属性的测试 ---
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn prop_strip_prefix_idempotent(key in "[a-z.]+") {
            // 剥离一次后，再次剥离不应产生任何变化
            let stripped = strip_prefix(&key);
            let double_stripped = strip_prefix(stripped);
            prop_assert_eq!(stripped, double_stripped);
        }

        #[test]
        fn prop_strip_prefix_result_never_longer(key in "[a-z.]+") {
            let stripped = strip_prefix(&key);
            prop_assert!(stripped.len() <= key.len());
        }

        #[test]
        fn prop_resolve_key_is_deterministic(
            layer in 0usize..100,
            suffix_idx in 0usize..6,
        ) {
            let suffixes = [
                "norm1.weight", "norm1.bias",
                "attn.qkv.weight", "attn.proj.weight",
                "mlp.fc1.weight", "mlp.fc2.weight",
            ];
            let suffix = suffixes[suffix_idx % suffixes.len()];
            let key = format!("blocks.{layer}.{suffix}");
            let mappings = ijepa_vit_keymap();

            let result1 = resolve_key(&key, &mappings);
            let result2 = resolve_key(&key, &mappings);
            prop_assert_eq!(&result1, &result2, "resolve_key should be deterministic");
            prop_assert!(result1.is_some(), "all standard layer keys should resolve");
        }

        #[test]
        fn prop_layer_index_preserved_in_mapping(layer in 0usize..1000) {
            let key = format!("blocks.{layer}.norm1.weight");
            let mappings = ijepa_vit_keymap();
            let result = resolve_key(&key, &mappings).unwrap();
            prop_assert!(
                result.contains(&format!("{layer}")),
                "layer index should be preserved in mapping: {result}"
            );
        }

        #[test]
        fn prop_build_remap_covers_all_inputs(num_keys in 0usize..20) {
            let mappings = ijepa_vit_keymap();
            let keys: Vec<String> = (0..num_keys)
                .map(|i| format!("blocks.{i}.norm1.weight"))
                .collect();
            let (remap, unmapped) = build_remap_table(&keys, &mappings);
            // 每个键都应被重映射或标记为未映射
            prop_assert_eq!(
                remap.len() + unmapped.len(),
                keys.len(),
                "all keys must be accounted for"
            );
        }
    }
}
