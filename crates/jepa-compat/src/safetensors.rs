//! 从 SafeTensors 文件加载模型权重。
//!
//! [SafeTensors](https://huggingface.co/docs/safetensors) 是 PyTorch /
//! HuggingFace 模型检查点推荐的序列化（serialization）格式。本模块读取 `.safetensors`
//! 文件，应用可选的键重映射（通过 [`crate::keymap`]），并返回可直接
//! 加载到 jepa-rs 模型的 burn 兼容张量。
//!
//! ## 支持的 dtype
//!
//! | SafeTensors dtype | 转换 |
//! |-------------------|------------|
//! | `F32` | 直接映射 |
//! | `F16` | 通过 `half` crate 拓宽为 f32 |
//! | `BF16` | 通过 `half` crate 拓宽为 f32 |

use std::collections::HashMap;
use std::path::Path;

use burn::tensor::backend::Backend;
use burn::tensor::{Tensor, TensorData};

use crate::keymap::KeyMapping;

/// safetensors 加载产生的错误。
#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    /// 从磁盘读取 safetensors 文件失败。
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    /// 解析 safetensors 格式失败。
    #[error("safetensors parse error: {0}")]
    Parse(String),

    /// 检查点中不受支持的张量 dtype。
    #[error("unsupported dtype: {0:?}")]
    UnsupportedDtype(safetensors::Dtype),

    /// 检查点中未找到所需的键。
    #[error("missing key in checkpoint: {0}")]
    MissingKey(String),

    /// 检查点张量与模型参数之间的形状不匹配。
    #[error("shape mismatch for {key}: checkpoint {checkpoint_shape:?} vs model {model_shape:?}")]
    ShapeMismatch {
        key: String,
        checkpoint_shape: Vec<usize>,
        model_shape: Vec<usize>,
    },
}

/// 带有元数据的已加载张量。
///
/// # 示例
///
/// ```
/// use jepa_compat::safetensors::LoadedTensor;
/// use burn_ndarray::NdArray;
///
/// type B = NdArray<f32>;
/// let device = burn_ndarray::NdArrayDevice::Cpu;
///
/// let tensor = LoadedTensor {
///     data: vec![1.0, 2.0, 3.0, 4.0],
///     shape: vec![2, 2],
///     original_key: "module.weight".to_string(),
///     burn_key: "weight".to_string(),
/// };
/// let burn_tensor: burn::tensor::Tensor<B, 2> = tensor.to_tensor(&device);
/// assert_eq!(burn_tensor.dims(), [2, 2]);
/// ```
#[derive(Debug, Clone)]
pub struct LoadedTensor {
    /// 以 f32 值表示的张量数据。
    pub data: Vec<f32>,
    /// 张量的形状。
    pub shape: Vec<usize>,
    /// safetensors 文件中的原始键。
    pub original_key: String,
    /// 映射后的 burn 参数名。
    pub burn_key: String,
}

impl LoadedTensor {
    /// 转换为 burn TensorData。
    pub fn to_tensor_data(&self) -> TensorData {
        TensorData::new(self.data.clone(), self.shape.clone())
    }

    /// 在给定设备上转换为 burn 张量。
    ///
    /// # 类型参数
    /// * `B` - burn 后端
    /// * `D` - 维度数量
    pub fn to_tensor<B: Backend, const D: usize>(&self, device: &B::Device) -> Tensor<B, D> {
        Tensor::from_data(self.to_tensor_data(), device)
    }
}

/// 从检查点加载的张量集合。
#[derive(Debug, Clone)]
pub struct Checkpoint {
    /// 所有已加载张量，以其 burn 参数名为键。
    pub tensors: HashMap<String, LoadedTensor>,
    /// 检查点中未被映射的键。
    pub unmapped_keys: Vec<String>,
}

impl Checkpoint {
    /// 按 burn 参数名获取张量。
    pub fn get(&self, burn_key: &str) -> Option<&LoadedTensor> {
        self.tensors.get(burn_key)
    }

    /// 以 burn 张量形式获取张量，若缺失则返回错误。
    pub fn get_tensor<B: Backend, const D: usize>(
        &self,
        burn_key: &str,
        device: &B::Device,
    ) -> Result<Tensor<B, D>, LoadError> {
        self.tensors
            .get(burn_key)
            .map(|t| t.to_tensor::<B, D>(device))
            .ok_or_else(|| LoadError::MissingKey(burn_key.to_string()))
    }

    /// 校验所有预期键均存在且形状匹配。
    pub fn validate_shapes(&self, expected: &HashMap<String, Vec<usize>>) -> Result<(), LoadError> {
        for (key, expected_shape) in expected {
            match self.tensors.get(key) {
                None => return Err(LoadError::MissingKey(key.clone())),
                Some(tensor) => {
                    if tensor.shape != *expected_shape {
                        return Err(LoadError::ShapeMismatch {
                            key: key.clone(),
                            checkpoint_shape: tensor.shape.clone(),
                            model_shape: expected_shape.clone(),
                        });
                    }
                }
            }
        }
        Ok(())
    }

    /// 获取所有 burn 参数名。
    pub fn keys(&self) -> Vec<&str> {
        self.tensors.keys().map(|k| k.as_str()).collect()
    }

    /// 已加载张量的数量。
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// 是否未加载任何张量。
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }
}

/// 从文件路径加载 safetensors 检查点。
///
/// 读取 safetensors 文件，将所有张量转换为 f32，并根据提供的键映射
/// 映射键。
///
/// # 参数
/// * `path` - `.safetensors` 文件路径
/// * `mappings` - 来自 [`crate::keymap`] 的键映射规则
///
/// # 返回
/// 包含所有已映射张量及未映射键列表的 [`Checkpoint`]。
pub fn load_checkpoint(
    path: impl AsRef<Path>,
    mappings: &[KeyMapping],
) -> Result<Checkpoint, LoadError> {
    let data = std::fs::read(path)?;
    load_checkpoint_from_bytes(&data, mappings)
}

/// 从 safetensors 检查点加载所有张量，不进行键重映射。
///
/// 返回的检查点将原始 safetensors 名称同时保留为 `original_key` 和
/// `burn_key`，这对于 burn 原生检查点和张量数据集很有用。
pub fn load_raw_checkpoint(path: impl AsRef<Path>) -> Result<Checkpoint, LoadError> {
    let data = std::fs::read(path)?;
    load_raw_checkpoint_from_bytes(&data)
}

/// 从原始字节加载 safetensors 检查点。
///
/// 这是核心加载函数。它解析 safetensors 格式，将张量转换为 f32，
/// 并应用键映射。
pub fn load_checkpoint_from_bytes(
    data: &[u8],
    mappings: &[KeyMapping],
) -> Result<Checkpoint, LoadError> {
    let st =
        safetensors::SafeTensors::deserialize(data).map_err(|e| LoadError::Parse(e.to_string()))?;

    let mut tensors = HashMap::new();
    let mut unmapped_keys = Vec::new();

    for (key, view) in st.tensors() {
        let stripped = crate::keymap::strip_prefix(&key);
        let burn_key = match crate::keymap::resolve_key(stripped, mappings) {
            Some(k) => k,
            None => {
                unmapped_keys.push(key.to_string());
                continue;
            }
        };

        let shape: Vec<usize> = view.shape().to_vec();
        let f32_data = convert_to_f32(view.dtype(), view.data())?;

        tensors.insert(
            burn_key.clone(),
            LoadedTensor {
                data: f32_data,
                shape,
                original_key: key.to_string(),
                burn_key,
            },
        );
    }

    Ok(Checkpoint {
        tensors,
        unmapped_keys,
    })
}

/// 从原始 safetensors 字节加载所有张量，不应用键重映射。
pub fn load_raw_checkpoint_from_bytes(data: &[u8]) -> Result<Checkpoint, LoadError> {
    let st =
        safetensors::SafeTensors::deserialize(data).map_err(|e| LoadError::Parse(e.to_string()))?;

    let mut tensors = HashMap::new();

    for (key, view) in st.tensors() {
        let shape: Vec<usize> = view.shape().to_vec();
        let f32_data = convert_to_f32(view.dtype(), view.data())?;
        let key = key.to_string();

        tensors.insert(
            key.clone(),
            LoadedTensor {
                data: f32_data,
                shape,
                original_key: key.clone(),
                burn_key: key,
            },
        );
    }

    Ok(Checkpoint {
        tensors,
        unmapped_keys: Vec::new(),
    })
}

/// 根据 dtype 将原始张量字节转换为 f32 值。
fn convert_to_f32(dtype: safetensors::Dtype, data: &[u8]) -> Result<Vec<f32>, LoadError> {
    match dtype {
        safetensors::Dtype::F32 => {
            let floats: Vec<f32> = data
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            Ok(floats)
        }
        safetensors::Dtype::F16 => {
            let floats: Vec<f32> = data
                .chunks_exact(2)
                .map(|c| {
                    let bits = u16::from_le_bytes([c[0], c[1]]);
                    half::f16::from_bits(bits).to_f32()
                })
                .collect();
            Ok(floats)
        }
        safetensors::Dtype::BF16 => {
            let floats: Vec<f32> = data
                .chunks_exact(2)
                .map(|c| {
                    let bits = u16::from_le_bytes([c[0], c[1]]);
                    half::bf16::from_bits(bits).to_f32()
                })
                .collect();
            Ok(floats)
        }
        other => Err(LoadError::UnsupportedDtype(other)),
    }
}

/// 在内存中创建用于测试的最小 safetensors 文件。
///
/// 这对于需要验证加载流水线而无需实际模型检查点文件的单元测试
/// 很有用。
#[cfg(test)]
fn create_test_safetensors(tensors: &[(&str, &[usize], &[f32])]) -> Vec<u8> {
    use std::collections::BTreeMap;

    // 构建元数据头
    let mut header = BTreeMap::new();
    let mut data_buf = Vec::new();

    for &(name, shape, values) in tensors {
        let start = data_buf.len();
        for &v in values {
            data_buf.extend_from_slice(&v.to_le_bytes());
        }
        let end = data_buf.len();

        header.insert(
            name.to_string(),
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }

    let header_json = serde_json::to_string(&header).unwrap();
    let header_bytes = header_json.as_bytes();
    let header_len = header_bytes.len() as u64;

    let mut out = Vec::new();
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(header_bytes);
    out.extend_from_slice(&data_buf);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keymap::ijepa_vit_keymap;
    use burn_ndarray::NdArray;

    type TestBackend = NdArray<f32>;

    fn device() -> burn_ndarray::NdArrayDevice {
        burn_ndarray::NdArrayDevice::Cpu
    }

    #[test]
    fn test_load_simple_checkpoint() {
        let data = create_test_safetensors(&[
            ("norm.weight", &[16], &[1.0f32; 16]),
            ("norm.bias", &[16], &[0.0f32; 16]),
        ]);

        let mappings = ijepa_vit_keymap();
        let ckpt = load_checkpoint_from_bytes(&data, &mappings).unwrap();

        assert_eq!(ckpt.len(), 2);
        assert!(ckpt.get("norm.weight").is_some());
        assert!(ckpt.get("norm.bias").is_some());
    }

    #[test]
    fn test_load_with_prefix_stripping() {
        let data = create_test_safetensors(&[("module.norm.weight", &[16], &[1.0f32; 16])]);

        let mappings = ijepa_vit_keymap();
        let ckpt = load_checkpoint_from_bytes(&data, &mappings).unwrap();

        assert!(ckpt.get("norm.weight").is_some());
    }

    #[test]
    fn test_load_layer_keys() {
        let data = create_test_safetensors(&[
            ("blocks.0.norm1.weight", &[32], &[1.0f32; 32]),
            ("blocks.0.attn.proj.weight", &[32, 32], &[0.5f32; 32 * 32]),
        ]);

        let mappings = ijepa_vit_keymap();
        let ckpt = load_checkpoint_from_bytes(&data, &mappings).unwrap();

        assert!(ckpt.get("blocks.0.norm1.weight").is_some());
        // attn.proj → attn.out_proj
        assert!(ckpt.get("blocks.0.attn.out_proj.weight").is_some());
    }

    #[test]
    fn test_unmapped_keys_tracked() {
        let data = create_test_safetensors(&[
            ("norm.weight", &[16], &[1.0f32; 16]),
            ("some.unknown.key", &[8], &[0.0f32; 8]),
        ]);

        let mappings = ijepa_vit_keymap();
        let ckpt = load_checkpoint_from_bytes(&data, &mappings).unwrap();

        assert_eq!(ckpt.len(), 1);
        assert_eq!(ckpt.unmapped_keys, vec!["some.unknown.key"]);
    }

    #[test]
    fn test_tensor_shape_preserved() {
        let shape = &[4, 8];
        let values: Vec<f32> = (0..32).map(|i| i as f32).collect();
        let data = create_test_safetensors(&[("norm.weight", shape, &values)]);

        let mappings = ijepa_vit_keymap();
        let ckpt = load_checkpoint_from_bytes(&data, &mappings).unwrap();

        let tensor = ckpt.get("norm.weight").unwrap();
        assert_eq!(tensor.shape, vec![4, 8]);
        assert_eq!(tensor.data.len(), 32);
        assert_eq!(tensor.data[0], 0.0);
        assert_eq!(tensor.data[31], 31.0);
    }

    #[test]
    fn test_to_burn_tensor() {
        let values = vec![1.0f32, 2.0, 3.0, 4.0];
        let data = create_test_safetensors(&[("norm.weight", &[4], &values)]);

        let mappings = ijepa_vit_keymap();
        let ckpt = load_checkpoint_from_bytes(&data, &mappings).unwrap();

        let tensor: Tensor<TestBackend, 1> = ckpt
            .get_tensor::<TestBackend, 1>("norm.weight", &device())
            .unwrap();
        assert_eq!(tensor.dims(), [4]);
    }

    #[test]
    fn test_validate_shapes_ok() {
        let data = create_test_safetensors(&[
            ("norm.weight", &[16], &[1.0f32; 16]),
            ("norm.bias", &[16], &[0.0f32; 16]),
        ]);

        let mappings = ijepa_vit_keymap();
        let ckpt = load_checkpoint_from_bytes(&data, &mappings).unwrap();

        let mut expected = HashMap::new();
        expected.insert("norm.weight".to_string(), vec![16]);
        expected.insert("norm.bias".to_string(), vec![16]);

        assert!(ckpt.validate_shapes(&expected).is_ok());
    }

    #[test]
    fn test_validate_shapes_mismatch() {
        let data = create_test_safetensors(&[("norm.weight", &[16], &[1.0f32; 16])]);

        let mappings = ijepa_vit_keymap();
        let ckpt = load_checkpoint_from_bytes(&data, &mappings).unwrap();

        let mut expected = HashMap::new();
        expected.insert("norm.weight".to_string(), vec![32]);

        assert!(matches!(
            ckpt.validate_shapes(&expected),
            Err(LoadError::ShapeMismatch { .. })
        ));
    }

    #[test]
    fn test_validate_shapes_missing() {
        let data = create_test_safetensors(&[("norm.weight", &[16], &[1.0f32; 16])]);

        let mappings = ijepa_vit_keymap();
        let ckpt = load_checkpoint_from_bytes(&data, &mappings).unwrap();

        let mut expected = HashMap::new();
        expected.insert("norm.bias".to_string(), vec![16]);

        assert!(matches!(
            ckpt.validate_shapes(&expected),
            Err(LoadError::MissingKey(_))
        ));
    }

    #[test]
    fn test_checkpoint_is_empty() {
        let data = create_test_safetensors(&[("unknown.key", &[4], &[0.0f32; 4])]);

        let mappings = ijepa_vit_keymap();
        let ckpt = load_checkpoint_from_bytes(&data, &mappings).unwrap();
        assert!(ckpt.is_empty());
    }

    #[test]
    fn test_f32_conversion() {
        let values = vec![1.5f32, -2.5, 3.0];
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let result = convert_to_f32(safetensors::Dtype::F32, &bytes).unwrap();
        assert_eq!(result, values);
    }

    #[test]
    fn test_f16_conversion() {
        let f16_val = half::f16::from_f32(1.5);
        let bytes = f16_val.to_bits().to_le_bytes();
        let result = convert_to_f32(safetensors::Dtype::F16, &bytes).unwrap();
        assert!((result[0] - 1.5).abs() < 0.01);
    }

    #[test]
    fn test_bf16_conversion() {
        let bf16_val = half::bf16::from_f32(2.0);
        let bytes = bf16_val.to_bits().to_le_bytes();
        let result = convert_to_f32(safetensors::Dtype::BF16, &bytes).unwrap();
        assert!((result[0] - 2.0).abs() < 0.01);
    }

    #[test]
    fn test_load_checkpoint_from_invalid_bytes() {
        let result = load_checkpoint_from_bytes(b"not a safetensors file", &[]);
        assert!(matches!(result, Err(LoadError::Parse(_))));
    }

    #[test]
    fn test_load_checkpoint_empty_mappings() {
        let data = create_test_safetensors(&[("norm.weight", &[4], &[1.0f32; 4])]);
        // 映射为空时，所有键都应未映射
        let ckpt = load_checkpoint_from_bytes(&data, &[]).unwrap();
        assert!(ckpt.is_empty());
        assert_eq!(ckpt.unmapped_keys.len(), 1);
    }

    #[test]
    fn test_load_raw_checkpoint_preserves_original_keys() {
        let data = create_test_safetensors(&[
            ("images", &[2, 3, 4, 4], &[0.0f32; 2 * 3 * 4 * 4]),
            ("labels", &[2], &[0.0f32; 2]),
        ]);

        let ckpt = load_raw_checkpoint_from_bytes(&data).unwrap();

        assert_eq!(ckpt.len(), 2);
        assert!(ckpt.unmapped_keys.is_empty());
        assert!(ckpt.get("images").is_some());
        assert!(ckpt.get("labels").is_some());
        assert_eq!(ckpt.get("images").unwrap().original_key, "images");
        assert_eq!(ckpt.get("images").unwrap().burn_key, "images");
    }

    #[test]
    fn test_loaded_tensor_original_key_preserved() {
        let data = create_test_safetensors(&[(
            "module.blocks.7.attn.proj.weight",
            &[4, 4],
            &[1.0f32; 16],
        )]);

        let mappings = ijepa_vit_keymap();
        let ckpt = load_checkpoint_from_bytes(&data, &mappings).unwrap();

        let tensor = ckpt.get("blocks.7.attn.out_proj.weight").unwrap();
        assert_eq!(tensor.original_key, "module.blocks.7.attn.proj.weight");
        assert_eq!(tensor.burn_key, "blocks.7.attn.out_proj.weight");
    }
}
