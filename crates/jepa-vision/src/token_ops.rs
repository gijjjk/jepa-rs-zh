//! 视觉编码器共享的 token（词元）序列工具。

use burn::prelude::*;

/// 按索引从 `[batch, seq_len, embed_dim]` 张量中收集一部分 token。
///
/// 校验所有索引均在范围内；当 `indices` 为空时返回空的 token 序列。
pub(crate) fn gather_token_sequence<B: Backend>(
    tokens: Tensor<B, 3>,
    indices: &[usize],
) -> Tensor<B, 3> {
    let [batch, seq_len, embed_dim] = tokens.dims();
    let device = tokens.device();

    if indices.is_empty() {
        return Tensor::zeros([batch, 0, embed_dim], &device);
    }

    // 在调用 select() 之前校验所有索引均在范围内，
    // select() 在索引越界时可能 panic 或产生未定义结果。
    for &idx in indices {
        assert!(
            idx < seq_len,
            "gather index {idx} out of bounds for sequence length {seq_len}",
        );
    }

    let index_data: Vec<i64> = indices.iter().map(|&index| index as i64).collect();
    let index_tensor =
        Tensor::<B, 1, Int>::from_data(TensorData::new(index_data, [indices.len()]), &device);

    tokens.select(1, index_tensor)
}
