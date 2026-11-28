//! 世界模型的短期记忆（memory）模块。
//!
//! 提供近期状态表示的有界缓冲区，世界模型在预测时可对其施加注意力（attention）。
//! 这对于多步规划至关重要，因为动力学模型能够从观察近期轨迹历史
//! （而不仅是当前状态）中获益。
//!
//! 记忆表现为先进先出（FIFO）环形缓冲区：满载时，最旧的表示会被
//! 逐出，以腾出空间容纳最新表示。

use burn::tensor::backend::Backend;

use jepa_core::types::Representation;

/// 状态表示的有界短期记忆缓冲区。
///
/// 按插入顺序存储最近的 `capacity` 个状态表示。当缓冲区满时，
/// 插入新表示会逐出最旧的表示。
///
/// # 示例
///
/// ```
/// use burn::tensor::Tensor;
/// use burn_ndarray::NdArray;
/// use jepa_core::types::Representation;
/// use jepa_world::ShortTermMemory;
///
/// type B = NdArray<f32>;
/// let device = burn_ndarray::NdArrayDevice::Cpu;
///
/// let mut memory: ShortTermMemory<B> = ShortTermMemory::new(4);
/// assert!(memory.is_empty());
///
/// let state = Representation::new(Tensor::ones([1, 8, 32], &device));
/// memory.push(state);
/// assert_eq!(memory.len(), 1);
/// assert!(memory.latest().is_some());
/// ```
#[derive(Debug)]
pub struct ShortTermMemory<B: Backend> {
    /// 环形缓冲区存储。
    buffer: Vec<Representation<B>>,
    /// 最大条目数量。
    capacity: usize,
    /// 下一个写入位置的索引（循环回绕）。
    write_pos: usize,
    /// 当前存储的条目数量（在容量处饱和）。
    len: usize,
}

impl<B: Backend> ShortTermMemory<B> {
    /// 使用给定容量创建新的短期记忆。
    ///
    /// # Panics（恐慌）
    /// 若 `capacity` 为零则会恐慌。当容量来自调用者控制的输入时，
    /// 请使用 [`ShortTermMemory::try_new`]。
    pub fn new(capacity: usize) -> Self {
        Self::try_new(capacity).expect("memory capacity must be positive")
    }

    /// 使用给定容量创建新的短期记忆。
    pub fn try_new(capacity: usize) -> Result<Self, MemoryError> {
        if capacity == 0 {
            return Err(MemoryError::ZeroCapacity(capacity));
        }

        Ok(Self {
            buffer: Vec::with_capacity(capacity),
            capacity,
            write_pos: 0,
            len: 0,
        })
    }

    /// 将新的状态表示推入记忆。
    ///
    /// 若缓冲区已满，则逐出最旧的条目。
    ///
    /// # Panics（恐慌）
    ///
    /// 若新表示的嵌入（embedding）维度与现有内容不同则会恐慌。对于调用者控制的
    /// 输入，请使用 [`ShortTermMemory::try_push`] 以获得类型化错误报告。
    pub fn push(&mut self, repr: Representation<B>) {
        self.try_push(repr)
            .expect("memory push invariant violated: embed_dim must remain constant");
    }

    /// 将新的状态表示推入记忆。
    ///
    /// 当新表示的嵌入维度与现有记忆内容不同时返回错误。
    pub fn try_push(&mut self, repr: Representation<B>) -> Result<(), MemoryError> {
        if let Some(latest) = self.latest() {
            let expected = latest.embed_dim();
            let actual = repr.embed_dim();
            if expected != actual {
                return Err(MemoryError::EmbedDimMismatch { expected, actual });
            }
        }

        if self.buffer.len() < self.capacity {
            self.buffer.push(repr);
        } else {
            self.buffer[self.write_pos] = repr;
        }
        self.write_pos = (self.write_pos + 1) % self.capacity;
        self.len = self.len.saturating_add(1).min(self.capacity);
        Ok(())
    }

    /// 当前存储的条目数量。
    pub fn len(&self) -> usize {
        self.len
    }

    /// 缓冲区是否为空。
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// 缓冲区是否已满。
    pub fn is_full(&self) -> bool {
        self.len == self.capacity
    }

    /// 此缓冲区可容纳的最大条目数量。
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// 按时间顺序获取条目（最旧的在前）。
    ///
    /// 返回 `Vec`，因为一旦发生回绕，环形缓冲区的内部顺序可能
    /// 与时间顺序不一致。
    pub fn entries_chronological(&self) -> Vec<&Representation<B>> {
        if self.len < self.capacity {
            // 尚未回绕 —— 缓冲区顺序即时间顺序
            self.buffer.iter().collect()
        } else {
            // 已回绕 —— 最旧的条目位于 write_pos
            let mut result = Vec::with_capacity(self.len);
            for i in 0..self.len {
                let idx = (self.write_pos + i) % self.capacity;
                result.push(&self.buffer[idx]);
            }
            result
        }
    }

    /// 获取最新条目（若有）。
    pub fn latest(&self) -> Option<&Representation<B>> {
        if self.is_empty() {
            return None;
        }
        let idx = if self.write_pos == 0 {
            self.buffer.len() - 1
        } else {
            self.write_pos - 1
        };
        Some(&self.buffer[idx])
    }

    /// 清空记忆中的所有条目。
    pub fn clear(&mut self) {
        self.buffer.clear();
        self.write_pos = 0;
        self.len = 0;
    }
}

/// 记忆操作产生的错误。
#[derive(Debug, thiserror::Error)]
pub enum MemoryError {
    #[error("memory capacity must be positive, got {0}")]
    ZeroCapacity(usize),
    #[error("embed_dim mismatch: memory has {expected} but got {actual}")]
    EmbedDimMismatch { expected: usize, actual: usize },
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::prelude::*;
    use burn::tensor::ElementConversion;
    use burn_ndarray::NdArray;
    use proptest::prelude::*;

    type TestBackend = NdArray<f32>;

    fn device() -> burn_ndarray::NdArrayDevice {
        burn_ndarray::NdArrayDevice::Cpu
    }

    fn make_repr(val: f32) -> Representation<TestBackend> {
        Representation::new(Tensor::full([1, 1, 1], val, &device()))
    }

    fn repr_value(repr: &Representation<TestBackend>) -> f32 {
        repr.embeddings
            .clone()
            .flatten::<1>(0, 2)
            .into_scalar()
            .elem()
    }

    #[test]
    fn test_new_memory_is_empty() {
        let mem: ShortTermMemory<TestBackend> = ShortTermMemory::new(4);
        assert!(mem.is_empty());
        assert!(!mem.is_full());
        assert_eq!(mem.len(), 0);
        assert_eq!(mem.capacity(), 4);
        assert!(mem.latest().is_none());
    }

    #[test]
    fn test_push_increments_len() {
        let mut mem = ShortTermMemory::new(4);
        mem.push(make_repr(1.0));
        assert_eq!(mem.len(), 1);
        assert!(!mem.is_empty());
        assert!(!mem.is_full());

        mem.push(make_repr(2.0));
        assert_eq!(mem.len(), 2);
    }

    #[test]
    fn test_push_fills_to_capacity() {
        let mut mem = ShortTermMemory::new(3);
        mem.push(make_repr(1.0));
        mem.push(make_repr(2.0));
        mem.push(make_repr(3.0));
        assert!(mem.is_full());
        assert_eq!(mem.len(), 3);
    }

    #[test]
    fn test_push_evicts_oldest_when_full() {
        let mut mem = ShortTermMemory::new(3);
        mem.push(make_repr(1.0));
        mem.push(make_repr(2.0));
        mem.push(make_repr(3.0));
        // 现在推入第 4 个 —— 应逐出 1.0
        mem.push(make_repr(4.0));

        assert_eq!(mem.len(), 3);
        let entries = mem.entries_chronological();
        assert_eq!(entries.len(), 3);

        let values: Vec<f32> = entries.iter().map(|r| repr_value(r)).collect();
        assert!((values[0] - 2.0).abs() < 1e-6, "oldest should be 2.0");
        assert!((values[1] - 3.0).abs() < 1e-6);
        assert!((values[2] - 4.0).abs() < 1e-6, "newest should be 4.0");
    }

    #[test]
    fn test_latest_returns_most_recent() {
        let mut mem = ShortTermMemory::new(4);
        mem.push(make_repr(1.0));
        mem.push(make_repr(2.0));
        mem.push(make_repr(3.0));

        let latest_val = repr_value(mem.latest().unwrap());
        assert!((latest_val - 3.0).abs() < 1e-6);
    }

    #[test]
    fn test_latest_after_wrap() {
        let mut mem = ShortTermMemory::new(2);
        mem.push(make_repr(1.0));
        mem.push(make_repr(2.0));
        mem.push(make_repr(3.0)); // 逐出 1.0

        let latest_val = repr_value(mem.latest().unwrap());
        assert!((latest_val - 3.0).abs() < 1e-6);
    }

    #[test]
    fn test_chronological_order_before_wrap() {
        let mut mem = ShortTermMemory::new(5);
        for i in 1..=3 {
            mem.push(make_repr(i as f32));
        }

        let entries = mem.entries_chronological();
        let values: Vec<f32> = entries.iter().map(|r| repr_value(r)).collect();
        assert_eq!(values.len(), 3);
        assert!((values[0] - 1.0).abs() < 1e-6);
        assert!((values[1] - 2.0).abs() < 1e-6);
        assert!((values[2] - 3.0).abs() < 1e-6);
    }

    #[test]
    fn test_chronological_order_after_multiple_wraps() {
        let mut mem = ShortTermMemory::new(3);
        // 将 7 个条目推入容量为 3 的缓冲区
        for i in 1..=7 {
            mem.push(make_repr(i as f32));
        }

        let entries = mem.entries_chronological();
        let values: Vec<f32> = entries.iter().map(|r| repr_value(r)).collect();
        // 应按顺序包含 5、6、7
        assert_eq!(values.len(), 3);
        assert!((values[0] - 5.0).abs() < 1e-6);
        assert!((values[1] - 6.0).abs() < 1e-6);
        assert!((values[2] - 7.0).abs() < 1e-6);
    }

    #[test]
    fn test_clear() {
        let mut mem = ShortTermMemory::new(4);
        mem.push(make_repr(1.0));
        mem.push(make_repr(2.0));

        mem.clear();
        assert!(mem.is_empty());
        assert_eq!(mem.len(), 0);
        assert!(mem.latest().is_none());
        assert!(mem.entries_chronological().is_empty());
    }

    #[test]
    fn test_try_new_zero_capacity_returns_error() {
        let err = ShortTermMemory::<TestBackend>::try_new(0).unwrap_err();
        assert!(matches!(err, MemoryError::ZeroCapacity(0)));
    }

    #[test]
    fn test_try_push_rejects_embed_dim_mismatch() {
        let mut mem = ShortTermMemory::new(2);
        mem.push(make_repr(1.0));
        let mismatched = Representation::new(Tensor::ones([1, 1, 2], &device()));

        let err = mem.try_push(mismatched).unwrap_err();
        assert!(matches!(
            err,
            MemoryError::EmbedDimMismatch {
                expected: 1,
                actual: 2
            }
        ));
    }

    #[test]
    fn test_capacity_one() {
        let mut mem = ShortTermMemory::new(1);
        mem.push(make_repr(1.0));
        assert!(mem.is_full());
        assert_eq!(mem.len(), 1);

        mem.push(make_repr(2.0));
        assert_eq!(mem.len(), 1);

        let latest_val = repr_value(mem.latest().unwrap());
        assert!((latest_val - 2.0).abs() < 1e-6);
    }

    #[test]
    #[should_panic(expected = "capacity must be positive")]
    fn test_zero_capacity_panics() {
        let _mem: ShortTermMemory<TestBackend> = ShortTermMemory::new(0);
    }

    proptest! {
        #[test]
        fn prop_len_never_exceeds_capacity(
            capacity in 1usize..20,
            num_pushes in 0usize..50,
        ) {
            let mut mem: ShortTermMemory<TestBackend> = ShortTermMemory::new(capacity);
            for i in 0..num_pushes {
                mem.push(make_repr(i as f32));
            }
            prop_assert!(mem.len() <= capacity);
            prop_assert_eq!(mem.len(), num_pushes.min(capacity));
        }

        #[test]
        fn prop_chronological_order_is_correct(
            capacity in 1usize..10,
            num_pushes in 1usize..30,
        ) {
            let mut mem: ShortTermMemory<TestBackend> = ShortTermMemory::new(capacity);
            for i in 0..num_pushes {
                mem.push(make_repr(i as f32));
            }

            let entries = mem.entries_chronological();
            let values: Vec<f32> = entries.iter().map(|r| repr_value(r)).collect();

            // 值应单调递增（按时间顺序）
            for window in values.windows(2) {
                prop_assert!(window[1] > window[0],
                    "chronological order violated: {} should be > {}",
                    window[1], window[0]);
            }

            // 最后一个值应为最近一次推入
            if let Some(last) = values.last() {
                prop_assert!((*last - (num_pushes - 1) as f32).abs() < 1e-5);
            }
        }

        #[test]
        fn prop_latest_is_most_recent(
            capacity in 1usize..10,
            num_pushes in 1usize..30,
        ) {
            let mut mem: ShortTermMemory<TestBackend> = ShortTermMemory::new(capacity);
            for i in 0..num_pushes {
                mem.push(make_repr(i as f32));
            }

            let latest_val = repr_value(mem.latest().unwrap());
            prop_assert!((latest_val - (num_pushes - 1) as f32).abs() < 1e-5,
                "latest should be {} but got {}", num_pushes - 1, latest_val);
        }
    }
}
