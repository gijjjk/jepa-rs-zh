//! 世界模型的动作（action）类型与动作条件预测。
//!
//! 动力学模型在给定动作时预测下一状态表示（representation）：
//!
//! ```text
//! s_{t+1} = f(s_t, a_t)
//! ```
//!
//! 这通过在不于真实环境中执行动作的情况下，在表示空间中模拟轨迹，
//! 实现基于模型的规划。

use burn::tensor::{backend::Backend, Tensor};

use jepa_core::types::Representation;

/// 环境中的一个动作。
///
/// 封装带有语义含义的动作张量（tensor）。动作可以是连续的（例如机器人关节力矩）
/// 或离散的（编码为 one-hot）。
///
/// 形状：`[batch, action_dim]`
///
/// # 示例
///
/// ```
/// use burn::tensor::{Tensor, backend::Backend};
/// use burn_ndarray::NdArray;
/// use jepa_world::Action;
///
/// type B = NdArray<f32>;
/// let device = burn_ndarray::NdArrayDevice::Cpu;
///
/// let action = Action::new(Tensor::<B, 2>::zeros([2, 4], &device));
/// assert_eq!(action.batch_size(), 2);
/// assert_eq!(action.action_dim(), 4);
/// ```
#[derive(Debug, Clone)]
pub struct Action<B: Backend> {
    /// 动作数据张量。形状：`[batch, action_dim]`
    pub data: Tensor<B, 2>,
}

impl<B: Backend> Action<B> {
    /// 从张量创建新动作。
    pub fn new(data: Tensor<B, 2>) -> Self {
        Self { data }
    }

    /// 获取批大小（batch size）。
    pub fn batch_size(&self) -> usize {
        self.data.dims()[0]
    }

    /// 获取动作维度。
    pub fn action_dim(&self) -> usize {
        self.data.dims()[1]
    }
}

/// 动作条件状态预测器（predictor）的 trait。
///
/// 在给定当前状态表示和动作的情况下，预测下一状态表示。这是
/// 世界模型的动力学模型组件。
pub trait ActionConditionedPredictor<B: Backend> {
    /// 在给定当前状态和动作的情况下预测下一状态。
    ///
    /// # 参数
    /// * `current_state` - 当前状态表示。形状：`[batch, seq_len, embed_dim]`
    /// * `action` - 要执行的动作。形状：`[batch, action_dim]`
    ///
    /// # 返回
    /// 预测的下一状态。形状：`[batch, seq_len, embed_dim]`
    fn predict_next_state(
        &self,
        current_state: &Representation<B>,
        action: &Action<B>,
    ) -> Representation<B>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::nn::{Linear, LinearConfig};

    use burn::tensor::ElementConversion;
    use burn_ndarray::NdArray;

    type TestBackend = NdArray<f32>;

    fn device() -> burn_ndarray::NdArrayDevice {
        burn_ndarray::NdArrayDevice::Cpu
    }

    #[test]
    fn test_action_creation() {
        let data: Tensor<TestBackend, 2> = Tensor::zeros([2, 4], &device());
        let action = Action::new(data);
        assert_eq!(action.batch_size(), 2);
        assert_eq!(action.action_dim(), 4);
    }

    /// 用于测试的简单线性动力学模型。
    struct LinearDynamics<B: Backend> {
        state_proj: Linear<B>,
        action_proj: Linear<B>,
    }

    impl ActionConditionedPredictor<TestBackend> for LinearDynamics<TestBackend> {
        fn predict_next_state(
            &self,
            current_state: &Representation<TestBackend>,
            action: &Action<TestBackend>,
        ) -> Representation<TestBackend> {
            let [batch, seq_len, embed_dim] = current_state.embeddings.dims();
            let _device = current_state.embeddings.device();

            // 投影状态：[batch, seq_len, embed_dim]
            let s = self.state_proj.forward(current_state.embeddings.clone());

            // 投影动作并广播：[batch, 1, embed_dim] → [batch, seq_len, embed_dim]
            let a = self.action_proj.forward(action.data.clone()); // [batch, embed_dim]
            let a = a
                .unsqueeze::<3>() // [batch, 1, embed_dim]
                .expand([batch, seq_len, embed_dim]);

            Representation::new(s + a)
        }
    }

    #[test]
    fn test_action_conditioned_predictor_trait() {
        let embed_dim = 16;
        let action_dim = 4;

        let dynamics = LinearDynamics::<TestBackend> {
            state_proj: LinearConfig::new(embed_dim, embed_dim).init(&device()),
            action_proj: LinearConfig::new(action_dim, embed_dim).init(&device()),
        };

        let state = Representation::new(Tensor::zeros([1, 8, embed_dim], &device()));
        let action = Action::new(Tensor::ones([1, action_dim], &device()));

        let next_state = dynamics.predict_next_state(&state, &action);
        assert_eq!(next_state.batch_size(), 1);
        assert_eq!(next_state.seq_len(), 8);
        assert_eq!(next_state.embed_dim(), embed_dim);
    }

    #[test]
    fn test_different_actions_different_states() {
        let embed_dim = 16;
        let action_dim = 4;

        let dynamics = LinearDynamics::<TestBackend> {
            state_proj: LinearConfig::new(embed_dim, embed_dim).init(&device()),
            action_proj: LinearConfig::new(action_dim, embed_dim).init(&device()),
        };

        let state = Representation::new(Tensor::zeros([1, 4, embed_dim], &device()));
        let action_a = Action::new(Tensor::zeros([1, action_dim], &device()));
        let action_b = Action::new(Tensor::ones([1, action_dim], &device()));

        let next_a = dynamics.predict_next_state(&state, &action_a);
        let next_b = dynamics.predict_next_state(&state, &action_b);

        let diff: f32 = (next_a.embeddings - next_b.embeddings)
            .abs()
            .sum()
            .into_scalar()
            .elem();
        assert!(
            diff > 1e-6,
            "different actions should produce different next states"
        );
    }
}
