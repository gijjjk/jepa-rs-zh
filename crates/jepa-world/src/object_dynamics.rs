//! C-JEPA 世界模型的对象级动力学预测器。
//!
//! 提供 [`ObjectDynamicsPredictor`] —— 一种基于 transformer 的动力学
//! 模型，它在给定当前状态和动作的情况下，预测以对象为中心表示的
//! 下一状态。
//!
//! ```text
//! [object slots]  ──► input_proj ──┐
//!                                  ├── concat ──► Transformer ──► output_proj ──► [next slots]
//! [action]        ──► action_proj ─┘
//! ```
//!
//! 本模块实现 [`ActionConditionedPredictor`]，可直接与
//! [`WorldModel`](crate::WorldModel) 和
//! [`RandomShootingPlanner`](crate::RandomShootingPlanner) 配合，
//! 在对象表示空间中进行基于 CEM 的规划。
//!
//! 约 98% 的 token（词元）缩减（7 个对象槽位对比约 196 个图块（patch）token），
//! 使规划比基于图块的世界模型便宜得多。
//!
//! 参考：Nam 等（2025），*Causal-JEPA*，§4.3 —— CEM 规划。

use burn::module::Module;
use burn::nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::backend::Backend;

use jepa_core::types::Representation;

use crate::action::{Action, ActionConditionedPredictor};

// ---------------------------------------------------------------------------
// Transformer 块（jepa-world 自包含）
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct DynamicsBlockConfig {
    embed_dim: usize,
    num_heads: usize,
    mlp_dim: usize,
}

impl DynamicsBlockConfig {
    fn init<B: Backend>(&self, device: &B::Device) -> DynamicsBlock<B> {
        let head_dim = self.embed_dim / self.num_heads;
        DynamicsBlock {
            norm1: LayerNormConfig::new(self.embed_dim).init(device),
            qkv: LinearConfig::new(self.embed_dim, 3 * self.embed_dim).init(device),
            out_proj: LinearConfig::new(self.embed_dim, self.embed_dim).init(device),
            norm2: LayerNormConfig::new(self.embed_dim).init(device),
            fc1: LinearConfig::new(self.embed_dim, self.mlp_dim).init(device),
            fc2: LinearConfig::new(self.mlp_dim, self.embed_dim).init(device),
            num_heads: self.num_heads,
            head_dim,
        }
    }
}

/// 用于动力学预测的预归一化 transformer 块。
#[derive(Module, Debug)]
struct DynamicsBlock<B: Backend> {
    norm1: LayerNorm<B>,
    qkv: Linear<B>,
    out_proj: Linear<B>,
    norm2: LayerNorm<B>,
    fc1: Linear<B>,
    fc2: Linear<B>,
    num_heads: usize,
    head_dim: usize,
}

impl<B: Backend> DynamicsBlock<B> {
    fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let [batch, seq_len, _] = x.dims();
        let embed_dim = self.num_heads * self.head_dim;

        // 预归一化自注意力
        let residual = x.clone();
        let x_norm = self.norm1.forward(x);
        let qkv = self.qkv.forward(x_norm);

        let q = qkv.clone().slice([0..batch, 0..seq_len, 0..embed_dim]);
        let k = qkv
            .clone()
            .slice([0..batch, 0..seq_len, embed_dim..2 * embed_dim]);
        let v = qkv.slice([0..batch, 0..seq_len, 2 * embed_dim..3 * embed_dim]);

        let q = q
            .reshape([batch, seq_len, self.num_heads, self.head_dim])
            .swap_dims(1, 2);
        let k = k
            .reshape([batch, seq_len, self.num_heads, self.head_dim])
            .swap_dims(1, 2);
        let v = v
            .reshape([batch, seq_len, self.num_heads, self.head_dim])
            .swap_dims(1, 2);

        let scale = (self.head_dim as f64).sqrt();
        let attn = burn::tensor::activation::softmax(q.matmul(k.transpose()) / scale, 3);
        let out = attn
            .matmul(v)
            .swap_dims(1, 2)
            .reshape([batch, seq_len, embed_dim]);
        let x = residual + self.out_proj.forward(out);

        // 预归一化 MLP
        let residual = x.clone();
        let mlp_out = self.fc2.forward(burn::tensor::activation::gelu(
            self.fc1.forward(self.norm2.forward(x)),
        ));
        residual + mlp_out
    }
}

// ---------------------------------------------------------------------------
// ObjectDynamicsPredictor
// ---------------------------------------------------------------------------

/// [`ObjectDynamicsPredictor`] 的配置。
///
/// # 示例
///
/// ```
/// use jepa_world::object_dynamics::ObjectDynamicsPredictorConfig;
/// use burn_ndarray::NdArray;
///
/// let config = ObjectDynamicsPredictorConfig::tiny_test();
/// let predictor = config.init::<NdArray<f32>>(&burn_ndarray::NdArrayDevice::Cpu);
/// ```
#[derive(Debug, Clone)]
pub struct ObjectDynamicsPredictorConfig {
    /// 对象槽位维度（输入和输出）。
    pub slot_dim: usize,
    /// 动作维度。
    pub action_dim: usize,
    /// 内部 transformer 嵌入维度。
    pub embed_dim: usize,
    /// Transformer 层数。
    pub num_layers: usize,
    /// 注意力头数。
    pub num_heads: usize,
    /// MLP 隐藏维度。
    pub mlp_dim: usize,
}

impl ObjectDynamicsPredictorConfig {
    /// C-JEPA 参考配置。
    pub fn cjepa_reference() -> Self {
        Self {
            slot_dim: 128,
            action_dim: 4,
            embed_dim: 1024,
            num_layers: 6,
            num_heads: 16,
            mlp_dim: 2048,
        }
    }

    /// 用于单元测试的最小配置。
    pub fn tiny_test() -> Self {
        Self {
            slot_dim: 16,
            action_dim: 4,
            embed_dim: 32,
            num_layers: 2,
            num_heads: 4,
            mlp_dim: 64,
        }
    }

    /// 初始化 [`ObjectDynamicsPredictor`] 模块。
    pub fn init<B: Backend>(&self, device: &B::Device) -> ObjectDynamicsPredictor<B> {
        let slot_proj = LinearConfig::new(self.slot_dim, self.embed_dim).init(device);
        let action_proj = LinearConfig::new(self.action_dim, self.embed_dim).init(device);

        let blocks: Vec<DynamicsBlock<B>> = (0..self.num_layers)
            .map(|_| {
                DynamicsBlockConfig {
                    embed_dim: self.embed_dim,
                    num_heads: self.num_heads,
                    mlp_dim: self.mlp_dim,
                }
                .init(device)
            })
            .collect();

        let norm = LayerNormConfig::new(self.embed_dim).init(device);
        let output_proj = LinearConfig::new(self.embed_dim, self.slot_dim).init(device);

        ObjectDynamicsPredictor {
            slot_proj,
            action_proj,
            blocks,
            norm,
            output_proj,
            slot_dim: self.slot_dim,
        }
    }
}

/// 用于以对象为中心的世界模型的基于 transformer 的动力学预测器。
///
/// 在给定表示当前状态的对象槽位和动作的情况下，预测下一状态的对象槽位。
/// 动作被投影到 transformer 嵌入维度，并作为额外 token 拼接到输入序列中。
///
/// ```text
/// slot_tokens = SlotProj(object_slots)  [B, N_slots, D]
/// action_token = ActionProj(action)     [B, 1, D]
/// x = [slot_tokens; action_token]       [B, N_slots+1, D]
/// x = Transformer(x)
/// next_slots = OutputProj(x[:, :N_slots, :])  [B, N_slots, slot_dim]
/// ```
#[derive(Module, Debug)]
pub struct ObjectDynamicsPredictor<B: Backend> {
    /// 将对象槽位投影到 transformer 维度。
    slot_proj: Linear<B>,
    /// 将动作投影到 transformer 维度。
    action_proj: Linear<B>,
    /// Transformer 层。
    blocks: Vec<DynamicsBlock<B>>,
    /// 最终层归一化。
    norm: LayerNorm<B>,
    /// 投影回槽位维度。
    output_proj: Linear<B>,
    /// 槽位维度（用于输出提取）。
    slot_dim: usize,
}

impl<B: Backend> ObjectDynamicsPredictor<B> {
    /// 前向传播：根据当前状态和动作预测下一对象槽位。
    ///
    /// # 参数
    /// * `current_slots` - 当前对象槽位。形状：`[B, N_slots, slot_dim]`
    /// * `action` - 动作张量。形状：`[B, action_dim]`
    ///
    /// # 返回
    /// 预测的下一对象槽位。形状：`[B, N_slots, slot_dim]`
    pub fn predict_forward(
        &self,
        current_slots: &Tensor<B, 3>,
        action: &Tensor<B, 2>,
    ) -> Tensor<B, 3> {
        let [batch, num_slots, _] = current_slots.dims();

        // 投影槽位和动作
        let slot_tokens = self.slot_proj.forward(current_slots.clone()); // [B, N, D]
        let action_token = self
            .action_proj
            .forward(action.clone())
            .unsqueeze_dim::<3>(1); // [B, 1, D]

        // 拼接：[slots; action]
        let x = Tensor::cat(vec![slot_tokens, action_token], 1); // [B, N+1, D]

        // 运行 transformer
        let mut x = x;
        for block in &self.blocks {
            x = block.forward(x);
        }
        x = self.norm.forward(x);

        // 提取槽位 token（丢弃动作 token）并投影回去
        let embed_dim = x.dims()[2];
        let slot_out = x.slice([0..batch, 0..num_slots, 0..embed_dim]);
        self.output_proj.forward(slot_out)
    }
}

impl<B: Backend> ActionConditionedPredictor<B> for ObjectDynamicsPredictor<B> {
    fn predict_next_state(
        &self,
        current_state: &Representation<B>,
        action: &Action<B>,
    ) -> Representation<B> {
        let next_slots = self.predict_forward(&current_state.embeddings, &action.data);
        Representation::new(next_slots)
    }
}

// ---------------------------------------------------------------------------
// 测试
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::ElementConversion;
    use burn_ndarray::NdArray;

    type TestBackend = NdArray<f32>;

    fn device() -> burn_ndarray::NdArrayDevice {
        burn_ndarray::NdArrayDevice::Cpu
    }

    #[test]
    fn test_dynamics_block_output_shape() {
        let block = DynamicsBlockConfig {
            embed_dim: 32,
            num_heads: 4,
            mlp_dim: 64,
        }
        .init::<TestBackend>(&device());

        let x: Tensor<TestBackend, 3> = Tensor::zeros([2, 8, 32], &device());
        let out = block.forward(x);
        assert_eq!(out.dims(), [2, 8, 32]);
    }

    #[test]
    fn test_object_dynamics_predictor_output_shape() {
        let config = ObjectDynamicsPredictorConfig::tiny_test();
        let predictor = config.init::<TestBackend>(&device());

        let slots: Tensor<TestBackend, 3> = Tensor::zeros([2, 5, 16], &device());
        let action: Tensor<TestBackend, 2> = Tensor::zeros([2, 4], &device());
        let next = predictor.predict_forward(&slots, &action);

        assert_eq!(next.dims(), [2, 5, 16]); // 与输入槽位形状相同
    }

    #[test]
    fn test_object_dynamics_predictor_output_finite() {
        let config = ObjectDynamicsPredictorConfig::tiny_test();
        let predictor = config.init::<TestBackend>(&device());

        let slots: Tensor<TestBackend, 3> = Tensor::random(
            [1, 4, 16],
            burn::tensor::Distribution::Normal(0.0, 0.5),
            &device(),
        );
        let action: Tensor<TestBackend, 2> = Tensor::ones([1, 4], &device());
        let next = predictor.predict_forward(&slots, &action);

        let total: f32 = next.abs().sum().into_scalar().elem();
        assert!(total.is_finite(), "output should be finite: {total}");
    }

    #[test]
    fn test_object_dynamics_trait_impl() {
        let config = ObjectDynamicsPredictorConfig::tiny_test();
        let predictor = config.init::<TestBackend>(&device());

        let state = Representation::new(Tensor::zeros([1, 4, 16], &device()));
        let action = Action::new(Tensor::ones([1, 4], &device()));

        let next = predictor.predict_next_state(&state, &action);
        assert_eq!(next.batch_size(), 1);
        assert_eq!(next.seq_len(), 4);
        assert_eq!(next.embed_dim(), 16);
    }

    #[test]
    fn test_different_actions_different_next_states() {
        let config = ObjectDynamicsPredictorConfig::tiny_test();
        let predictor = config.init::<TestBackend>(&device());

        let state = Representation::new(Tensor::zeros([1, 4, 16], &device()));
        let action_a = Action::new(Tensor::zeros([1, 4], &device()));
        let action_b = Action::new(Tensor::ones([1, 4], &device()));

        let next_a = predictor.predict_next_state(&state, &action_a);
        let next_b = predictor.predict_next_state(&state, &action_b);

        let diff: f32 = (next_a.embeddings - next_b.embeddings)
            .abs()
            .sum()
            .into_scalar()
            .elem();
        assert!(
            diff > 1e-6,
            "different actions should produce different states: diff={diff}"
        );
    }

    #[test]
    fn test_predictor_deterministic() {
        let config = ObjectDynamicsPredictorConfig::tiny_test();
        let predictor = config.init::<TestBackend>(&device());

        let state = Representation::new(Tensor::ones([1, 3, 16], &device()));
        let action = Action::new(Tensor::ones([1, 4], &device()));

        let next1 = predictor.predict_next_state(&state, &action);
        let next2 = predictor.predict_next_state(&state, &action);

        let diff: f32 = (next1.embeddings - next2.embeddings)
            .abs()
            .sum()
            .into_scalar()
            .elem();
        assert!(
            diff < 1e-6,
            "predictor should be deterministic: diff={diff}"
        );
    }

    #[test]
    fn test_predictor_with_world_model_rollout() {
        use crate::planner::{L2Cost, WorldModel};

        let config = ObjectDynamicsPredictorConfig::tiny_test();
        let predictor = config.init::<TestBackend>(&device());
        let model = WorldModel::new(predictor, L2Cost);

        let initial = Representation::new(Tensor::zeros([1, 4, 16], &device()));
        let actions = vec![
            Action::new(Tensor::ones([1, 4], &device())),
            Action::new(Tensor::ones([1, 4], &device())),
        ];

        let trajectory = model.rollout(&initial, &actions);
        assert_eq!(trajectory.len(), 3); // 初始 + 2 个预测

        // 状态应随动作变化
        let diff: f32 = (trajectory[0].embeddings.clone() - trajectory[1].embeddings.clone())
            .abs()
            .sum()
            .into_scalar()
            .elem();
        assert!(diff > 1e-6, "actions should change state");
    }

    #[test]
    fn test_predictor_with_cem_planner() {
        use crate::planner::{L2Cost, RandomShootingConfig, RandomShootingPlanner, WorldModel};
        use rand::SeedableRng;

        let config = ObjectDynamicsPredictorConfig::tiny_test();
        let predictor = config.init::<TestBackend>(&device());
        let model = WorldModel::new(predictor, L2Cost);

        let initial = Representation::new(Tensor::zeros([1, 4, 16], &device()));
        let goal = Representation::new(Tensor::ones([1, 4, 16], &device()));

        let planner = RandomShootingPlanner::new(RandomShootingConfig {
            num_candidates: 16,
            num_iterations: 3,
            num_elites: 4,
            init_std: 1.0,
        });
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);

        let result = planner.plan(&model, &initial, &goal, 2, 4, &mut rng);
        assert_eq!(result.actions.len(), 2);
        assert!(result.cost.is_finite());
        assert_eq!(result.cost_history.len(), 3);
    }
}
