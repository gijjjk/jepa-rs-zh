//! 通过推演（rollout）与计划评估进行世界模型规划。
//!
//! 使用 **交叉熵方法（CEM，Cross-Entropy Method）**（Rubinstein & Kroese，2004）——
//! 一种无导数优化器（optimizer），它迭代采样动作序列，通过世界模型推演对其进行评估，
//! 并将采样分布重新拟合到前 *k* 个精英候选。
//!
//! ```text
//! repeat for N iterations:
//!   1. Sample K action sequences ~ N(μ, σ²)
//!   2. Rollout dynamics: s_{t+1} = f(s_t, a_t)
//!   3. Score trajectories with CostFunction
//!   4. Refit (μ, σ²) to top-k elites
//! ```

use burn::tensor::backend::Backend;
use burn::tensor::{ElementConversion, Tensor};
use rand::RngExt as _;

use jepa_core::types::{Energy, Representation};

use crate::action::{Action, ActionConditionedPredictor};

/// 用于评估轨迹的代价函数。
///
/// 度量轨迹最终状态与目标状态之间的距离。
pub trait CostFunction<B: Backend> {
    /// 计算轨迹相对于目标的代价。
    ///
    /// # 参数
    /// * `trajectory` - 状态表示序列（必须非空）
    /// * `goal` - 目标状态表示
    ///
    /// # Panics（恐慌）
    /// 若 `trajectory` 为空，实现可能会恐慌。
    ///
    /// # 返回
    /// 以能量值表示的代价（越低越好）
    fn total_cost(&self, trajectory: &[Representation<B>], goal: &Representation<B>) -> Energy<B>;
}

/// 规划与代价评估辅助函数产生的错误。
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum PlanningError {
    #[error("trajectory must not be empty")]
    EmptyTrajectory,
    #[error("num_candidates must be positive, got {0}")]
    ZeroCandidates(usize),
    #[error("num_iterations must be positive, got {0}")]
    ZeroIterations(usize),
    #[error("num_elites must be positive, got {0}")]
    ZeroElites(usize),
    #[error("planning horizon must be positive, got {0}")]
    ZeroHorizon(usize),
    #[error("action_dim must be positive, got {0}")]
    ZeroActionDim(usize),
}

/// L2 代价：表示空间中最终状态与目标之间的距离。
///
/// # 示例
///
/// ```
/// use burn::prelude::*;
/// use burn_ndarray::NdArray;
/// use jepa_core::types::Representation;
/// use jepa_world::planner::{L2Cost, CostFunction};
///
/// type B = NdArray<f32>;
/// let device = burn_ndarray::NdArrayDevice::Cpu;
///
/// let cost = L2Cost;
/// let state: Representation<B> = Representation::new(Tensor::zeros([1, 4, 8], &device));
/// let goal: Representation<B> = Representation::new(Tensor::ones([1, 4, 8], &device));
///
/// let trajectory = vec![state];
/// let energy = cost.total_cost(&trajectory, &goal);
/// // Energy should be positive when state differs from goal
/// let dims = energy.value.dims();
/// assert_eq!(dims, [1]);
/// ```
#[derive(Debug, Clone, Copy)]
pub struct L2Cost;

impl L2Cost {
    /// 面向调用者控制轨迹的可失败代价评估。
    pub fn try_total_cost<B: Backend>(
        &self,
        trajectory: &[Representation<B>],
        goal: &Representation<B>,
    ) -> Result<Energy<B>, PlanningError> {
        let Some(final_state) = trajectory.last() else {
            return Err(PlanningError::EmptyTrajectory);
        };

        let diff = final_state.embeddings.clone() - goal.embeddings.clone();
        let cost = (diff.clone() * diff).mean();
        Ok(Energy {
            value: cost.unsqueeze(),
        })
    }
}

impl<B: Backend> CostFunction<B> for L2Cost {
    /// # Panics（恐慌）
    ///
    /// 若 `trajectory` 为空则会恐慌。当调用者控制轨迹内容时，
    /// 请使用 [`L2Cost::try_total_cost`]。
    fn total_cost(&self, trajectory: &[Representation<B>], goal: &Representation<B>) -> Energy<B> {
        self.try_total_cost(trajectory, goal)
            .expect("CostFunction::total_cost requires a non-empty trajectory; use try_total_cost for error handling")
    }
}

/// 可模拟轨迹并评估计划的世界模型。
///
/// 结合动力学模型和代价函数，用于基于模型的规划。
/// 编码器是外部的 —— 状态表示直接传入。
pub struct WorldModel<B: Backend, D: ActionConditionedPredictor<B>, C: CostFunction<B>> {
    /// 动力学模型：在给定当前状态和动作的情况下预测下一状态。
    pub dynamics: D,
    /// 代价函数：评估轨迹接近目标的程度。
    pub cost: C,
    /// 用于持有后端类型的 Phantom。
    _backend: std::marker::PhantomData<B>,
}

impl<B: Backend, D: ActionConditionedPredictor<B>, C: CostFunction<B>> WorldModel<B, D, C> {
    /// 创建新的世界模型。
    pub fn new(dynamics: D, cost: C) -> Self {
        Self {
            dynamics,
            cost,
            _backend: std::marker::PhantomData,
        }
    }

    /// 从初始状态开始模拟一系列动作。
    ///
    /// 返回包含初始状态的完整轨迹。
    ///
    /// # 参数
    /// * `initial_state` - 起始状态表示
    /// * `actions` - 要模拟的动作序列
    ///
    /// # 返回
    /// 包含 `len(actions) + 1` 个状态（初始 + 预测）的轨迹
    pub fn rollout(
        &self,
        initial_state: &Representation<B>,
        actions: &[Action<B>],
    ) -> Vec<Representation<B>> {
        let mut states = Vec::with_capacity(actions.len() + 1);
        states.push(initial_state.clone());

        for action in actions {
            // 安全性：states 非空 —— 我们在上方推入了 initial_state，并在每次迭代中推入
            let next = self
                .dynamics
                .predict_next_state(states.last().expect("states is non-empty"), action);
            states.push(next);
        }

        states
    }

    /// 通过计算计划相对于目标的总代价来评估计划。
    ///
    /// # 参数
    /// * `initial_state` - 起始状态
    /// * `actions` - 动作序列（即计划）
    /// * `goal` - 要到达的目标状态
    ///
    /// # 返回
    /// 计划的代价（越低越好）
    pub fn evaluate_plan(
        &self,
        initial_state: &Representation<B>,
        actions: &[Action<B>],
        goal: &Representation<B>,
    ) -> Energy<B> {
        let trajectory = self.rollout(initial_state, actions);
        self.cost.total_cost(&trajectory, goal)
    }
}

/// 随机打靶规划器（CEM 风格）的配置。
///
/// # 示例
///
/// ```
/// use jepa_world::planner::RandomShootingConfig;
///
/// let config = RandomShootingConfig {
///     num_candidates: 128,
///     num_iterations: 10,
///     num_elites: 16,
///     init_std: 2.0,
/// };
/// assert_eq!(config.num_candidates, 128);
///
/// // Default configuration is also available:
/// let default = RandomShootingConfig::default();
/// assert_eq!(default.num_candidates, 64);
/// ```
#[derive(Debug, Clone)]
pub struct RandomShootingConfig {
    /// 每次迭代采样的候选动作序列数量。
    pub num_candidates: usize,
    /// 优化迭代次数。
    pub num_iterations: usize,
    /// 为精炼分布而保留的顶级候选数量（精英集）。
    pub num_elites: usize,
    /// 动作采样的初始标准差。
    pub init_std: f64,
}

impl Default for RandomShootingConfig {
    fn default() -> Self {
        Self {
            num_candidates: 64,
            num_iterations: 5,
            num_elites: 8,
            init_std: 1.0,
        }
    }
}

impl RandomShootingConfig {
    /// 校验规划器配置。
    pub fn validate(&self) -> Result<(), PlanningError> {
        if self.num_candidates == 0 {
            return Err(PlanningError::ZeroCandidates(self.num_candidates));
        }
        if self.num_iterations == 0 {
            return Err(PlanningError::ZeroIterations(self.num_iterations));
        }
        if self.num_elites == 0 {
            return Err(PlanningError::ZeroElites(self.num_elites));
        }
        Ok(())
    }
}

/// CEM 分布重新拟合期间每个维度标准差的下限，
/// 防止搜索坍缩到单点。
const MIN_CEM_STD: f64 = 0.01;

/// 将 f64 动作值序列转换为 [`Action`] 张量。
fn action_from_floats<B: Backend>(
    values: &[f64],
    action_dim: usize,
    device: &B::Device,
) -> Action<B> {
    let data: Vec<f32> = values.iter().map(|&v| v as f32).collect();
    Action::new(Tensor::from_floats(
        burn::tensor::TensorData::new(data, [1, action_dim]),
        device,
    ))
}

/// 随机打靶规划器（交叉熵方法）。
///
/// 通过以下方式优化动作序列：
/// 1. 从高斯分布采样候选动作序列
/// 2. 通过世界模型推演评估每个候选
/// 3. 选取前 k 个（精英）候选
/// 4. 将高斯分布重新拟合到精英集
/// 5. 重复若干次迭代
///
/// 这是一种零阶优化方法，适用于任何后端
/// （无需自动微分）。
#[derive(Debug, Clone)]
pub struct RandomShootingPlanner {
    /// 规划器配置。
    pub config: RandomShootingConfig,
}

/// 规划过程的输出。
#[derive(Debug)]
pub struct PlanResult<B: Backend> {
    /// 找到的最佳动作序列。
    pub actions: Vec<Action<B>>,
    /// 最佳计划的代价。
    pub cost: f32,
    /// 代价历史：每次迭代的最佳代价。
    pub cost_history: Vec<f32>,
}

impl RandomShootingPlanner {
    /// 使用给定配置创建新的随机打靶规划器。
    ///
    /// 此构造函数保留 [`RandomShootingPlanner::plan`] 历史上使用时恐慌的行为。
    /// 当配置来自不可信或调用者控制的输入时，请使用
    /// [`RandomShootingPlanner::try_new`]。
    pub fn new(config: RandomShootingConfig) -> Self {
        Self { config }
    }

    /// 在校验配置后创建新的规划器。
    pub fn try_new(config: RandomShootingConfig) -> Result<Self, PlanningError> {
        config.validate()?;
        Ok(Self { config })
    }

    /// 规划动作序列以到达目标状态。
    ///
    /// 使用交叉熵方法（CEM）迭代精炼动作序列上的分布，
    /// 在世界模型下选择最佳轨迹。
    ///
    /// # 参数
    /// * `world_model` - 用于推演和代价评估的世界模型
    /// * `initial_state` - 起始状态
    /// * `goal` - 要到达的目标状态
    /// * `horizon` - 计划中的动作数量
    /// * `action_dim` - 每个动作向量的维度
    /// * `rng` - 随机数生成器
    ///
    /// # Panics（恐慌）
    ///
    /// 若规划器配置无效或 `horizon` / `action_dim` 为零则会恐慌。
    /// 对于调用者控制的输入，请使用 [`RandomShootingPlanner::try_plan`]
    /// 以获得类型化错误报告。
    pub fn plan<B: Backend, D: ActionConditionedPredictor<B>, C: CostFunction<B>>(
        &self,
        world_model: &WorldModel<B, D, C>,
        initial_state: &Representation<B>,
        goal: &Representation<B>,
        horizon: usize,
        action_dim: usize,
        rng: &mut impl rand::Rng,
    ) -> PlanResult<B> {
        self.try_plan(world_model, initial_state, goal, horizon, action_dim, rng)
            .expect(
                "RandomShootingPlanner::plan failed — horizon, action_dim, candidates, \
                 iterations, and elites must all be > 0; use try_plan for error handling",
            )
    }

    /// 规划动作序列，并对无效输入提供类型化错误报告。
    pub fn try_plan<B: Backend, D: ActionConditionedPredictor<B>, C: CostFunction<B>>(
        &self,
        world_model: &WorldModel<B, D, C>,
        initial_state: &Representation<B>,
        goal: &Representation<B>,
        horizon: usize,
        action_dim: usize,
        rng: &mut impl rand::Rng,
    ) -> Result<PlanResult<B>, PlanningError> {
        self.config.validate()?;
        if horizon == 0 {
            return Err(PlanningError::ZeroHorizon(horizon));
        }
        if action_dim == 0 {
            return Err(PlanningError::ZeroActionDim(action_dim));
        }

        let device = initial_state.embeddings.device();

        // 初始化动作分布的均值和标准差
        let mut mean = vec![vec![0.0f64; action_dim]; horizon];
        let mut std = vec![vec![self.config.init_std; action_dim]; horizon];

        let mut cost_history = Vec::with_capacity(self.config.num_iterations);
        let mut best_actions: Vec<Action<B>> = Vec::new();
        let mut best_cost = f32::MAX;

        for _iter in 0..self.config.num_iterations {
            // 1. 采样候选
            let mut candidates: Vec<Vec<Vec<f64>>> = Vec::with_capacity(self.config.num_candidates);
            for _ in 0..self.config.num_candidates {
                let mut candidate = Vec::with_capacity(horizon);
                for t in 0..horizon {
                    let action_vals: Vec<f64> = (0..action_dim)
                        .map(|d| {
                            let noise: f64 = rng.random::<f64>() * 2.0 - 1.0; // 均匀分布 [-1, 1]
                            mean[t][d] + std[t][d] * noise
                        })
                        .collect();
                    candidate.push(action_vals);
                }
                candidates.push(candidate);
            }

            // 2. 评估每个候选
            let mut costs: Vec<(usize, f32)> = candidates
                .iter()
                .enumerate()
                .map(|(i, candidate)| {
                    let actions: Vec<Action<B>> = candidate
                        .iter()
                        .map(|a| action_from_floats(a, action_dim, &device))
                        .collect();

                    let cost: f32 = world_model
                        .evaluate_plan(initial_state, &actions, goal)
                        .value
                        .into_scalar()
                        .elem();
                    (i, cost)
                })
                .collect();

            // 3. 按代价排序并选取精英。
            // 使用 f32::total_cmp，使 NaN/Inf 值确定性排序，
            // 而非静默破坏精英集。
            costs.sort_by(|a, b| a.1.total_cmp(&b.1));
            let num_elites = self.config.num_elites.min(costs.len());

            // 跟踪最佳（使用 total_cmp 以一致地处理 NaN）
            if costs[0].1.total_cmp(&best_cost).is_lt() {
                best_cost = costs[0].1;
                let best_idx = costs[0].0;
                best_actions = candidates[best_idx]
                    .iter()
                    .map(|a| action_from_floats(a, action_dim, &device))
                    .collect();
            }
            cost_history.push(best_cost);

            // 4. 将分布重新拟合到精英
            let elite_indices: Vec<usize> = costs[..num_elites].iter().map(|(i, _)| *i).collect();

            for t in 0..horizon {
                for d in 0..action_dim {
                    let elite_vals: Vec<f64> =
                        elite_indices.iter().map(|&i| candidates[i][t][d]).collect();
                    let n = elite_vals.len() as f64;
                    let new_mean = elite_vals.iter().sum::<f64>() / n;
                    let new_var = elite_vals
                        .iter()
                        .map(|&v| (v - new_mean).powi(2))
                        .sum::<f64>()
                        / n.max(1.0);
                    mean[t][d] = new_mean;
                    std[t][d] = new_var.sqrt().max(MIN_CEM_STD);
                }
            }
        }

        Ok(PlanResult {
            actions: best_actions,
            cost: best_cost,
            cost_history,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use burn::tensor::ElementConversion;
    use burn_ndarray::NdArray;
    use proptest::prelude::*;

    type TestBackend = NdArray<f32>;

    fn device() -> burn_ndarray::NdArrayDevice {
        burn_ndarray::NdArrayDevice::Cpu
    }

    /// 用于测试的简单加性动力学。
    struct AdditiveDynamics;

    impl ActionConditionedPredictor<TestBackend> for AdditiveDynamics {
        fn predict_next_state(
            &self,
            current_state: &Representation<TestBackend>,
            action: &Action<TestBackend>,
        ) -> Representation<TestBackend> {
            let [batch, seq_len, embed_dim] = current_state.embeddings.dims();
            // 简单地将动作（广播）加到状态上
            let a = action
                .data
                .clone()
                .slice([0..batch, 0..embed_dim.min(action.action_dim())])
                .unsqueeze::<3>()
                .expand([batch, seq_len, embed_dim]);
            Representation::new(current_state.embeddings.clone() + a)
        }
    }

    #[test]
    fn test_rollout_length() {
        let model = WorldModel::new(AdditiveDynamics, L2Cost);

        let initial = Representation::new(Tensor::zeros([1, 4, 8], &device()));
        let actions: Vec<Action<TestBackend>> = (0..10)
            .map(|_| Action::new(Tensor::zeros([1, 8], &device())))
            .collect();

        let trajectory = model.rollout(&initial, &actions);
        assert_eq!(trajectory.len(), 11); // 初始 + 10 个预测
    }

    #[test]
    fn test_rollout_empty_actions() {
        let model = WorldModel::new(AdditiveDynamics, L2Cost);
        let initial = Representation::new(Tensor::zeros([1, 4, 8], &device()));
        let trajectory = model.rollout(&initial, &[]);
        assert_eq!(trajectory.len(), 1); // 仅初始状态
    }

    #[test]
    fn test_rollout_states_change() {
        let model = WorldModel::new(AdditiveDynamics, L2Cost);

        let initial = Representation::new(Tensor::zeros([1, 4, 8], &device()));
        let actions = vec![Action::new(Tensor::ones([1, 8], &device()))];

        let trajectory = model.rollout(&initial, &actions);
        assert_eq!(trajectory.len(), 2);

        // 第二个状态应与初始状态不同，因为动作非零
        let diff: f32 = (trajectory[0].embeddings.clone() - trajectory[1].embeddings.clone())
            .abs()
            .sum()
            .into_scalar()
            .elem();
        assert!(diff > 1e-6, "action should change state");
    }

    #[test]
    fn test_evaluate_plan_cost() {
        let model = WorldModel::new(AdditiveDynamics, L2Cost);

        let initial = Representation::new(Tensor::zeros([1, 4, 8], &device()));
        let goal = Representation::new(Tensor::ones([1, 4, 8], &device()));

        // 计划 A：朝目标移动
        let plan_a = vec![Action::new(Tensor::ones([1, 8], &device()))];
        // 计划 B：远离目标
        let plan_b = vec![Action::new(Tensor::full([1, 8], -1.0, &device()))];

        let cost_a: f32 = model
            .evaluate_plan(&initial, &plan_a, &goal)
            .value
            .into_scalar()
            .elem();
        let cost_b: f32 = model
            .evaluate_plan(&initial, &plan_b, &goal)
            .value
            .into_scalar()
            .elem();

        assert!(
            cost_a < cost_b,
            "plan toward goal should have lower cost: {cost_a} vs {cost_b}"
        );
    }

    #[test]
    #[should_panic(expected = "CostFunction::total_cost requires a non-empty trajectory")]
    fn test_l2_cost_empty_trajectory_panics() {
        let cost = L2Cost;
        let goal = Representation::<TestBackend>::new(Tensor::ones([1, 4, 8], &device()));
        let empty: Vec<Representation<TestBackend>> = vec![];
        let _ = cost.total_cost(&empty, &goal);
    }

    #[test]
    fn test_l2_cost_try_total_cost_returns_error_for_empty_trajectory() {
        let cost = L2Cost;
        let goal = Representation::<TestBackend>::new(Tensor::ones([1, 4, 8], &device()));
        let empty: Vec<Representation<TestBackend>> = vec![];

        let err = cost.try_total_cost(&empty, &goal).unwrap_err();
        assert_eq!(err, PlanningError::EmptyTrajectory);
    }

    #[test]
    fn test_l2_cost_zero_at_goal() {
        let model = WorldModel::new(AdditiveDynamics, L2Cost);

        let state = Representation::new(Tensor::ones([1, 4, 8], &device()));
        let goal = state.clone();

        let cost: f32 = model
            .evaluate_plan(&state, &[], &goal)
            .value
            .into_scalar()
            .elem();
        assert!(cost.abs() < 1e-6, "cost at goal should be ~0, got {cost}");
    }

    #[test]
    fn test_random_shooting_planner_finds_goal() {
        use rand::SeedableRng;
        let model = WorldModel::new(AdditiveDynamics, L2Cost);

        let initial = Representation::new(Tensor::zeros([1, 4, 8], &device()));
        let goal = Representation::new(Tensor::ones([1, 4, 8], &device()));

        let config = RandomShootingConfig {
            num_candidates: 128,
            num_iterations: 10,
            num_elites: 16,
            init_std: 2.0,
        };
        let planner = RandomShootingPlanner::new(config);
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);

        let result = planner.plan(&model, &initial, &goal, 1, 8, &mut rng);

        // 规划器应找到代价低于无动作基线的计划
        let baseline_cost: f32 = model
            .evaluate_plan(&initial, &[], &goal)
            .value
            .into_scalar()
            .elem();

        assert!(
            result.cost < baseline_cost,
            "planner should beat baseline: {} vs {}",
            result.cost,
            baseline_cost
        );
        assert_eq!(result.actions.len(), 1);
        assert_eq!(result.cost_history.len(), 10);
    }

    #[test]
    fn test_random_shooting_planner_cost_decreases() {
        use rand::SeedableRng;
        let model = WorldModel::new(AdditiveDynamics, L2Cost);

        let initial = Representation::new(Tensor::zeros([1, 4, 8], &device()));
        let goal = Representation::new(Tensor::ones([1, 4, 8], &device()));

        let config = RandomShootingConfig {
            num_candidates: 64,
            num_iterations: 5,
            num_elites: 8,
            init_std: 1.0,
        };
        let planner = RandomShootingPlanner::new(config);
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(99);

        let result = planner.plan(&model, &initial, &goal, 2, 8, &mut rng);

        // 代价历史应单调不增（跟踪迄今最佳）
        for w in result.cost_history.windows(2) {
            assert!(
                w[1] <= w[0],
                "cost history should be non-increasing: {} -> {}",
                w[0],
                w[1]
            );
        }
    }

    #[test]
    fn test_random_shooting_planner_default_config() {
        let config = RandomShootingConfig::default();
        assert_eq!(config.num_candidates, 64);
        assert_eq!(config.num_iterations, 5);
        assert_eq!(config.num_elites, 8);
        assert!((config.init_std - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_random_shooting_config_validation() {
        let err = RandomShootingConfig {
            num_candidates: 0,
            num_iterations: 5,
            num_elites: 8,
            init_std: 1.0,
        }
        .validate()
        .unwrap_err();
        assert_eq!(err, PlanningError::ZeroCandidates(0));

        let err = RandomShootingConfig {
            num_candidates: 4,
            num_iterations: 0,
            num_elites: 1,
            init_std: 1.0,
        }
        .validate()
        .unwrap_err();
        assert_eq!(err, PlanningError::ZeroIterations(0));

        let err = RandomShootingConfig {
            num_candidates: 4,
            num_iterations: 1,
            num_elites: 0,
            init_std: 1.0,
        }
        .validate()
        .unwrap_err();
        assert_eq!(err, PlanningError::ZeroElites(0));
    }

    #[test]
    fn test_random_shooting_try_plan_rejects_zero_horizon() {
        use rand::SeedableRng;

        let model = WorldModel::new(AdditiveDynamics, L2Cost);
        let planner = RandomShootingPlanner::new(RandomShootingConfig::default());
        let initial = Representation::new(Tensor::zeros([1, 4, 8], &device()));
        let goal = Representation::new(Tensor::ones([1, 4, 8], &device()));
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(1);

        let err = planner
            .try_plan(&model, &initial, &goal, 0, 8, &mut rng)
            .unwrap_err();
        assert_eq!(err, PlanningError::ZeroHorizon(0));
    }

    #[test]
    fn test_random_shooting_try_plan_rejects_zero_action_dim() {
        use rand::SeedableRng;

        let model = WorldModel::new(AdditiveDynamics, L2Cost);
        let planner = RandomShootingPlanner::new(RandomShootingConfig::default());
        let initial = Representation::new(Tensor::zeros([1, 4, 8], &device()));
        let goal = Representation::new(Tensor::ones([1, 4, 8], &device()));
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(5);

        let err = planner
            .try_plan(&model, &initial, &goal, 1, 0, &mut rng)
            .unwrap_err();
        assert_eq!(err, PlanningError::ZeroActionDim(0));
    }

    #[test]
    fn test_cem_single_candidate() {
        use rand::SeedableRng;
        let model = WorldModel::new(AdditiveDynamics, L2Cost);
        let initial = Representation::new(Tensor::zeros([1, 4, 8], &device()));
        let goal = Representation::new(Tensor::ones([1, 4, 8], &device()));

        let config = RandomShootingConfig {
            num_candidates: 1,
            num_iterations: 3,
            num_elites: 1,
            init_std: 1.0,
        };
        let planner = RandomShootingPlanner::new(config);
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);

        let result = planner.plan(&model, &initial, &goal, 2, 8, &mut rng);
        assert_eq!(result.actions.len(), 2);
        assert!(result.cost.is_finite());
        assert_eq!(result.cost_history.len(), 3);
    }

    #[test]
    fn test_cem_elites_equal_candidates() {
        use rand::SeedableRng;
        let model = WorldModel::new(AdditiveDynamics, L2Cost);
        let initial = Representation::new(Tensor::zeros([1, 4, 8], &device()));
        let goal = Representation::new(Tensor::ones([1, 4, 8], &device()));

        // 所有候选均为精英 —— 分布重新拟合使用所有样本
        let config = RandomShootingConfig {
            num_candidates: 8,
            num_iterations: 3,
            num_elites: 8,
            init_std: 1.0,
        };
        let planner = RandomShootingPlanner::new(config);
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);

        let result = planner.plan(&model, &initial, &goal, 1, 8, &mut rng);
        assert!(result.cost.is_finite());
        assert_eq!(result.actions.len(), 1);
    }

    #[test]
    fn test_cem_elites_exceed_candidates() {
        use rand::SeedableRng;
        let model = WorldModel::new(AdditiveDynamics, L2Cost);
        let initial = Representation::new(Tensor::zeros([1, 4, 8], &device()));
        let goal = Representation::new(Tensor::ones([1, 4, 8], &device()));

        // num_elites > num_candidates —— 应优雅地钳制
        let config = RandomShootingConfig {
            num_candidates: 4,
            num_iterations: 2,
            num_elites: 100,
            init_std: 1.0,
        };
        let planner = RandomShootingPlanner::new(config);
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);

        let result = planner.plan(&model, &initial, &goal, 1, 8, &mut rng);
        assert!(result.cost.is_finite());
    }

    #[test]
    fn test_cem_action_dim_one() {
        use rand::SeedableRng;
        let model = WorldModel::new(AdditiveDynamics, L2Cost);
        // 使用 embed_dim=1，使 action_dim=1 与 AdditiveDynamics 匹配
        let initial = Representation::new(Tensor::zeros([1, 4, 1], &device()));
        let goal = Representation::new(Tensor::ones([1, 4, 1], &device()));

        let config = RandomShootingConfig {
            num_candidates: 16,
            num_iterations: 3,
            num_elites: 4,
            init_std: 1.0,
        };
        let planner = RandomShootingPlanner::new(config);
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);

        // 最小动作维度
        let result = planner.plan(&model, &initial, &goal, 3, 1, &mut rng);
        assert_eq!(result.actions.len(), 3);
        for action in &result.actions {
            assert_eq!(action.action_dim(), 1);
        }
        assert!(result.cost.is_finite());
    }

    #[test]
    fn test_cem_single_iteration() {
        use rand::SeedableRng;
        let model = WorldModel::new(AdditiveDynamics, L2Cost);
        let initial = Representation::new(Tensor::zeros([1, 4, 8], &device()));
        let goal = Representation::new(Tensor::ones([1, 4, 8], &device()));

        let config = RandomShootingConfig {
            num_candidates: 32,
            num_iterations: 1,
            num_elites: 4,
            init_std: 1.0,
        };
        let planner = RandomShootingPlanner::new(config);
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);

        let result = planner.plan(&model, &initial, &goal, 2, 8, &mut rng);
        assert_eq!(result.cost_history.len(), 1);
        assert!(result.cost.is_finite());
    }

    #[test]
    fn test_cem_very_small_init_std() {
        use rand::SeedableRng;
        let model = WorldModel::new(AdditiveDynamics, L2Cost);
        let initial = Representation::new(Tensor::zeros([1, 4, 8], &device()));
        let goal = Representation::new(Tensor::ones([1, 4, 8], &device()));

        // 非常小的标准差 —— 所有候选都将接近均值（零）
        let config = RandomShootingConfig {
            num_candidates: 32,
            num_iterations: 3,
            num_elites: 4,
            init_std: 1e-10,
        };
        let planner = RandomShootingPlanner::new(config);
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);

        let result = planner.plan(&model, &initial, &goal, 1, 8, &mut rng);
        assert!(result.cost.is_finite());
    }

    #[test]
    fn test_cem_large_init_std() {
        use rand::SeedableRng;
        let model = WorldModel::new(AdditiveDynamics, L2Cost);
        let initial = Representation::new(Tensor::zeros([1, 4, 8], &device()));
        let goal = Representation::new(Tensor::ones([1, 4, 8], &device()));

        // 非常大的标准差 —— 广泛探索
        let config = RandomShootingConfig {
            num_candidates: 64,
            num_iterations: 5,
            num_elites: 8,
            init_std: 1000.0,
        };
        let planner = RandomShootingPlanner::new(config);
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);

        let result = planner.plan(&model, &initial, &goal, 1, 8, &mut rng);
        assert!(result.cost.is_finite());
    }

    #[test]
    fn test_cem_deterministic_with_same_seed() {
        use rand::SeedableRng;
        let model = WorldModel::new(AdditiveDynamics, L2Cost);
        let initial = Representation::new(Tensor::zeros([1, 4, 8], &device()));
        let goal = Representation::new(Tensor::ones([1, 4, 8], &device()));

        let config = RandomShootingConfig {
            num_candidates: 32,
            num_iterations: 3,
            num_elites: 4,
            init_std: 1.0,
        };

        let planner = RandomShootingPlanner::new(config.clone());
        let mut rng1 = rand_chacha::ChaCha8Rng::seed_from_u64(123);
        let result1 = planner.plan(&model, &initial, &goal, 2, 8, &mut rng1);

        let planner2 = RandomShootingPlanner::new(config);
        let mut rng2 = rand_chacha::ChaCha8Rng::seed_from_u64(123);
        let result2 = planner2.plan(&model, &initial, &goal, 2, 8, &mut rng2);

        assert_eq!(result1.cost, result2.cost);
        assert_eq!(result1.cost_history, result2.cost_history);
    }

    /// 产生 NaN 输出的动力学模型，用于测试规划器的鲁棒性。
    struct NanDynamics;

    impl ActionConditionedPredictor<TestBackend> for NanDynamics {
        fn predict_next_state(
            &self,
            current_state: &Representation<TestBackend>,
            _action: &Action<TestBackend>,
        ) -> Representation<TestBackend> {
            // 返回填充 NaN 的张量，以模拟发散的动力学
            let dims = current_state.embeddings.dims();
            let device = current_state.embeddings.device();
            Representation::new(Tensor::full(dims, f32::NAN, &device))
        }
    }

    #[test]
    fn test_cem_handles_nan_costs_without_panic() {
        use rand::SeedableRng;
        // 当动力学产生 NaN 时，代价函数也会产生 NaN。
        // 规划器不得恐慌；它仍应返回结果。
        // 由于每个候选的代价都是 NaN，没有任何候选能胜过
        // 初始的 best_cost（f32::MAX），因此 best_actions 保持为空。
        let model = WorldModel::new(NanDynamics, L2Cost);
        let initial = Representation::new(Tensor::zeros([1, 4, 8], &device()));
        let goal = Representation::new(Tensor::ones([1, 4, 8], &device()));

        let config = RandomShootingConfig {
            num_candidates: 8,
            num_iterations: 2,
            num_elites: 2,
            init_std: 1.0,
        };
        let planner = RandomShootingPlanner::new(config);
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);

        // 不得恐慌 —— NaN 代价通过 total_cmp 确定性排序
        let result = planner.plan(&model, &initial, &goal, 1, 8, &mut rng);
        // 当所有代价均为 NaN 时未找到有效计划
        assert!(result.actions.is_empty());
        assert_eq!(result.cost_history.len(), 2);
        assert_eq!(result.cost, f32::MAX);
    }

    proptest! {
        #[test]
        fn prop_rollout_length_equals_actions_plus_one(num_actions in 0usize..20) {
            let model = WorldModel::new(AdditiveDynamics, L2Cost);
            let initial = Representation::new(Tensor::zeros([1, 4, 8], &device()));
            let actions: Vec<Action<TestBackend>> = (0..num_actions)
                .map(|_| Action::new(Tensor::zeros([1, 8], &device())))
                .collect();

            let trajectory = model.rollout(&initial, &actions);
            prop_assert_eq!(trajectory.len(), num_actions + 1);
        }

        #[test]
        fn prop_l2_cost_is_non_negative(
            num_actions in 1usize..5,
        ) {
            let model = WorldModel::new(AdditiveDynamics, L2Cost);
            let initial = Representation::new(Tensor::zeros([1, 4, 8], &device()));
            let goal = Representation::new(Tensor::ones([1, 4, 8], &device()));
            let actions: Vec<Action<TestBackend>> = (0..num_actions)
                .map(|_| Action::new(Tensor::ones([1, 8], &device())))
                .collect();

            let cost: f32 = model
                .evaluate_plan(&initial, &actions, &goal)
                .value
                .into_scalar()
                .elem();
            prop_assert!(cost >= 0.0, "cost was negative: {cost}");
            prop_assert!(cost.is_finite(), "cost was not finite");
        }
    }
}
