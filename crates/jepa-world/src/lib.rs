//! # jepa-world
//!
//! 基于 JEPA 的规划（planning）与控制的世界模型（world model）基础原语。
//!
//! ```text
//! observation ──► Encoder ──► s_t ──► Dynamics(s_t, a_t) ──► s_{t+1}..s_{t+H} ──► Cost ──► plan
//! ```
//!
//! | 模块 | 内容 |
//! |--------|----------|
//! | [`action`] | [`Action`] 封装、[`ActionConditionedPredictor`] trait |
//! | [`planner`] | [`WorldModel`]、[`RandomShootingPlanner`]（CEM）、[`CostFunction`]、[`L2Cost`] |
//! | [`hierarchy`] | [`HierarchicalJepa`]、[`JepaLevel`] —— 多尺度 H-JEPA |
//! | [`memory`] | [`ShortTermMemory`] —— 近期状态的有界环形缓冲区 |
//! | [`object_dynamics`] | [`ObjectDynamicsPredictor`] —— 用于 C-JEPA 规划的 transformer 动力学（dynamics） |

pub mod action;
pub mod hierarchy;
pub mod memory;
pub mod object_dynamics;
pub mod planner;

pub use action::{Action, ActionConditionedPredictor};
pub use hierarchy::{HierarchicalJepa, HierarchyError, JepaLevel};
pub use memory::{MemoryError, ShortTermMemory};
pub use object_dynamics::{ObjectDynamicsPredictor, ObjectDynamicsPredictorConfig};
pub use planner::{
    CostFunction, L2Cost, PlanResult, PlanningError, RandomShootingConfig, RandomShootingPlanner,
    WorldModel,
};
