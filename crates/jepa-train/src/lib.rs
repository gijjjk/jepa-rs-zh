//! # jepa-train
//!
//! JEPA 模型的训练循环编排。
//!
//! ```text
//! ┌──────────────────────────────────────────────────────────┐
//! │                     Training Step                        │
//! │                                                          │
//! │  1. MaskingStrategy  → context/target split              │
//! │  2. Context Encoder θ (gradients)    → s_x               │
//! │  3. Target Encoder ξ  (no gradients) → s_y               │
//! │  4. Predictor (gradients)            → ŝ_y               │
//! │  5. EnergyFn(ŝ_y, s_y)              → prediction loss    │
//! │  6. CollapseRegularizer              → regularization     │
//! │  7. EMA(θ → ξ)                       → target update      │
//! └──────────────────────────────────────────────────────────┘
//! ```
//!
//! 训练器计算前向传播（forward pass）并返回损失项；
//! 优化器（optimizer）由调用方持有（burn 约定）。
//!
//! **注意：** [`JepaComponents::forward_step`] 在编码*之后*才对 token 进行掩码。
//! 若需要严格的编码前掩码（pre-encoder masking），请使用位于 `jepa-vision` 的
//! 模态专用辅助函数
//! ([`IJepa::forward_step_strict`](../jepa_vision/image/struct.IJepa.html#method.forward_step_strict),
//! [`VJepa::forward_step_strict`](../jepa_vision/video/struct.VJepa.html#method.forward_step_strict)).

pub mod causal;
pub mod checkpoint;
pub mod schedule;
pub mod step;
pub mod trainer;

pub use causal::{
    CausalJepaComponents, CausalJepaConfig, CausalJepaError, CausalJepaForwardOutput,
};
pub use checkpoint::CheckpointMeta;
pub use schedule::{ConstantSchedule, LrSchedule, WarmupCosineSchedule};
pub use step::{TrainConfig, TrainMetrics, TrainStepOutput};
pub use trainer::{schedule_values, JepaComponents, JepaForwardOutput, StepReport};
