//! 适配浏览器的 I-JEPA 训练循环。
//!
//! 本模块不采用阻塞式循环，而是暴露单个 `train_step` 函数，
//! 执行一次梯度更新。JavaScript 层通过 `requestAnimationFrame` 或
//! `setInterval` 反复调用它，从而在步与步之间将控制权交还给
//! 浏览器事件循环。

use burn::optim::{GradientsParams, Optimizer};
use burn::prelude::*;

use jepa_core::energy::L2Energy;
use jepa_core::masking::MaskingStrategy;
use jepa_core::VICReg;
use jepa_train::schedule::LrSchedule;

use crate::backend::{CpuBackend, CPU_DEVICE};
use crate::state::{StepMetrics, TrainingState};

/// 执行单次训练步并返回指标。
///
/// 这是 JavaScript 在每个动画帧中调用的核心函数。
/// 它生成合成数据、运行 I-JEPA 前向传播、计算梯度、
/// 推进优化器，并通过 EMA 更新目标编码器。
pub fn train_step(state: &mut TrainingState) -> StepMetrics {
    let step = state.current_step;
    let lr = state.lr_schedule.get_lr(step);
    let ema_momentum = state.ema.get_momentum(step);

    // 生成合成的随机批次。
    let batch_size = state.config.batch_size;
    let in_channels = state.vit_config.in_channels;
    let height = state.vit_config.image_height;
    let width = state.vit_config.image_width;
    let input: Tensor<CpuBackend, 4> = Tensor::random(
        [batch_size, in_channels, height, width],
        burn::tensor::Distribution::Normal(0.0, 1.0),
        &CPU_DEVICE,
    );

    // 生成掩码。
    let mask = state
        .masking
        .generate_mask(&state.input_shape, &mut state.rng);

    // 前向传播（严格掩码）。
    let energy_fn = L2Energy;
    let regularizer = VICReg::default();
    let output = state.model.forward_step_strict(
        &input,
        mask,
        &energy_fn,
        &regularizer,
        state.config.reg_weight,
    );

    // 在反向传播消耗计算图之前提取标量指标。
    let energy_val: f64 = f64::from(output.energy.value.clone().into_scalar());
    let reg_val: f64 = f64::from(output.regularization.clone().into_scalar());
    let total_val: f64 = f64::from(output.total_loss.clone().into_scalar());

    // 反向传播与优化器步进。
    let grads = GradientsParams::from_grads(output.total_loss.backward(), &state.model);
    state.model = state.optimizer.step(lr, state.model.clone(), grads);

    // 目标编码器的 EMA 更新。
    state.model.target_encoder = state
        .model
        .target_encoder
        .clone()
        .ema_update_from(&state.model.context_encoder, &state.ema, step)
        .no_grad();

    state.current_step += 1;

    StepMetrics {
        step,
        energy: energy_val,
        regularization: reg_val,
        total_loss: total_val,
        learning_rate: lr,
        ema_momentum,
    }
}
