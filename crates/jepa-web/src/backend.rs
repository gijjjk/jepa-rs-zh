//! 用于浏览器执行的后端（backend）类型别名与设备初始化。
//!
//! 提供两种后端配置：
//! - `WebBackend`：通过 `Autodiff<Wgpu>`（WebGPU）进行 GPU 加速
//! - `CpuBackend`：通过 `Autodiff<NdArray<f32>>` 的 CPU 回退（fallback）
//!
//! 当前导出的演示使用 `CpuBackend`，以确保浏览器与测试行为具有确定性。
//! `WebBackend` 仍可供未来的运行时选择功能使用，
//! 待 WebGPU 路径完成端到端验证之后即可启用。

use burn::backend::Autodiff;
use burn_ndarray::NdArray;
use burn_wgpu::Wgpu;

/// 为未来 WebGPU 运行时选择保留的 GPU 加速后端。
pub type WebBackend = Autodiff<Wgpu>;

/// 适用于不支持 WebGPU 的浏览器的 CPU 回退后端。
pub type CpuBackend = Autodiff<NdArray<f32>>;

/// CPU 回退后端的设备句柄。
pub const CPU_DEVICE: burn_ndarray::NdArrayDevice = burn_ndarray::NdArrayDevice::Cpu;

/// 初始化供浏览器使用的默认 WGPU 设备。
///
/// 该函数创建一个映射到浏览器 WebGPU 适配器的 `WgpuDevice`。
pub fn wgpu_device() -> burn_wgpu::WgpuDevice {
    burn_wgpu::WgpuDevice::DefaultDevice
}
