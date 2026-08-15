#ifndef KERNEL_LAYERNORM_H
#define KERNEL_LAYERNORM_H

#include "../backend/vk_core.h"
#include "../backend/vk_mem.h"
#include "../backend/vk_ops.h"
#include <stdint.h>
#include <stddef.h>

void kernel_layernorm_cpu_f32_forward(
    const float* __restrict embed,
    const float* __restrict weight,
    const float* __restrict bias,
    float* __restrict y,
    const size_t seq_len,
    const size_t embed_dim,
    const float eps
);

void kernel_layernorm_vulkan_f32_forward(
    VkContext* ctx,
    const float* embed,
    const float* weight,
    const float* bias,
    float* y,
    const size_t seq_len,
    const size_t embed_dim,
    const float eps
);

#endif