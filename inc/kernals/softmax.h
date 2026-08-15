#ifndef __SOFTMAX_H__
#define __SOFTMAX_H__
#include<stdint.h>
#include "../backend/vk_core.h"
#include "../backend/vk_mem.h"
#include "../backend/vk_ops.h"

void kernel_softmax_cpu_f32_forward(
    const float* __restrict x,
    float* __restrict y,
    const uint32_t M, const uint32_t N
);

void kernel_softmax_vulkan_f32_forward(
    VkContext* ctx,
    const float* x,
    float* y,
    const uint32_t M, const uint32_t N
);

#endif
