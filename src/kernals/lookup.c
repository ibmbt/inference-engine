#include "../../inc/kernals/lookup.h"
#include "../../inc/kernals/relu.h"
#include "../../inc/kernals/gelu.h"
#include "../../inc/kernals/silu.h"
#include "../../inc/kernals/scale.h"
#include <stdio.h>
#include <string.h>

#define SCALE_ALPHA 0.5f

static void cpu_gelu(const float* x, float* y, const uint32_t len) {
    kernel_gelu_cpu_f32_forward(x, y, len);
}

static void cpu_scale(const float* x, float* y, const uint32_t len) {
    memcpy(y, x, len * sizeof(float));
    kernel_scale_cpu_f32(y, SCALE_ALPHA, len);
}

// The lookup table: index = kernel id
static const KernelEntry KERNEL_TABLE[KERNEL_COUNT] = {
    [KERNEL_RELU] = { KERNEL_RELU,  "ReLU",  "src/shaders/relu.spv",  0.0f,        kernel_relu_cpu_f32_forward },
    [KERNEL_GELU] = { KERNEL_GELU,  "GeLU",  "src/shaders/gelu.spv",  0.0f,        cpu_gelu },
    [KERNEL_SILU] = { KERNEL_SILU,  "SiLU",  "src/shaders/silu.spv",  0.0f,        kernel_silu_cpu_f32_forward },
    [KERNEL_SCALE] = { KERNEL_SCALE, "Scale", "src/shaders/scale.spv", SCALE_ALPHA, cpu_scale },
};

const KernelEntry* kernel_lookup(uint32_t id) {
    if (id == 0 || id >= KERNEL_COUNT) {
        return NULL;
    }
    return &KERNEL_TABLE[id];
}

// Compiled shaders, one per table row. Filled once by kernel_table_init.
static VkPipeline KERNEL_PIPELINES[KERNEL_COUNT];

bool kernel_table_init(VkContext* ctx) {
    for (uint32_t id = 1; id < KERNEL_COUNT; id++) {
        KERNEL_PIPELINES[id] = vk_create_compute_pipeline(ctx, KERNEL_TABLE[id].spv_path, ctx->universal_pipe_layout);
        if (KERNEL_PIPELINES[id] == VK_NULL_HANDLE) {
            printf("ERROR: Failed to compile shader for %s.\n", KERNEL_TABLE[id].name);
            kernel_table_cleanup(ctx);
            return false;
        }
    }
    return true;
}

void kernel_table_cleanup(VkContext* ctx) {
    for (uint32_t id = 1; id < KERNEL_COUNT; id++) {
        if (KERNEL_PIPELINES[id] != VK_NULL_HANDLE) {
            vkDestroyPipeline(ctx->device, KERNEL_PIPELINES[id], NULL);
            KERNEL_PIPELINES[id] = VK_NULL_HANDLE;
        }
    }
}

VkPipeline kernel_pipeline(uint32_t id) {
    if (id == 0 || id >= KERNEL_COUNT) {
        return VK_NULL_HANDLE;
    }
    return KERNEL_PIPELINES[id];
}
