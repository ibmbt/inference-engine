#include"../../inc/kernals/silu.h"
#include <math.h>
#include <string.h>

#define WORKGROUP_SIZE 256

void kernel_silu_cpu_f32_forward(const float* __restrict x, float* __restrict y, const uint32_t len) {
    for (int i = 0;i < len;i++) {
        y[i] = x[i] / (1.0f + expf(-1 * x[i]));
    }
}


void kernel_silu_vulkan_f32_forward(
    VkContext* ctx,
    const float* x,
    float* y,
    const size_t len
) {
    size_t byte_size = len * sizeof(float);

    VkTensorBuffer vk_x = { 0 };
    vk_allocate_tensor(ctx, &vk_x, byte_size);

    memcpy(vk_x.mapped_ptr, x, byte_size);

    VkPipeline pipeline = vk_create_compute_pipeline(ctx, "src/shaders/silu.spv", ctx->universal_pipe_layout);

    VkTensorBuffer* buffers[] = { &vk_x, &vk_x, &vk_x };
    PushParams params = { 0 };
    params.N = len;

    uint32_t group_x = (len + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE;

    vk_dispatch(ctx, pipeline, ctx->universal_pipe_layout, buffers, 3, &params, group_x, 1, 1);
    memcpy(y, vk_x.mapped_ptr, byte_size);

    vk_free_tensor(ctx, &vk_x);
    vkDestroyPipeline(ctx->device, pipeline, NULL);
}