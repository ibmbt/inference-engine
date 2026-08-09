#include "../../inc/kernals/scale.h"
#include <stdio.h>
#include <string.h>
#include <time.h>

void kernel_scale_cpu_f32(float* a, float alpha, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        a[i] = a[i] * alpha;
    }
}

void kernel_scale_vulkan_f32(
    VkContext* ctx,
    float* a,
    float alpha,
    uint32_t n
) {
    size_t byte_size = n * sizeof(float);

    VkTensorBuffer vk_a = { 0 };
    vk_allocate_tensor(ctx, &vk_a, byte_size);
    memcpy(vk_a.mapped_ptr, a, byte_size);


    VkPipeline pipeline = vk_create_compute_pipeline(ctx, "src/shaders/scale.spv", ctx->universal_pipe_layout);
    if (pipeline == VK_NULL_HANDLE) {
        printf("Error: Check scale shader path.\n");
        return;
    }

    // Dispatch 
    VkTensorBuffer* buffers[] = { &vk_a, &vk_a, &vk_a };

    PushParams params = { 0 };
    params.N = n;
    params.eps = alpha;

    uint32_t group_x = (n + 15) / 16;

    vk_dispatch(ctx, pipeline, ctx->universal_pipe_layout, buffers, 3, &params, group_x, 1, 1);

    memcpy(a, vk_a.mapped_ptr, byte_size);

    vk_free_tensor(ctx, &vk_a);
    vkDestroyPipeline(ctx->device, pipeline, NULL);
}