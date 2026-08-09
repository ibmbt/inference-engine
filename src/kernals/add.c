#include"../../inc/kernals/add.h"
#include <stddef.h>
#include <string.h>

#define WORKGROUP_SIZE 16

void kernel_add_cpu_f32_forward(
    const float* a,
    const float* b,
    float* out,
    const size_t len
) {
    for (size_t i = 0; i < len; i++) {
        out[i] = a[i] + b[i];
    }
}


void kernel_add_vulkan_f32_forward(
    VkContext* ctx,
    const float* a, const float* b,
    float* out,
    const size_t len
) {
    size_t byte_size = len * sizeof(float);

    // 1. Allocate temporary VRAM tensors
    VkTensorBuffer vk_a, vk_b, vk_out;
    vk_allocate_tensor(ctx, &vk_a, byte_size);
    vk_allocate_tensor(ctx, &vk_b, byte_size);
    vk_allocate_tensor(ctx, &vk_out, byte_size);

    // 2. Copy CPU data to GPU mapped pointers
    memcpy(vk_a.mapped_ptr, a, byte_size);
    memcpy(vk_b.mapped_ptr, b, byte_size);
    memset(vk_out.mapped_ptr, 0, byte_size);

    // 3. Load the pipeline using the global layout from context
    VkPipeline pipeline = vk_create_compute_pipeline(ctx, "src/shaders/add.spv", ctx->universal_pipe_layout);

    // 4. Setup Dispatch parameters
    VkTensorBuffer* buffers[] = { &vk_a, &vk_b, &vk_out };
    PushParams params = { 0 };
    params.N = len;

    uint32_t group_x = (len + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE;

    // 5. Dispatch to the GPU 
    vk_dispatch(ctx, pipeline, ctx->universal_pipe_layout, buffers, 3, &params, group_x, 1, 1);

    // 6. Copy the GPU result back to the user's CPU array
    memcpy(out, vk_out.mapped_ptr, byte_size);

    // 7. Cleanup temporary VRAM and pipelines
    vk_free_tensor(ctx, &vk_a);
    vk_free_tensor(ctx, &vk_b);
    vk_free_tensor(ctx, &vk_out);

    vkDestroyPipeline(ctx->device, pipeline, NULL);
}