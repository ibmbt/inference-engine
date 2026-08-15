#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include "blis.h"
#include "../../inc/kernals/layernorm.h"

void kernel_layernorm_cpu_f32_forward(
    const float* __restrict embed,
    const float* __restrict weight,
    const float* __restrict bias,
    float* __restrict y,
    const size_t seq_len,
    const size_t embed_dim,
    const float eps
) {

    const float inv_dim = 1.0f / (float)embed_dim;

    for (size_t i = 0; i < seq_len; i++) {
        const float* __restrict token = embed + i * embed_dim;
        float* __restrict output_token = y + i * embed_dim;

        float sum = 0.0f;
        for (size_t j = 0; j < embed_dim; j++) {
            sum += token[j];
        }
        float mean = sum * inv_dim;

        float var = 0.0f;
        for (size_t j = 0; j < embed_dim; j++) {
            float diff = token[j] - mean;
            var = fmaf(diff, diff, var); // fused multiplication additive (a*b + c)
        }
        float inv_std = 1.0f / sqrtf(fmaf(var, inv_dim, eps));

        for (size_t j = 0; j < embed_dim; j++) {
            float norm = (token[j] - mean) * inv_std;
            output_token[j] = fmaf(norm, weight[j], bias[j]);
        }
    }
}


void kernel_layernorm_vulkan_f32_forward(
    VkContext* ctx,
    const float* embed,
    const float* weight,
    const float* bias,
    float* y,
    const size_t seq_len,
    const size_t embed_dim,
    const float eps
) {
    size_t bytes_embed = seq_len * embed_dim * sizeof(float);
    size_t bytes_weight = embed_dim * sizeof(float);

    VkTensorBuffer vk_embed, vk_weight, vk_bias, vk_y;
    vk_allocate_tensor(ctx, &vk_embed, bytes_embed);
    vk_allocate_tensor(ctx, &vk_weight, bytes_weight);
    vk_allocate_tensor(ctx, &vk_bias, bytes_weight);
    vk_allocate_tensor(ctx, &vk_y, bytes_embed);

    memcpy(vk_embed.mapped_ptr, embed, bytes_embed);
    memcpy(vk_weight.mapped_ptr, weight, bytes_weight);
    memcpy(vk_bias.mapped_ptr, bias, bytes_weight);
    memset(vk_y.mapped_ptr, 0, bytes_embed);

    VkPipeline pipeline = vk_create_compute_pipeline(ctx, "src/shaders/layernorm.spv", ctx->universal_pipe_layout);

    VkTensorBuffer* buffers[] = { &vk_embed, &vk_weight, &vk_bias, &vk_y };
    PushParams params = { 0 };
    params.M = seq_len;
    params.N = embed_dim;
    params.eps = eps;

    vk_dispatch(ctx, pipeline, ctx->universal_pipe_layout, buffers, 4, &params, seq_len, 1, 1);

    memcpy(y, vk_y.mapped_ptr, bytes_embed);

    vk_free_tensor(ctx, &vk_embed);
    vk_free_tensor(ctx, &vk_weight);
    vk_free_tensor(ctx, &vk_bias);
    vk_free_tensor(ctx, &vk_y);
    vkDestroyPipeline(ctx->device, pipeline, NULL);
}