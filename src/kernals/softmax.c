#include "blis.h"
#include <math.h>
#include <stdint.h>
#include "../../inc/kernals/softmax.h"

void kernel_softmax_cpu_f32_forward(const float* __restrict x, float* __restrict y, const uint32_t M, const uint32_t N) {
	for (uint32_t r = 0; r < M; r++) {
		const float* x_row = x + (r * N);
		float* y_row = y + (r * N);

		float max_val = -INFINITY;
		for (uint32_t c = 0; c < N; c++) {
			if (x_row[c] > max_val) max_val = x_row[c];
		}

		float normalizer = 0.0f;
		for (uint32_t c = 0; c < N; c++) {
			y_row[c] = expf(x_row[c] - max_val);
			normalizer += y_row[c];
		}

		float inv_normalizer = 1.0f / normalizer;
		bli_sscalv(BLIS_NO_CONJUGATE, N, &inv_normalizer, y_row, 1);
	}
}

void kernel_softmax_vulkan_f32_forward(
	VkContext* ctx,
	const float* x,
	float* y,
	const uint32_t M, // Rows (Tokens)
	const uint32_t N  // Columns (Sequence Length)
) {
	size_t bytes = M * N * sizeof(float);

	VkTensorBuffer vk_x, vk_dummy, vk_y;
	vk_allocate_tensor(ctx, &vk_x, bytes);
	vk_allocate_tensor(ctx, &vk_dummy, sizeof(float));
	vk_allocate_tensor(ctx, &vk_y, bytes);

	memcpy(vk_x.mapped_ptr, x, bytes);
	memset(vk_y.mapped_ptr, 0, bytes);

	VkPipeline pipeline = vk_create_compute_pipeline(ctx, "src/shaders/softmax.spv", ctx->universal_pipe_layout);

	VkTensorBuffer* buffers[] = { &vk_x, &vk_dummy, &vk_y };
	PushParams params = { 0 };
	params.M = M;
	params.N = N;

	vk_dispatch(ctx, pipeline, ctx->universal_pipe_layout, buffers, 3, &params, M, 1, 1);

	memcpy(y, vk_y.mapped_ptr, bytes);

	vk_free_tensor(ctx, &vk_x);
	vk_free_tensor(ctx, &vk_dummy);
	vk_free_tensor(ctx, &vk_y);
	vkDestroyPipeline(ctx->device, pipeline, NULL);
}