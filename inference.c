#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdbool.h>

#include "inc/backend/vk_core.h"
#include "inc/kernals/add.h"
#include "inc/kernals/matmul.h"
#include "inc/kernals/scale.h"
#include "inc/kernals/relu.h"
#include "inc/kernals/silu.h"
#include "inc/kernals/gelu.h"
#include "inc/kernals/rmsnorm.h"
#include "inc/kernals/layernorm.h"
#include "inc/kernals/softmax.h"

/* -------------------------------------------------------------------------- */
/*  Mini transformer-style FFN block — small dims for fast validation         */
/* -------------------------------------------------------------------------- */

#define SEQ_LEN      4
#define EMBED_DIM    8
#define HIDDEN_DIM   16
#define NUM_CLASSES  4
#define EPS          1e-5f

#define INPUT_SIZE   (SEQ_LEN * EMBED_DIM)
#define HIDDEN_SIZE  (SEQ_LEN * HIDDEN_DIM)
#define LOGIT_SIZE   (SEQ_LEN * NUM_CLASSES)

typedef struct {
    float W_up[EMBED_DIM * HIDDEN_DIM];
    float b_up[HIDDEN_DIM];
    float W_down[HIDDEN_DIM * EMBED_DIM];
    float b_down[EMBED_DIM];
    float ln_weight[EMBED_DIM];
    float ln_bias[EMBED_DIM];
    float rms_weight[EMBED_DIM];
    float W_cls[EMBED_DIM * NUM_CLASSES];
} ModelWeights;

typedef struct {
    float input[INPUT_SIZE];

    float norm[INPUT_SIZE];
    float proj_up[HIDDEN_SIZE];
    float biased_up[HIDDEN_SIZE];
    float gelu_out[HIDDEN_SIZE];
    float silu_out[HIDDEN_SIZE];
    float relu_out[HIDDEN_SIZE];
    float mixed_act[HIDDEN_SIZE];
    float proj_down[INPUT_SIZE];
    float biased_down[INPUT_SIZE];
    float residual[INPUT_SIZE];
    float post_norm[INPUT_SIZE];
    float logits[LOGIT_SIZE];
    float probs[LOGIT_SIZE];
} ActivationBuffers;

/* -------------------------------------------------------------------------- */
/*  Helpers                                                                   */
/* -------------------------------------------------------------------------- */

static float det_rand(int* state) {
    *state = (*state * 1103515245 + 12345) & 0x7fffffff;
    return ((float)(*state % 1000) / 1000.0f) * 0.2f - 0.1f;
}

static void fill_deterministic(float* data, size_t count, int seed) {
    for (size_t i = 0; i < count; i++) {
        data[i] = det_rand(&seed);
    }
}

static void broadcast_bias(const float* bias, float* out, uint32_t rows, uint32_t cols) {
    for (uint32_t r = 0; r < rows; r++) {
        memcpy(out + r * cols, bias, cols * sizeof(float));
    }
}

static void init_model(ModelWeights* w) {
    int seed = 42;
    fill_deterministic(w->W_up, EMBED_DIM * HIDDEN_DIM, seed);
    fill_deterministic(w->b_up, HIDDEN_DIM, seed);
    fill_deterministic(w->W_down, HIDDEN_DIM * EMBED_DIM, seed);
    fill_deterministic(w->b_down, EMBED_DIM, seed);
    fill_deterministic(w->W_cls, EMBED_DIM * NUM_CLASSES, seed);

    for (size_t i = 0; i < EMBED_DIM; i++) {
        w->ln_weight[i] = 1.0f;
        w->ln_bias[i] = 0.01f * (float)i;
        w->rms_weight[i] = 1.0f;
    }
}

static bool compare_tensors(
    const char* step_name,
    const float* cpu,
    const float* gpu,
    size_t count,
    float tolerance
) {
    size_t first_mismatch = count;
    float max_diff = 0.0f;

    for (size_t i = 0; i < count; i++) {
        float diff = fabsf(cpu[i] - gpu[i]);
        if (diff > max_diff) {
            max_diff = diff;
        }
        if (diff > tolerance && first_mismatch == count) {
            first_mismatch = i;
        }
    }

    printf("[CHECK] %-22s | max_diff=%.6f | tol=%.6f | ", step_name, max_diff, tolerance);

    if (first_mismatch == count) {
        printf("PASS\n");
        return true;
    }

    printf("FAIL at index %zu (cpu=%.6f, gpu=%.6f)\n",
        first_mismatch, cpu[first_mismatch], gpu[first_mismatch]);
    return false;
}

static void print_tensor_preview(const char* label, const float* data, size_t count) {
    size_t preview = count < 4 ? count : 4;
    printf("         %s preview:", label);
    for (size_t i = 0; i < preview; i++) {
        printf(" %.5f", data[i]);
    }
    printf("\n");
}

/* -------------------------------------------------------------------------- */
/*  CPU inference path                                                        */
/* -------------------------------------------------------------------------- */

static void inference_cpu(
    const ModelWeights* w,
    const float* input,
    ActivationBuffers* out
) {
    float b_up_broadcast[HIDDEN_SIZE];
    float b_down_broadcast[INPUT_SIZE];
    float mix_tmp[HIDDEN_SIZE];

    memcpy(out->input, input, INPUT_SIZE * sizeof(float));

    kernel_rmsnorm_cpu_f32_forward(
        out->input, w->rms_weight, out->norm,
        SEQ_LEN, EMBED_DIM, EPS
    );

    kernel_matmul_cpu_f32_forward(
        out->norm, w->W_up, out->proj_up,
        SEQ_LEN, HIDDEN_DIM, EMBED_DIM
    );

    broadcast_bias(w->b_up, b_up_broadcast, SEQ_LEN, HIDDEN_DIM);
    kernel_add_cpu_f32_forward(out->proj_up, b_up_broadcast, out->biased_up, HIDDEN_SIZE);

    kernel_gelu_cpu_f32_forward(out->biased_up, out->gelu_out, HIDDEN_SIZE);
    kernel_silu_cpu_f32_forward(out->biased_up, out->silu_out, HIDDEN_SIZE);
    kernel_relu_cpu_f32_forward(out->biased_up, out->relu_out, HIDDEN_SIZE);

    kernel_scale_cpu_f32(out->gelu_out, 0.50f, HIDDEN_SIZE);
    kernel_scale_cpu_f32(out->silu_out, 0.30f, HIDDEN_SIZE);
    kernel_scale_cpu_f32(out->relu_out, 0.20f, HIDDEN_SIZE);

    kernel_add_cpu_f32_forward(out->gelu_out, out->silu_out, mix_tmp, HIDDEN_SIZE);
    kernel_add_cpu_f32_forward(mix_tmp, out->relu_out, out->mixed_act, HIDDEN_SIZE);

    kernel_matmul_cpu_f32_forward(
        out->mixed_act, w->W_down, out->proj_down,
        SEQ_LEN, EMBED_DIM, HIDDEN_DIM
    );

    broadcast_bias(w->b_down, b_down_broadcast, SEQ_LEN, EMBED_DIM);
    kernel_add_cpu_f32_forward(out->proj_down, b_down_broadcast, out->biased_down, INPUT_SIZE);
    kernel_add_cpu_f32_forward(out->input, out->biased_down, out->residual, INPUT_SIZE);

    kernel_layernorm_cpu_f32_forward(
        out->residual, w->ln_weight, w->ln_bias, out->post_norm,
        SEQ_LEN, EMBED_DIM, EPS
    );

    kernel_matmul_cpu_f32_forward(
        out->post_norm, w->W_cls, out->logits,
        SEQ_LEN, NUM_CLASSES, EMBED_DIM
    );

    kernel_softmax_cpu_f32_forward(out->logits, out->probs, SEQ_LEN, NUM_CLASSES);
}

/* -------------------------------------------------------------------------- */
/*  Vulkan inference path                                                     */
/* -------------------------------------------------------------------------- */

static void inference_vulkan(
    VkContext* ctx,
    const ModelWeights* w,
    const float* input,
    ActivationBuffers* out
) {
    float b_up_broadcast[HIDDEN_SIZE];
    float b_down_broadcast[INPUT_SIZE];
    float mix_tmp[HIDDEN_SIZE];

    memcpy(out->input, input, INPUT_SIZE * sizeof(float));

    kernel_rmsnorm_vulkan_f32_forward(
        ctx, out->input, w->rms_weight, out->norm,
        SEQ_LEN, EMBED_DIM, EPS
    );

    kernel_matmul_vulkan_f32_forward(
        ctx, out->norm, w->W_up, out->proj_up,
        SEQ_LEN, HIDDEN_DIM, EMBED_DIM, NULL
    );

    broadcast_bias(w->b_up, b_up_broadcast, SEQ_LEN, HIDDEN_DIM);
    kernel_add_vulkan_f32_forward(ctx, out->proj_up, b_up_broadcast, out->biased_up, HIDDEN_SIZE);

    kernel_gelu_vulkan_f32_forward(ctx, out->biased_up, out->gelu_out, HIDDEN_SIZE);
    kernel_silu_vulkan_f32_forward(ctx, out->biased_up, out->silu_out, HIDDEN_SIZE);
    kernel_relu_vulkan_f32_forward(ctx, out->biased_up, out->relu_out, HIDDEN_SIZE);

    kernel_scale_vulkan_f32(ctx, out->gelu_out, 0.50f, HIDDEN_SIZE);
    kernel_scale_vulkan_f32(ctx, out->silu_out, 0.30f, HIDDEN_SIZE);
    kernel_scale_vulkan_f32(ctx, out->relu_out, 0.20f, HIDDEN_SIZE);

    kernel_add_vulkan_f32_forward(ctx, out->gelu_out, out->silu_out, mix_tmp, HIDDEN_SIZE);
    kernel_add_vulkan_f32_forward(ctx, mix_tmp, out->relu_out, out->mixed_act, HIDDEN_SIZE);

    kernel_matmul_vulkan_f32_forward(
        ctx, out->mixed_act, w->W_down, out->proj_down,
        SEQ_LEN, EMBED_DIM, HIDDEN_DIM, NULL
    );

    broadcast_bias(w->b_down, b_down_broadcast, SEQ_LEN, EMBED_DIM);
    kernel_add_vulkan_f32_forward(ctx, out->proj_down, b_down_broadcast, out->biased_down, INPUT_SIZE);
    kernel_add_vulkan_f32_forward(ctx, out->input, out->biased_down, out->residual, INPUT_SIZE);

    kernel_layernorm_vulkan_f32_forward(
        ctx, out->residual, w->ln_weight, w->ln_bias, out->post_norm,
        SEQ_LEN, EMBED_DIM, EPS
    );

    kernel_matmul_vulkan_f32_forward(
        ctx, out->post_norm, w->W_cls, out->logits,
        SEQ_LEN, NUM_CLASSES, EMBED_DIM, NULL
    );

    kernel_softmax_vulkan_f32_forward(ctx, out->logits, out->probs, SEQ_LEN, NUM_CLASSES);
}

/* -------------------------------------------------------------------------- */
/*  Step-by-step compare runner                                               */
/* ----Layout* out_desc_layout, VkPipelineLayout* out_pipe_layout) {

    VkDescriptorSetLayoutBinding bindings[MAX_BUFFERS] = { 0 };
    for (int i = 0; i < MAX_BUFFERS; i++) {---------------------------------------------------------------------- */

typedef struct {
    const char* name;
    size_t offset;
    size_t count;
    float tolerance;
} StepCheck;

static const StepCheck INFERENCE_STEPS[] = {
    { "1. RMSNorm",         offsetof(ActivationBuffers, norm),         INPUT_SIZE,  1e-3f },
    { "2. MatMul (up)",     offsetof(ActivationBuffers, proj_up),      HIDDEN_SIZE, 1e-2f },
    { "3. Add (up bias)",   offsetof(ActivationBuffers, biased_up),    HIDDEN_SIZE, 1e-2f },
    { "4. GELU",            offsetof(ActivationBuffers, gelu_out),     HIDDEN_SIZE, 5e-4f },
    { "5. SiLU",            offsetof(ActivationBuffers, silu_out),     HIDDEN_SIZE, 5e-4f },
    { "6. ReLU",            offsetof(ActivationBuffers, relu_out),     HIDDEN_SIZE, 1e-4f },
    { "7. Mixed activation",offsetof(ActivationBuffers, mixed_act),    HIDDEN_SIZE, 1e-2f },
    { "8. MatMul (down)",   offsetof(ActivationBuffers, proj_down),    INPUT_SIZE,  1e-2f },
    { "9. Add (down bias)", offsetof(ActivationBuffers, biased_down),  INPUT_SIZE,  1e-2f },
    { "10. Residual add",   offsetof(ActivationBuffers, residual),     INPUT_SIZE,  1e-2f },
    { "11. LayerNorm",      offsetof(ActivationBuffers, post_norm),    INPUT_SIZE,  1e-3f },
    { "12. MatMul (cls)",   offsetof(ActivationBuffers, logits),        LOGIT_SIZE,  1e-2f },
    { "13. Softmax",        offsetof(ActivationBuffers, probs),          LOGIT_SIZE,  1e-3f },
};

static bool run_stepwise_inference(VkContext* ctx, const ModelWeights* w, const float* input) {
    ActivationBuffers cpu = { 0 };
    ActivationBuffers gpu = { 0 };
    bool all_passed = true;

    printf("\nRunning CPU inference pipeline...\n");
    inference_cpu(w, input, &cpu);

    printf("Running Vulkan inference pipeline...\n");
    inference_vulkan(ctx, w, input, &gpu);

    printf("\n================ Layer-by-layer CPU vs Vulkan =================\n");

    for (size_t i = 0; i < sizeof(INFERENCE_STEPS) / sizeof(INFERENCE_STEPS[0]); i++) {
        const StepCheck* step = &INFERENCE_STEPS[i];
        const float* cpu_data = (const float*)((const char*)&cpu + step->offset);
        const float* gpu_data = (const float*)((const char*)&gpu + step->offset);

        bool ok = compare_tensors(step->name, cpu_data, gpu_data, step->count, step->tolerance);
        print_tensor_preview("cpu", cpu_data, step->count);
        print_tensor_preview("gpu", gpu_data, step->count);

        if (!ok) {
            all_passed = false;
        }
    }

    printf("===============================================================\n");

    if (all_passed) {
        printf("\nInference engine validation: ALL STEPS PASSED\n");
        printf("Final output probabilities (token 0, CPU): ");
        for (uint32_t c = 0; c < NUM_CLASSES; c++) {
            printf("%.4f ", cpu.probs[c]);
        }
        printf("\nFinal output probabilities (token 0, GPU): ");
        for (uint32_t c = 0; c < NUM_CLASSES; c++) {
            printf("%.4f ", gpu.probs[c]);
        }
        printf("\n");
    }
    else {
        printf("\nInference engine validation: FAILED (see mismatches above)\n");
    }

    return all_passed;
}

/* -------------------------------------------------------------------------- */
/*  Main                                                                      */
/* -------------------------------------------------------------------------- */

int main(void) {
    ModelWeights weights;
    float input[INPUT_SIZE];
    int seed = 7;

    printf("============== Vulkan Inference Engine Demo ==============\n");
    printf("Model: seq=%u, embed=%u, hidden=%u, classes=%u\n",
        SEQ_LEN, EMBED_DIM, HIDDEN_DIM, NUM_CLASSES);
    printf("Pipeline: RMSNorm -> MatMul -> Add -> GELU/SiLU/ReLU -> Scale\n");
    printf("          -> MatMul -> Add -> Residual -> LayerNorm -> MatMul -> Softmax\n");
    printf("==========================================================\n");

    init_model(&weights);
    fill_deterministic(input, INPUT_SIZE, seed);

    VkContext ctx;
    if (!vk_init(&ctx)) {
        fprintf(stderr, "Failed to initialize Vulkan context.\n");
        return 1;
    }

    bool success = run_stepwise_inference(&ctx, &weights, input);

    vk_cleanup(&ctx);
    return success ? 0 : 1;
}
