#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "inc/backend/vk_core.h"
#include "inc/kernals/add.h"
#include "inc/kernals/matmul.h"
#include "inc/kernals/scale.h"
#include "inc/kernals/relu.h"
#include "inc/kernals/silu.h"
#include "inc/kernals/gelu.h"
#include "inc/kernals/rmsnorm.h"
#include "inc/kernals/softmax.h"
#include "inc/kernals/layernorm.h"

void test_add(VkContext* ctx) {
    size_t N = 2048;
    size_t bytes = N * sizeof(float);

    float* A = (float*)malloc(bytes);
    float* B = (float*)malloc(bytes);
    float* C_cpu = (float*)malloc(bytes);
    float* C_gpu = (float*)malloc(bytes);

    for (size_t i = 0; i < N; i++) {
        A[i] = 1.0f;
        B[i] = 2.0f;
    }

    kernel_add_cpu_f32_forward(A, B, C_cpu, N);
    kernel_add_vulkan_f32_forward(ctx, A, B, C_gpu, N);

    printf("\n[ADD TEST]\n");
    printf("CPU Result[0]: %f\n", C_cpu[0]);
    printf("GPU Result[0]: %f\n", C_gpu[0]);

    int mismatch = 0;
    for (size_t i = 0; i < N; i++) {
        if (C_cpu[i] != C_gpu[i]) {
            printf("MISMATCH at index %zu: CPU=%f, GPU=%f\n", i, C_cpu[i], C_gpu[i]);
            mismatch = 1;
            break;
        }
    }

    if (!mismatch) {
        printf("Status: SUCCESS (All %zu elements match!)\n", N);
    }
    printf("\n\n");

    free(A); free(B); free(C_cpu); free(C_gpu);
}

void test_matmul(VkContext* ctx) {
    uint32_t M = 8192;
    uint32_t K = 8192;
    uint32_t N = 8192;

    size_t bytes_A = M * K * sizeof(float);
    size_t bytes_B = K * N * sizeof(float);
    size_t bytes_C = M * N * sizeof(float);

    float* A = (float*)malloc(bytes_A);
    float* B = (float*)malloc(bytes_B);
    float* C_cpu = (float*)malloc(bytes_C);
    float* C_gpu = (float*)malloc(bytes_C);

    for (size_t i = 0; i < M * K; i++) A[i] = 1.0f;
    for (size_t i = 0; i < K * N; i++) B[i] = 2.0f;

    kernel_matmul_cpu_f32_forward(A, B, C_cpu, M, N, K);
    double time_gpu = 0.0;
    kernel_matmul_vulkan_f32_forward(ctx, A, B, C_gpu, M, N, K, &time_gpu);

    // double total_flops = 2.0 * (double)M * (double)N * (double)K;
    // double gflops = (total_flops / time_gpu) / 1e9;

    // double theoretical_peak_gflops = 1792.0;

    // double efficiency = (gflops / theoretical_peak_gflops) * 100.0;

    // printf("GPU Compute Execution Time: %.3f ms\n", time_gpu * 1000.0);
    // printf("Achieved Performance:       %.2f GFLOPs\n", gflops);
    // printf("Hardware Efficiency:        %.2f%%\n", efficiency);


    printf("\n[MATMUL TEST (%dx%d * %dx%d)]\n", M, K, K, N);
    printf("CPU Result[0]: %f\n", C_cpu[0]);
    printf("GPU Result[0]: %f\n", C_gpu[0]);

    int mismatch = 0;
    for (size_t i = 0; i < M * N; i++) {
        float diff = C_cpu[i] - C_gpu[i];
        if (diff < -0.001f || diff > 0.001f) {
            printf("MISMATCH at index %zu: CPU=%f, GPU=%f\n", i, C_cpu[i], C_gpu[i]);
            mismatch = 1;
            break;
        }
    }

    if (!mismatch) {
        printf("Status: SUCCESS (All %u elements match!)\n", M * N);
    }
    printf("\n\n");

    free(A); free(B); free(C_cpu); free(C_gpu);
}

void test_scale(VkContext* ctx) {
    uint32_t N = 1024 * 1024 * 4;
    size_t bytes = N * sizeof(float);
    float alpha = 2.5f;

    float* A_cpu = (float*)malloc(bytes);
    float* A_gpu = (float*)malloc(bytes);

    for (uint32_t i = 0; i < N; i++) {
        float val = (float)(i % 100) * 0.1f;
        A_cpu[i] = val;
        A_gpu[i] = val;
    }

    kernel_scale_cpu_f32(A_cpu, alpha, N);
    kernel_scale_vulkan_f32(ctx, A_gpu, alpha, N);

    printf("\n[SCALE TEST (%u elements)]\n", N);
    printf("CPU Result[10]: %f\n", A_cpu[10]);
    printf("GPU Result[10]: %f\n", A_gpu[10]);

    int mismatch = 0;
    for (uint32_t i = 0; i < N; i++) {
        float diff = A_cpu[i] - A_gpu[i];
        if (diff < -0.0001f || diff > 0.0001f) {
            printf("MISMATCH at index %u: CPU=%f, GPU=%f\n", i, A_cpu[i], A_gpu[i]);
            mismatch = 1;
            break;
        }
    }

    if (!mismatch) {
        printf("Status: SUCCESS (All %u elements match!)\n", N);
    }
    printf("\n\n");

    free(A_cpu); free(A_gpu);
}

void test_relu(VkContext* ctx) {
    size_t N = 1024 * 1024 * 4;
    size_t bytes = N * sizeof(float);

    float* X = (float*)malloc(bytes);
    float* Out_cpu = (float*)malloc(bytes);
    float* Out_gpu = (float*)malloc(bytes);

    for (size_t i = 0; i < N; i++) {
        X[i] = ((float)(i % 100) / 10.0f) - 5.0f;
    }

    kernel_relu_cpu_f32_forward(X, Out_cpu, N);
    kernel_relu_vulkan_f32_forward(ctx, X, Out_gpu, N);

    printf("\n[ReLU TEST (%zu elements)]\n", N);
    printf("Input[-5.0]: %f -> CPU: %f, GPU: %f\n", X[0], Out_cpu[0], Out_gpu[0]);
    printf("Input[+4.9]: %f -> CPU: %f, GPU: %f\n", X[99], Out_cpu[99], Out_gpu[99]);

    int mismatch = 0;
    for (size_t i = 0; i < N; i++) {
        float diff = Out_cpu[i] - Out_gpu[i];
        if (diff < -0.0001f || diff > 0.0001f) {
            printf("MISMATCH at index %zu: CPU=%f, GPU=%f\n", i, Out_cpu[i], Out_gpu[i]);
            mismatch = 1;
            break;
        }
    }

    if (!mismatch) {
        printf("Status: SUCCESS (All %zu elements match!)\n", N);
    }
    printf("\n\n");

    free(X); free(Out_cpu); free(Out_gpu);
}

void test_silu(VkContext* ctx) {
    size_t N = 1024 * 1024 * 4;
    size_t bytes = N * sizeof(float);

    float* X = (float*)malloc(bytes);
    float* Out_cpu = (float*)malloc(bytes);
    float* Out_gpu = (float*)malloc(bytes);

    for (size_t i = 0; i < N; i++) {
        X[i] = ((float)(i % 100) / 10.0f) - 5.0f;
    }

    kernel_silu_cpu_f32_forward(X, Out_cpu, N);
    kernel_silu_vulkan_f32_forward(ctx, X, Out_gpu, N);

    printf("\n[SiLU TEST (%zu elements)]\n", N);
    printf("Input[+2.0]: %f -> CPU: %f, GPU: %f\n", X[70], Out_cpu[70], Out_gpu[70]);

    int mismatch = 0;
    for (size_t i = 0; i < N; i++) {
        float diff = Out_cpu[i] - Out_gpu[i];
        if (diff < -0.0005f || diff > 0.0005f) {
            printf("MISMATCH at index %zu: CPU=%f, GPU=%f\n", i, Out_cpu[i], Out_gpu[i]);
            mismatch = 1;
            break;
        }
    }

    if (!mismatch) {
        printf("Status: SUCCESS (All %zu elements match!)\n", N);
    }
    printf("\n\n");

    free(X); free(Out_cpu); free(Out_gpu);
}

void test_gelu(VkContext* ctx) {
    size_t N = 1024 * 1024 * 4;
    size_t bytes = N * sizeof(float);

    float* X = (float*)malloc(bytes);
    float* Out_cpu = (float*)malloc(bytes);
    float* Out_gpu = (float*)malloc(bytes);

    for (size_t i = 0; i < N; i++) {
        X[i] = ((float)(i % 100) / 10.0f) - 5.0f;
    }

    kernel_gelu_cpu_f32_forward(X, Out_cpu, N);
    kernel_gelu_vulkan_f32_forward(ctx, X, Out_gpu, N);

    printf("\n[GeLU TEST (%zu elements)]\n", N);
    printf("Input[+2.0]: %f -> CPU: %f, GPU: %f\n", X[70], Out_cpu[70], Out_gpu[70]);

    int mismatch = 0;
    for (size_t i = 0; i < N; i++) {
        float diff = Out_cpu[i] - Out_gpu[i];
        if (diff < -0.0005f || diff > 0.0005f) {
            printf("MISMATCH at index %zu: CPU=%f, GPU=%f\n", i, Out_cpu[i], Out_gpu[i]);
            mismatch = 1;
            break;
        }
    }

    if (!mismatch) {
        printf("Status: SUCCESS (All %zu elements match!)\n", N);
    }
    printf("\n\n");

    free(X); free(Out_cpu); free(Out_gpu);
}

void test_rmsnorm(VkContext* ctx) {
    size_t seq_len = 64;
    size_t embed_dim = 1024;
    size_t N = seq_len * embed_dim;
    float eps = 1e-5f;

    size_t bytes_embed = N * sizeof(float);
    size_t bytes_weight = embed_dim * sizeof(float);

    float* embed = (float*)malloc(bytes_embed);
    float* weight = (float*)malloc(bytes_weight);
    float* y_cpu = (float*)malloc(bytes_embed);
    float* y_gpu = (float*)malloc(bytes_embed);

    for (size_t i = 0; i < N; i++) {
        embed[i] = ((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f;
    }
    for (size_t i = 0; i < embed_dim; i++) {
        weight[i] = 1.0f;
    }

    kernel_rmsnorm_cpu_f32_forward(embed, weight, y_cpu, seq_len, embed_dim, eps);
    kernel_rmsnorm_vulkan_f32_forward(ctx, embed, weight, y_gpu, seq_len, embed_dim, eps);

    printf("\n[RMSNORM TEST]\n");
    printf("CPU Result[0]: %f\n", y_cpu[0]);
    printf("GPU Result[0]: %f\n", y_gpu[0]);

    int mismatch = 0;
    for (size_t i = 0; i < N; i++) {
        if (fabsf(y_cpu[i] - y_gpu[i]) > 1e-4f) {
            printf("MISMATCH at index %zu: CPU=%f, GPU=%f\n", i, y_cpu[i], y_gpu[i]);
            mismatch = 1;
            break;
        }
    }

    if (!mismatch) {
        printf("Status: SUCCESS (All %zu elements match!)\n", N);
    }
    printf("\n\n");

    free(embed); free(weight); free(y_cpu); free(y_gpu);
}

void test_softmax(VkContext* ctx) {
    uint32_t M = 64;  // Rows (Tokens)
    uint32_t N = 1024; // Columns (Sequence Length)
    size_t total_elements = M * N;
    size_t bytes = total_elements * sizeof(float);

    float* X = (float*)malloc(bytes);
    float* Y_cpu = (float*)malloc(bytes);
    float* Y_gpu = (float*)malloc(bytes);

    for (size_t i = 0; i < total_elements; i++) {
        X[i] = ((float)rand() / (float)RAND_MAX) * 10.0f - 5.0f;
    }

    kernel_softmax_cpu_f32_forward(X, Y_cpu, M, N);
    kernel_softmax_vulkan_f32_forward(ctx, X, Y_gpu, M, N);

    printf("\n[SOFTMAX TEST]\n");
    printf("CPU Result[0]: %f\n", Y_cpu[0]);
    printf("GPU Result[0]: %f\n", Y_gpu[0]);

    int mismatch = 0;
    for (size_t i = 0; i < total_elements; i++) {
        if (fabsf(Y_cpu[i] - Y_gpu[i]) > 1e-4f) {
            printf("MISMATCH at index %zu: CPU=%f, GPU=%f\n", i, Y_cpu[i], Y_gpu[i]);
            mismatch = 1;
            break;
        }
    }

    if (!mismatch) {
        printf("Status: SUCCESS (All %zu elements match!)\n", total_elements);
    }
    printf("\n\n");

    free(X);
    free(Y_cpu);
    free(Y_gpu);
}

void test_layernorm(VkContext* ctx) {
    size_t seq_len = 128;
    size_t embed_dim = 2048;
    size_t N = seq_len * embed_dim;
    float eps = 1e-5f;

    size_t bytes_embed = N * sizeof(float);
    size_t bytes_weight = embed_dim * sizeof(float);

    float* embed = (float*)malloc(bytes_embed);
    float* weight = (float*)malloc(bytes_weight);
    float* bias = (float*)malloc(bytes_weight);
    float* y_cpu = (float*)malloc(bytes_embed);
    float* y_gpu = (float*)malloc(bytes_embed);

    for (size_t i = 0; i < N; i++) {
        embed[i] = ((float)rand() / (float)RAND_MAX) * 2.0f - 1.0f;
    }
    for (size_t i = 0; i < embed_dim; i++) {
        weight[i] = 1.0f;
        bias[i] = 0.5f;
    }

    kernel_layernorm_cpu_f32_forward(embed, weight, bias, y_cpu, seq_len, embed_dim, eps);
    kernel_layernorm_vulkan_f32_forward(ctx, embed, weight, bias, y_gpu, seq_len, embed_dim, eps);

    printf("\n[LAYERNORM TEST]\n");
    printf("CPU Result[0]: %f\n", y_cpu[0]);
    printf("GPU Result[0]: %f\n", y_gpu[0]);

    int mismatch = 0;
    for (size_t i = 0; i < N; i++) {
        if (fabsf(y_cpu[i] - y_gpu[i]) > 1e-4f) {
            printf("MISMATCH at index %zu: CPU=%f, GPU=%f\n", i, y_cpu[i], y_gpu[i]);
            mismatch = 1;
            break;
        }
    }

    if (!mismatch) {
        printf("Status: SUCCESS (All %zu elements match!)\n", N);
    }
    printf("\n\n");

    free(embed); free(weight); free(bias); free(y_cpu); free(y_gpu);
}


int main() {
    VkContext ctx;
    if (!vk_init(&ctx)) {
        return -1;
    }

    int choice = -1;
    while (1) {
        printf("==============|Vulkan Inference Engine|==============\n");
        printf("[1] Test Add\n");
        printf("[2] Test MatMul\n");
        printf("[3] Test Scale\n");
        printf("[4] Test ReLU\n");
        printf("[5] Test SiLU\n");
        printf("[6] Test GeLU\n");
        printf("[7] Test RMSNorm\n");
        printf("[8] Test Softmax\n");
        printf("[9] Test LayerNorm\n");
        printf("[0] Exit\n");
        printf("Select Test: ");

        if (scanf("%d", &choice) != 1) {
            while (getchar() != '\n');
            continue;
        }

        if (choice == 0) break;

        switch (choice) {
        case 1:
            test_add(&ctx);
            break;
        case 2:
            test_matmul(&ctx);
            break;
        case 3:
            test_scale(&ctx);
            break;
        case 4:
            test_relu(&ctx);
            break;
        case 5:
            test_silu(&ctx);
            break;
        case 6:
            test_gelu(&ctx);
            break;
        case 7:
            test_rmsnorm(&ctx);
            break;
        case 8:
            test_softmax(&ctx);
            break;
        case 9:
            test_layernorm(&ctx);
            break;
        default:
            printf("\n[ Invalid choice. Try again. ]\n\n");
        }
    }

    vk_cleanup(&ctx);
    return 0;
}