#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "inc/backend/vk_core.h"
#include "inc/backend/vk_partition.h"
#include "inc/kernals/lookup.h"

#define NUM_PARTITIONS 3
#define N (1024 * 1024)

// A config is just an array of kernel ids, run in order
static const uint32_t CONFIG_A[] = { KERNEL_RELU, KERNEL_GELU, KERNEL_SCALE, KERNEL_SILU, KERNEL_SCALE };
static const uint32_t CONFIG_B[] = { KERNEL_SILU, KERNEL_SCALE, KERNEL_GELU, KERNEL_RELU };

// Runs the same config on the CPU using the lookup table's reference functions
static void run_cpu(const uint32_t* config, uint32_t config_len, float* data, uint32_t len) {
    float* tmp = (float*)malloc(len * sizeof(float));
    for (uint32_t i = 0; i < config_len; i++) {
        kernel_lookup(config[i])->cpu(data, tmp, len);
        memcpy(data, tmp, len * sizeof(float));
    }
    free(tmp);
}

static int test_config(VkContext* ctx, const char* name, const uint32_t* config, uint32_t config_len) {
    size_t bytes = N * sizeof(float);
    float* data_cpu = (float*)malloc(bytes);
    float* data_gpu = (float*)malloc(bytes);

    for (size_t i = 0; i < N; i++) {
        data_cpu[i] = ((float)(i % 100) / 10.0f) - 5.0f;
    }
    memcpy(data_gpu, data_cpu, bytes);

    printf("\n[%s] config:", name);
    for (uint32_t i = 0; i < config_len; i++) {
        printf(" %u(%s)", config[i], kernel_lookup(config[i])->name);
    }
    printf("\n");

    PartitionTable table;
    if (!vk_partitions_init(ctx, &table, NUM_PARTITIONS, bytes)) {
        free(data_cpu); free(data_gpu);
        return 1;
    }

    run_cpu(config, config_len, data_cpu, N);
    int ok = vk_partitions_run(ctx, &table, config, config_len, data_gpu, N);
    vk_partitions_cleanup(ctx, &table);

    int mismatch = !ok;
    for (size_t i = 0; ok && i < N; i++) {
        if (fabsf(data_cpu[i] - data_gpu[i]) > 1e-4f) {
            printf("MISMATCH at index %zu: CPU=%f, GPU=%f\n", i, data_cpu[i], data_gpu[i]);
            mismatch = 1;
            break;
        }
    }

    printf("Input[70]: 2.0 -> CPU: %f, GPU: %f\n", data_cpu[70], data_gpu[70]);
    if (!mismatch) {
        printf("Status: SUCCESS (All %d elements match!)\n", N);
    }

    free(data_cpu); free(data_gpu);
    return mismatch;
}

int main() {
    VkContext ctx;
    if (!vk_init(&ctx)) {
        return -1;
    }

    // Compile every shader in the lookup table once
    if (!kernel_table_init(&ctx)) {
        vk_cleanup(&ctx);
        return -1;
    }

    int failed = 0;
    failed += test_config(&ctx, "CONFIG_A", CONFIG_A, sizeof(CONFIG_A) / sizeof(CONFIG_A[0]));
    failed += test_config(&ctx, "CONFIG_B", CONFIG_B, sizeof(CONFIG_B) / sizeof(CONFIG_B[0]));

    kernel_table_cleanup(&ctx);
    vk_cleanup(&ctx);
    return failed ? 1 : 0;
}
