#include "blis.h"
#include <stdio.h>
#include <stdint.h>
#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <stdbool.h>
#include "../../inc/kernals/softmax.h"
#include "../../inc/kernals/attention.h"

void kernel_attention_cpu_f32_forward(const float* __restrict Q, const float* __restrict K,
    const float* __restrict V, const uint32_t n, const uint32_t d, float* __restrict out,
    const bool masked) {

    uint32_t score_dim = n * n;
    size_t bytes = score_dim * sizeof(float);

    float* score = (float*)malloc(bytes);
    float* probs = (float*)malloc(bytes);
    float* mask = (float*)malloc(bytes);

    float alpha = 1.0f;
    float beta = 0.0f;

    float min;
    if (masked) {
        min = -INFINITY;
    }
    else {
        min = 0.0f;
    }

    float sqrt_d = sqrtf((float)d);

    bli_sgemm(BLIS_NO_TRANSPOSE, BLIS_TRANSPOSE, n, n, d, &alpha, (float*)Q, 1,
        n, (float*)K, 1, n, &beta, score, n, 1);

    float inv_sqrt_d = 1.0f / sqrt_d;
    bli_sscalv(BLIS_NO_CONJUGATE, score_dim, &inv_sqrt_d, score, 1);

    bli_ssetm(BLIS_NO_CONJUGATE, 1, BLIS_NONUNIT_DIAG, BLIS_UPPER, n, n, &min, mask, n, 1);
    bli_saddm(1, BLIS_NONUNIT_DIAG, BLIS_UPPER, BLIS_NO_TRANSPOSE, n, n, mask, n, 1, score, n, 1);

    kernel_softmax_cpu_f32_forward(score, probs, n, n);

    bli_sgemm(BLIS_NO_TRANSPOSE, BLIS_NO_TRANSPOSE, n, d, n, &alpha, probs, n,
        1, (float*)V, 1, n, &beta, out, 1, n);

    free(score);
    free(probs);
    free(mask);
}