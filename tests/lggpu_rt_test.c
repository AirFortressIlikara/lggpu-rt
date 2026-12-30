/* SPDX-License-Identifier: MIT */
#include "lggpu_rt.h"
#include "lggpu_blas.h"

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint32_t xorshift32(uint32_t* s) {
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static float rand_f(uint32_t* s, float scale) {
    int32_t r = (int32_t)(xorshift32(s) & 0xfff) - 2048;
    return ((float)r / 2048.0f) * scale;
}

static double cosine_f32(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double va = a[i], vb = b[i];
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    if (na == 0.0 && nb == 0.0) return 1.0;
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (sqrt(na) * sqrt(nb));
}

static int test_gemm_f32(void) {
    const int64_t M = 64, N = 64, K = 128;
    float* A = (float*)malloc((size_t)(M * K) * sizeof(float));
    float* B = (float*)malloc((size_t)(N * K) * sizeof(float));
    float* C_ref = (float*)calloc((size_t)(M * N), sizeof(float));
    float* C_gpu = (float*)calloc((size_t)(M * N), sizeof(float));
    float* bias = (float*)malloc((size_t)N * sizeof(float));

    uint32_t rng = 0x12345678u;
    for (int64_t i = 0; i < M * K; ++i) A[i] = rand_f(&rng, 1.0f);
    for (int64_t i = 0; i < N * K; ++i) B[i] = rand_f(&rng, 1.0f);
    for (int64_t i = 0; i < N; ++i) bias[i] = rand_f(&rng, 0.5f);

    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            float acc = bias[n];
            for (int64_t k = 0; k < K; ++k) acc += A[m * K + k] * B[n * K + k];
            C_ref[m * N + n] = acc;
        }
    }

    if (!lggpu_gemm_f32(M, N, K, A, K, B, true, C_gpu, bias)) {
        fprintf(stderr, "FAIL gemm_f32 returned false\n");
        return 1;
    }
    float max_abs = 0.0f;
    for (int64_t i = 0; i < M * N; ++i) {
        float d = fabsf(C_ref[i] - C_gpu[i]);
        if (d > max_abs) max_abs = d;
    }
    double cos = cosine_f32(C_ref, C_gpu, (size_t)(M * N));
    printf("gemm_f32  64x64x128: cos=%.7f maxabs=%.6g\n", cos, max_abs);

    free(A); free(B); free(C_ref); free(C_gpu); free(bias);
    return (cos > 0.9999 && max_abs < 1e-3f) ? 0 : 1;
}

static int test_gemm_i8_raw(void) {
    const int64_t M = 64, N = 64, K = 128;
    int8_t* A = (int8_t*)malloc((size_t)(M * K));
    int8_t* B = (int8_t*)malloc((size_t)(K * N));
    int32_t* C_ref = (int32_t*)calloc((size_t)(M * N), sizeof(int32_t));
    int32_t* C_gpu = (int32_t*)calloc((size_t)(M * N), sizeof(int32_t));

    uint32_t rng = 0x87654321u;
    for (int64_t i = 0; i < M * K; ++i) A[i] = (int8_t)((int32_t)(xorshift32(&rng) % 61) - 30);
    for (int64_t i = 0; i < K * N; ++i) B[i] = (int8_t)((int32_t)(xorshift32(&rng) % 61) - 30);

    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            int32_t acc = 0;
            for (int64_t k = 0; k < K; ++k) acc += (int32_t)A[m * K + k] * (int32_t)B[k * N + n];
            C_ref[m * N + n] = acc;
        }
    }

    if (!lggpu_gemm_i8_raw(M, N, K, A, B, C_gpu)) {
        fprintf(stderr, "FAIL gemm_i8_raw returned false\n");
        return 1;
    }
    int mismatches = 0;
    for (int64_t i = 0; i < M * N; ++i) {
        if (C_ref[i] != C_gpu[i]) ++mismatches;
    }
    printf("gemm_i8_raw 64x64x128: mismatches=%d\n", mismatches);

    free(A); free(B); free(C_ref); free(C_gpu);
    return mismatches == 0 ? 0 : 1;
}

static int test_gemv_i8(void) {
    const int64_t N = 256, K = 1024;
    int8_t* W = (int8_t*)malloc((size_t)(N * K));
    float* S = (float*)malloc((size_t)N * sizeof(float));
    float* X = (float*)malloc((size_t)K * sizeof(float));
    float* bias = (float*)malloc((size_t)N * sizeof(float));
    float* Y_ref = (float*)malloc((size_t)N * sizeof(float));
    float* Y_gpu = (float*)malloc((size_t)N * sizeof(float));

    uint32_t rng = 0xabcdef01u;
    for (int64_t i = 0; i < N * K; ++i) W[i] = (int8_t)((int32_t)(xorshift32(&rng) % 201) - 100);
    for (int64_t i = 0; i < N; ++i) S[i] = 0.01f + fabsf(rand_f(&rng, 0.05f));
    for (int64_t i = 0; i < K; ++i) X[i] = rand_f(&rng, 1.0f);
    for (int64_t i = 0; i < N; ++i) bias[i] = rand_f(&rng, 0.25f);

    for (int64_t n = 0; n < N; ++n) {
        float acc = 0.0f;
        for (int64_t k = 0; k < K; ++k) acc += (float)W[n * K + k] * X[k];
        Y_ref[n] = acc * S[n] + bias[n];
    }

    for (int iter = 0; iter < 2; ++iter) {
        if (iter == 1) {
            for (int64_t i = 0; i < K; ++i) X[i] = rand_f(&rng, 1.0f);
            for (int64_t n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int64_t k = 0; k < K; ++k) acc += (float)W[n * K + k] * X[k];
                Y_ref[n] = acc * S[n] + bias[n];
            }
        }
        if (!lggpu_gemv_i8(N, K, W, S, X, Y_gpu, bias, 0, 0)) {
            fprintf(stderr, "FAIL gemv_i8 iter=%d returned false\n", iter);
            return 1;
        }
        float max_abs = 0.0f;
        for (int64_t i = 0; i < N; ++i) {
            float d = fabsf(Y_ref[i] - Y_gpu[i]);
            if (d > max_abs) max_abs = d;
        }
        double cos = cosine_f32(Y_ref, Y_gpu, (size_t)N);
        printf("gemv_i8   256x1024[%d]: cos=%.7f maxabs=%.6g\n", iter, cos, max_abs);
        if (!(cos > 0.99999 && max_abs < 1e-3f)) {
            free(W); free(S); free(X); free(bias); free(Y_ref); free(Y_gpu);
            return 1;
        }
    }

    free(W); free(S); free(X); free(bias); free(Y_ref); free(Y_gpu);

    /* Merged-style wider N with s_bo reuse (e.g. Q+K+V = 3072x1024) */
    {
        const int64_t NM = 3072, KM = 1024;
        int8_t* WM = (int8_t*)malloc((size_t)(NM * KM));
        float* SM = (float*)malloc((size_t)NM * sizeof(float));
        float* XM = (float*)malloc((size_t)KM * sizeof(float));
        float* YRM = (float*)malloc((size_t)NM * sizeof(float));
        float* YGM = (float*)malloc((size_t)NM * sizeof(float));
        for (int64_t i = 0; i < NM * KM; ++i) WM[i] = (int8_t)((int32_t)(xorshift32(&rng) % 201) - 100);
        for (int64_t i = 0; i < NM; ++i) SM[i] = 0.01f + fabsf(rand_f(&rng, 0.05f));
        for (int64_t i = 0; i < KM; ++i) XM[i] = rand_f(&rng, 1.0f);
        for (int64_t n = 0; n < NM; ++n) {
            float acc = 0.0f;
            for (int64_t k = 0; k < KM; ++k) acc += (float)WM[n * KM + k] * XM[k];
            YRM[n] = acc * SM[n];
        }
        if (!lggpu_gemv_i8(NM, KM, WM, SM, XM, YGM, NULL, 0, 0)) {
            fprintf(stderr, "FAIL gemv_i8 merged 3072x1024 returned false\n");
            free(WM); free(SM); free(XM); free(YRM); free(YGM);
            return 1;
        }
        float max_abs = 0.0f;
        for (int64_t i = 0; i < NM; ++i) {
            float d = fabsf(YRM[i] - YGM[i]);
            if (d > max_abs) max_abs = d;
        }
        double cos = cosine_f32(YRM, YGM, (size_t)NM);
        printf("gemv_i8   3072x1024:  cos=%.7f maxabs=%.6g\n", cos, max_abs);
        lggpu_blas_forget_weight(WM);
        free(WM); free(SM); free(XM); free(YRM); free(YGM);
        if (!(cos > 0.99999 && max_abs < 1e-3f)) {
            return 1;
        }
    }
    return 0;
}

static int test_gemv_i4(void) {
    const int64_t N = 256, K = 512;
    const int64_t groups = K / 128;
    uint8_t* W = (uint8_t*)malloc((size_t)(N * K / 2));
    float* S = (float*)malloc((size_t)(N * groups) * sizeof(float));
    float* X = (float*)malloc((size_t)K * sizeof(float));
    float* Y_ref = (float*)malloc((size_t)N * sizeof(float));
    float* Y_gpu = (float*)malloc((size_t)N * sizeof(float));

    uint32_t rng = 0x13572468u;
    for (int64_t i = 0; i < N * (K / 2); ++i) W[i] = (uint8_t)(xorshift32(&rng) & 0xffu);
    for (int64_t i = 0; i < N * groups; ++i) S[i] = 0.02f + fabsf(rand_f(&rng, 0.05f));
    for (int64_t i = 0; i < K; ++i) X[i] = rand_f(&rng, 1.0f);

    for (int64_t n = 0; n < N; ++n) {
        float acc = 0.0f;
        for (int64_t k = 0; k < K; k += 2) {
            uint8_t b = W[n * (K / 2) + k / 2];
            int8_t q0 = (int8_t)((uint8_t)(b << 4)) >> 4;
            int8_t q1 = (int8_t)b >> 4;
            float s0 = S[n * groups + k / 128];
            float s1 = S[n * groups + (k + 1) / 128];
            acc += ((float)q0 * s0) * X[k] + ((float)q1 * s1) * X[k + 1];
        }
        Y_ref[n] = acc;
    }

    for (int iter = 0; iter < 2; ++iter) {
        if (iter == 1) {
            for (int64_t i = 0; i < K; ++i) X[i] = rand_f(&rng, 1.0f);
            for (int64_t n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int64_t k = 0; k < K; k += 2) {
                    uint8_t b = W[n * (K / 2) + k / 2];
                    int8_t q0 = (int8_t)((uint8_t)(b << 4)) >> 4;
                    int8_t q1 = (int8_t)b >> 4;
                    float s0 = S[n * groups + k / 128];
                    float s1 = S[n * groups + (k + 1) / 128];
                    acc += ((float)q0 * s0) * X[k] + ((float)q1 * s1) * X[k + 1];
                }
                Y_ref[n] = acc;
            }
        }
        if (!lggpu_gemv_i4(N, K, W, S, X, Y_gpu, NULL, 0)) {
            fprintf(stderr, "FAIL gemv_i4 iter=%d returned false\n", iter);
            free(W); free(S); free(X); free(Y_ref); free(Y_gpu);
            return 1;
        }
        float max_abs = 0.0f;
        for (int64_t i = 0; i < N; ++i) {
            float d = fabsf(Y_ref[i] - Y_gpu[i]);
            if (d > max_abs) max_abs = d;
        }
        double cos = cosine_f32(Y_ref, Y_gpu, (size_t)N);
        printf("gemv_i4   256x512[%d]: cos=%.7f maxabs=%.6g\n", iter, cos, max_abs);
        if (!(cos > 0.99999 && max_abs < 1e-3f)) {
            free(W); free(S); free(X); free(Y_ref); free(Y_gpu);
            return 1;
        }
    }

    free(W); free(S); free(X); free(Y_ref); free(Y_gpu);
    return 0;
}

static int test_gemm_w8a8(void) {
    const int64_t M = 64, N = 128, K = 256;
    float* A = (float*)malloc((size_t)(M * K) * sizeof(float));
    int8_t* W = (int8_t*)malloc((size_t)(N * K));
    float* WS = (float*)malloc((size_t)N * sizeof(float));
    float* bias = (float*)malloc((size_t)N * sizeof(float));
    float* O_ref = (float*)calloc((size_t)(M * N), sizeof(float));
    float* O_gpu = (float*)calloc((size_t)(M * N), sizeof(float));

    uint32_t rng = 0x2468ace0u;
    for (int64_t i = 0; i < M * K; ++i) A[i] = rand_f(&rng, 1.0f);
    for (int64_t i = 0; i < N * K; ++i) W[i] = (int8_t)((int32_t)(xorshift32(&rng) % 121) - 60);
    for (int64_t i = 0; i < N; ++i) {
        WS[i] = 0.01f + fabsf(rand_f(&rng, 0.04f));
        bias[i] = rand_f(&rng, 0.2f);
    }

    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int64_t k = 0; k < K; ++k) acc += A[m * K + k] * ((float)W[n * K + k] * WS[n]);
            O_ref[m * N + n] = acc + bias[n];
        }
    }

    if (!lggpu_gemm_w8a8(M, N, K, A, W, WS, O_gpu, bias, 0, true)) {
        fprintf(stderr, "FAIL gemm_w8a8 returned false\n");
        return 1;
    }
    double cos = cosine_f32(O_ref, O_gpu, (size_t)(M * N));
    printf("gemm_w8a8 64x128x256: cos=%.7f\n", cos);

    free(A); free(W); free(WS); free(bias); free(O_ref); free(O_gpu);
    return (cos > 0.999) ? 0 : 1;
}

static int test_gemm_w8a8_k5120(void) {
    const int64_t M = 64, N = 64, K = 5120;
    float* A = (float*)malloc((size_t)(M * K) * sizeof(float));
    int8_t* W = (int8_t*)malloc((size_t)(N * K));
    float* WS = (float*)malloc((size_t)N * sizeof(float));
    float* O_ref = (float*)calloc((size_t)(M * N), sizeof(float));
    float* O_gpu = (float*)calloc((size_t)(M * N), sizeof(float));

    uint32_t rng = 0x55aa55aau;
    for (int64_t i = 0; i < M * K; ++i) A[i] = rand_f(&rng, 1.0f);
    for (int64_t i = 0; i < N * K; ++i) W[i] = (int8_t)((int32_t)(xorshift32(&rng) % 121) - 60);
    for (int64_t i = 0; i < N; ++i) WS[i] = 0.01f + fabsf(rand_f(&rng, 0.04f));

    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int64_t k = 0; k < K; ++k) acc += A[m * K + k] * ((float)W[n * K + k] * WS[n]);
            O_ref[m * N + n] = acc;
        }
    }

    if (!lggpu_gemm_w8a8(M, N, K, A, W, WS, O_gpu, NULL, 0, true)) {
        fprintf(stderr, "FAIL gemm_w8a8_k5120 returned false\n");
        return 1;
    }
    double cos = cosine_f32(O_ref, O_gpu, (size_t)(M * N));
    printf("gemm_w8a8 64x64x5120: cos=%.7f\n", cos);

    free(A); free(W); free(WS); free(O_ref); free(O_gpu);
    return (cos > 0.999) ? 0 : 1;
}

static int test_gemm_w8a8_outlier(void) {
    const int64_t M = 64, N = 128, K = 512;
    float* A = (float*)malloc((size_t)(M * K) * sizeof(float));
    int8_t* W = (int8_t*)malloc((size_t)(N * K));
    float* WS = (float*)malloc((size_t)N * sizeof(float));
    float* bias = (float*)malloc((size_t)N * sizeof(float));
    float* O_ref = (float*)calloc((size_t)(M * N), sizeof(float));
    float* O_gpu = (float*)calloc((size_t)(M * N), sizeof(float));

    uint32_t rng = 0x31415926u;
    for (int64_t i = 0; i < M * K; ++i) A[i] = rand_f(&rng, 1.0f);
    for (int64_t r = 0; r < M; ++r) {
        if ((r % 4) != 0) {
            A[r * K + 17] = 500.0f;
            A[r * K + 211] = -800.0f;
        }
    }
    for (int64_t i = 0; i < N * K; ++i) W[i] = (int8_t)((int32_t)(xorshift32(&rng) % 121) - 60);
    for (int64_t i = 0; i < N; ++i) {
        WS[i] = 0.01f + fabsf(rand_f(&rng, 0.04f));
        bias[i] = rand_f(&rng, 0.25f);
    }

    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int64_t k = 0; k < K; ++k) acc += A[m * K + k] * ((float)W[n * K + k] * WS[n]);
            O_ref[m * N + n] = acc + bias[n];
        }
    }

    if (!lggpu_gemm_w8a8(M, N, K, A, W, WS, O_gpu, bias, 0, true)) {
        fprintf(stderr, "FAIL gemm_w8a8_outlier returned false\n");
        free(A); free(W); free(WS); free(bias); free(O_ref); free(O_gpu);
        return 1;
    }
    double cos = cosine_f32(O_ref, O_gpu, (size_t)(M * N));
    printf("gemm_w8a8_outlier 64x128x512: cos=%.7f\n", cos);

    free(A); free(W); free(WS); free(bias); free(O_ref); free(O_gpu);
    return (cos > 0.9999) ? 0 : 1;
}

static int test_gemm_w8a8_k8960(void) {
    const int64_t M = 64, N = 64, K = 8960; /* 5 K-chunks (>4 slots) */
    float* A = (float*)malloc((size_t)(M * K) * sizeof(float));
    int8_t* W = (int8_t*)malloc((size_t)(N * K));
    float* WS = (float*)malloc((size_t)N * sizeof(float));
    float* bias = (float*)malloc((size_t)N * sizeof(float));
    float* O_ref = (float*)calloc((size_t)(M * N), sizeof(float));
    float* O_gpu = (float*)calloc((size_t)(M * N), sizeof(float));

    uint32_t rng = 0x13579bdfu;
    for (int64_t i = 0; i < M * K; ++i) A[i] = rand_f(&rng, 0.5f);
    for (int64_t i = 0; i < N * K; ++i) W[i] = (int8_t)((int32_t)(xorshift32(&rng) % 101) - 50);
    for (int64_t i = 0; i < N; ++i) {
        WS[i] = 0.01f + fabsf(rand_f(&rng, 0.04f));
        bias[i] = rand_f(&rng, 0.25f);
    }

    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int64_t k = 0; k < K; ++k) acc += (double)A[m * K + k] * ((double)W[n * K + k] * (double)WS[n]);
            O_ref[m * N + n] = (float)(acc + bias[n]);
        }
    }

    int rc = 0;
    if (!lggpu_gemm_w8a8(M, N, K, A, W, WS, O_gpu, bias, 0, true)) {
        fprintf(stderr, "FAIL gemm_w8a8_k8960 returned false\n");
        rc = 1;
    } else {
        double cos = cosine_f32(O_ref, O_gpu, (size_t)(M * N));
        printf("gemm_w8a8 64x64x8960: cos=%.7f\n", cos);
        if (!(cos > 0.999)) rc = 1;
    }

    lggpu_blas_invalidate_range(W, (size_t)(N * K));
    free(A); free(W); free(WS); free(bias); free(O_ref); free(O_gpu);
    return rc;
}

static int test_gemm_w4a8_k3584(void) {
    const int64_t M = 64, N = 64, K = 3584, GS = 128; /* 2 K-chunks for w4a8 */
    const int64_t groups = K / GS;
    float* A = (float*)malloc((size_t)(M * K) * sizeof(float));
    uint8_t* W = (uint8_t*)malloc((size_t)(N * K / 2));
    float* WS = (float*)malloc((size_t)(N * groups) * sizeof(float));
    float* bias = (float*)malloc((size_t)N * sizeof(float));
    float* O_ref = (float*)calloc((size_t)(M * N), sizeof(float));
    float* O_gpu = (float*)calloc((size_t)(M * N), sizeof(float));

    uint32_t rng = 0x24681357u;
    for (int64_t i = 0; i < M * K; ++i) A[i] = rand_f(&rng, 0.5f);
    for (int64_t i = 0; i < N * K / 2; ++i) W[i] = (uint8_t)(xorshift32(&rng) & 0xffu);
    for (int64_t i = 0; i < N * groups; ++i) WS[i] = 0.01f + fabsf(rand_f(&rng, 0.04f));
    for (int64_t i = 0; i < N; ++i) bias[i] = rand_f(&rng, 0.25f);

    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            double acc = bias[n];
            for (int64_t k = 0; k < K; ++k) {
                uint8_t packed = W[n * (K / 2) + (k / 2)];
                int32_t q = (k & 1) ? (int32_t)(packed >> 4) : (int32_t)(packed & 0x0f);
                if (q >= 8) q -= 16;
                float wv = (float)q * WS[n * groups + (k / GS)];
                acc += (double)A[m * K + k] * (double)wv;
            }
            O_ref[m * N + n] = (float)acc;
        }
    }

    int rc = 0;
    if (!lggpu_gemm_w4a8(M, N, K, GS, A, W, WS, O_gpu, bias, 0, true)) {
        fprintf(stderr, "FAIL gemm_w4a8_k3584 returned false\n");
        rc = 1;
    } else {
        double cos = cosine_f32(O_ref, O_gpu, (size_t)(M * N));
        printf("gemm_w4a8 64x64x3584: cos=%.7f\n", cos);
        if (!(cos > 0.998)) rc = 1;
    }

    lggpu_blas_invalidate_range(W, (size_t)(N * K / 2));
    free(A); free(W); free(WS); free(bias); free(O_ref); free(O_gpu);
    return rc;
}

typedef struct {
    const float* w_f32;
    int64_t k;
} dequant_test_ctx_t;

static void test_dequant_rows_cb(
    const void* user_ctx,
    int64_t row0,
    int64_t n_rows,
    int64_t k0,
    int64_t kc,
    float* dst_f32) {
    const dequant_test_ctx_t* ctx = (const dequant_test_ctx_t*)user_ctx;
    for (int64_t r = 0; r < n_rows; ++r) {
        memcpy(dst_f32 + (size_t)(r * kc),
               ctx->w_f32 + (size_t)((row0 + r) * ctx->k + k0),
               (size_t)kc * sizeof(float));
    }
}

static int run_dequant_case(int64_t M, int64_t N, int64_t K, int add_outliers, int with_bias) {
    int rc = 0;
    float* A = (float*)malloc((size_t)(M * K) * sizeof(float));
    float* W_f32 = (float*)malloc((size_t)(N * K) * sizeof(float));
    float* WS = (float*)malloc((size_t)N * sizeof(float));
    float* bias = (float*)malloc((size_t)N * sizeof(float));
    float* O_ref = (float*)malloc((size_t)(M * N) * sizeof(float));
    float* O_gpu = (float*)malloc((size_t)(M * N) * sizeof(float));

    uint32_t rng = 0x51525354u;
    for (int64_t i = 0; i < M * K; ++i) A[i] = rand_f(&rng, 0.2f);
    if (add_outliers) {
        A[0 * K + 17] = 80.0f;
        A[5 * K + 193] = -95.0f;
    }
    for (int64_t i = 0; i < N * K; ++i) W_f32[i] = rand_f(&rng, 0.45f);
    for (int64_t n = 0; n < N; ++n) {
        bias[n] = with_bias ? (0.05f * (float)((n % 11) - 5)) : 0.0f;
    }
    dequant_test_ctx_t ctx = {W_f32, K};
    bool scale_ready = false;

    /* Pass 1: cold pack (w_scale_ready=false -> true) */
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1) {
            for (int64_t i = 0; i < M * K; ++i) A[i] = rand_f(&rng, 0.25f);
            if (add_outliers) {
                A[1 * K + 31] = -70.0f;
            }
        }
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t n = 0; n < N; ++n) {
                double acc = with_bias ? (double)bias[n] : 0.0;
                for (int64_t k = 0; k < K; ++k) {
                    acc += (double)A[m * K + k] * (double)W_f32[n * K + k];
                }
                O_ref[m * N + n] = (float)acc;
            }
        }
        if (!lggpu_gemm_w8a8_dequant(M, N, K, A, W_f32, test_dequant_rows_cb, &ctx,
                                     WS, &scale_ready, O_gpu, with_bias ? bias : NULL, 0, true)) {
            printf("gemm_w8a8_dequant %lldx%lldx%lld pass=%d SKIP\n",
                   (long long)M, (long long)N, (long long)K, pass);
            rc = 1;
            break;
        }
        if (!scale_ready) {
            printf("gemm_w8a8_dequant %lldx%lldx%lld pass=%d scale_ready=0 FAIL\n",
                   (long long)M, (long long)N, (long long)K, pass);
            rc = 1;
            break;
        }
        double cos = cosine_f32(O_ref, O_gpu, (size_t)(M * N));
        printf("gemm_w8a8_dequant %lldx%lldx%lld pass=%d outlier=%d: cos=%.7f\n",
               (long long)M, (long long)N, (long long)K, pass, add_outliers, cos);
        if (!(cos > 0.999)) rc = 1;
    }

    lggpu_blas_invalidate_range(W_f32, (size_t)(N * K) * sizeof(float));
    free(A); free(W_f32); free(WS); free(bias); free(O_ref); free(O_gpu);
    return rc;
}

static int test_gemm_w8a8_dequant(void) {
    int rc = 0;
    rc |= run_dequant_case(64, 128, 256, 1, 1);   /* single-chunk + outlier repair */
    rc |= run_dequant_case(64, 64, 3584, 0, 1);   /* multi-chunk + bias */
    return rc;
}

static uint16_t f32_to_f16_rt(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = u & 0x7fffffu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}

static float f16_to_f32_rt(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t u = (exp == 0) ? (mant == 0 ? sign : sign) : (sign | ((exp + 112u) << 23) | (mant << 13));
    float f;
    memcpy(&f, &u, 4);
    return f;
}

typedef struct {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
} test_q4k_blk;

typedef struct {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
} test_q6k_blk;

static int test_gemv_q4k(void) {
    const int64_t N0 = 270, N1 = 150, K = 512;
    const int64_t sbs = K / 256;
    uint32_t rng = 0x4b1d2e3fu;
    test_q4k_blk* w0 = (test_q4k_blk*)malloc((size_t)(N0 * sbs) * sizeof(test_q4k_blk));
    test_q4k_blk* w1 = (test_q4k_blk*)malloc((size_t)(N1 * sbs) * sizeof(test_q4k_blk));
    float* x = (float*)malloc((size_t)K * sizeof(float));
    float* y0_ref = (float*)malloc((size_t)N0 * sizeof(float));
    float* y1_ref = (float*)malloc((size_t)N1 * sizeof(float));
    float* y0_gpu = (float*)calloc((size_t)N0, sizeof(float));
    float* y1_gpu = (float*)calloc((size_t)N1, sizeof(float));
    float* b0 = (float*)malloc((size_t)N0 * sizeof(float));
    float* b1 = (float*)malloc((size_t)N1 * sizeof(float));

    for (int64_t i = 0; i < K; ++i) x[i] = rand_f(&rng, 1.0f);
    for (int64_t i = 0; i < N0; ++i) b0[i] = rand_f(&rng, 0.25f);
    for (int64_t i = 0; i < N1; ++i) b1[i] = rand_f(&rng, 0.25f);

    for (int p = 0; p < 2; ++p) {
        test_q4k_blk* wp = (p == 0) ? w0 : w1;
        int64_t np = (p == 0) ? N0 : N1;
        float* yref = (p == 0) ? y0_ref : y1_ref;
        float* bp = (p == 0) ? b0 : b1;
        for (int64_t c = 0; c < np; ++c) {
            double acc = bp[c];
            for (int64_t sb = 0; sb < sbs; ++sb) {
                test_q4k_blk* blk = &wp[c * sbs + sb];
                blk->d = f32_to_f16_rt(0.004f + fabsf(rand_f(&rng, 0.012f)));
                blk->dmin = f32_to_f16_rt(0.002f + fabsf(rand_f(&rng, 0.008f)));
                for (int i = 0; i < 12; ++i) blk->scales[i] = (uint8_t)(xorshift32(&rng) & 0xffu);
                for (int i = 0; i < 128; ++i) blk->qs[i] = (uint8_t)(xorshift32(&rng) & 0xffu);
                float d = f16_to_f32_rt(blk->d), dm = f16_to_f32_rt(blk->dmin);
                const uint8_t* q = blk->qs;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc0 = (is < 4)
                        ? (blk->scales[is] & 63)
                        : ((blk->scales[is + 4] & 0xF) | ((blk->scales[is - 4] >> 6) << 4));
                    uint8_t m0 = (is < 4)
                        ? (blk->scales[is + 4] & 63)
                        : ((blk->scales[is + 4] >> 4) | ((blk->scales[is] >> 6) << 4));
                    int is1 = is + 1;
                    uint8_t sc1 = (is1 < 4)
                        ? (blk->scales[is1] & 63)
                        : ((blk->scales[is1 + 4] & 0xF) | ((blk->scales[is1 - 4] >> 6) << 4));
                    uint8_t m1 = (is1 < 4)
                        ? (blk->scales[is1 + 4] & 63)
                        : ((blk->scales[is1 + 4] >> 4) | ((blk->scales[is1] >> 6) << 4));
                    for (int l = 0; l < 32; ++l) {
                        acc += (d * sc0 * (q[l] & 0xF) - dm * m0) * x[sb * 256 + j + l];
                        acc += (d * sc1 * (q[l] >> 4)  - dm * m1) * x[sb * 256 + j + 32 + l];
                    }
                    q += 32;
                    is += 2;
                }
            }
            yref[c] = (float)acc;
        }
    }

    int rc = 0;
    if (!lggpu_gemv_q4k(N0, K, w0, x, y0_gpu, b0, 0)) {
        fprintf(stderr, "FAIL gemv_q4k single returned false\n");
        rc = 1;
    } else {
        double cos = cosine_f32(y0_ref, y0_gpu, (size_t)N0);
        printf("gemv_q4k 270x512: cos=%.7f\n", cos);
        if (!(cos > 0.9999)) rc = 1;
    }

    /* Direct y_va path: n == padded np and no K split (N=256, K=512). */
    {
        const int64_t Nd = 256;
        lggpu_bo* ybo = lggpu_rt_alloc_gtt((size_t)Nd * sizeof(float), true);
        if (!ybo) {
            fprintf(stderr, "FAIL gemv_q4k direct-y: alloc failed\n");
            rc = 1;
        } else {
            if (!lggpu_gemv_q4k(Nd, K, w0, x, (float*)ybo->cpu, b0, ybo->va)) {
                fprintf(stderr, "FAIL gemv_q4k direct-y returned false\n");
                rc = 1;
            } else {
                double cos = cosine_f32(y0_ref, (const float*)ybo->cpu, (size_t)Nd);
                printf("gemv_q4k direct-y 256x512: cos=%.7f\n", cos);
                if (!(cos > 0.9999)) rc = 1;
            }
            lggpu_rt_free(ybo);
        }
    }

    const int64_t ns[2] = {N0, N1};
    const void* ws[2] = {w0, w1};
    float* ys[2] = {y0_gpu, y1_gpu};
    const float* bs[2] = {b0, b1};
    memset(y0_gpu, 0, (size_t)N0 * 4u);
    if (!lggpu_gemv_q4k_multi(2, ns, K, ws, x, ys, bs)) {
        fprintf(stderr, "FAIL gemv_q4k_multi returned false\n");
        rc = 1;
    } else {
        double c0 = cosine_f32(y0_ref, y0_gpu, (size_t)N0);
        double c1 = cosine_f32(y1_ref, y1_gpu, (size_t)N1);
        printf("gemv_q4k_multi (270+150)x512: cos0=%.7f cos1=%.7f\n", c0, c1);
        if (!(c0 > 0.9999 && c1 > 0.9999)) rc = 1;
    }

    lggpu_blas_invalidate_range(w0, 1);
    lggpu_blas_invalidate_range(w1, 1);
    free(w0); free(w1); free(x); free(y0_ref); free(y1_ref); free(y0_gpu); free(y1_gpu); free(b0); free(b1);
    return rc;
}

static int test_gemv_q6k(void) {
    const int64_t N = 270, K = 512;
    const int64_t sbs = K / 256;
    uint32_t rng = 0x51a79e21u;
    test_q6k_blk* w = (test_q6k_blk*)malloc((size_t)(N * sbs) * sizeof(test_q6k_blk));
    float* x = (float*)malloc((size_t)K * sizeof(float));
    float* y_ref = (float*)malloc((size_t)N * sizeof(float));
    float* y_gpu = (float*)calloc((size_t)N, sizeof(float));
    float* bias = (float*)malloc((size_t)N * sizeof(float));

    for (int64_t i = 0; i < K; ++i) x[i] = rand_f(&rng, 1.0f);
    for (int64_t c = 0; c < N; ++c) {
        bias[c] = rand_f(&rng, 0.25f);
        double acc = bias[c];
        for (int64_t sb = 0; sb < sbs; ++sb) {
            test_q6k_blk* blk = &w[c * sbs + sb];
            blk->d = f32_to_f16_rt(0.003f + fabsf(rand_f(&rng, 0.01f)));
            for (int i = 0; i < 16; ++i) blk->scales[i] = (int8_t)((int)(xorshift32(&rng) % 121) - 60);
            for (int i = 0; i < 128; ++i) blk->ql[i] = (uint8_t)(xorshift32(&rng) & 0xffu);
            for (int i = 0; i < 64; ++i) blk->qh[i] = (uint8_t)(xorshift32(&rng) & 0xffu);
            float d = f16_to_f32_rt(blk->d);
            const uint8_t* ql = blk->ql;
            const uint8_t* qh = blk->qh;
            const int8_t* sc = blk->scales;
            for (int n = 0; n < 256; n += 128) {
                for (int l = 0; l < 32; ++l) {
                    int is = l / 16;
                    int q1 = (int)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    int q3 = (int)((ql[l +  0]  >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    int q4 = (int)((ql[l + 32]  >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    acc += d * sc[is + 0] * q1 * x[sb * 256 + n + l +  0];
                    acc += d * sc[is + 2] * q2 * x[sb * 256 + n + l + 32];
                    acc += d * sc[is + 4] * q3 * x[sb * 256 + n + l + 64];
                    acc += d * sc[is + 6] * q4 * x[sb * 256 + n + l + 96];
                }
                ql += 64; qh += 32; sc += 8;
            }
        }
        y_ref[c] = (float)acc;
    }

    int rc = 0;
    if (!lggpu_gemv_q6k(N, K, w, x, y_gpu, bias, 0)) {
        fprintf(stderr, "FAIL gemv_q6k returned false\n");
        rc = 1;
    } else {
        double cos = cosine_f32(y_ref, y_gpu, (size_t)N);
        printf("gemv_q6k 270x512: cos=%.7f\n", cos);
        if (!(cos > 0.9999)) rc = 1;
    }
    {
        const int64_t Nd = 256;
        lggpu_bo* ybo = lggpu_rt_alloc_gtt((size_t)Nd * sizeof(float), true);
        if (!ybo) {
            fprintf(stderr, "FAIL gemv_q6k direct-y: alloc failed\n");
            rc = 1;
        } else {
            if (!lggpu_gemv_q6k(Nd, K, w, x, (float*)ybo->cpu, bias, ybo->va)) {
                fprintf(stderr, "FAIL gemv_q6k direct-y returned false\n");
                rc = 1;
            } else {
                double cos = cosine_f32(y_ref, (const float*)ybo->cpu, (size_t)Nd);
                printf("gemv_q6k direct-y 256x512: cos=%.7f\n", cos);
                if (!(cos > 0.9999)) rc = 1;
            }
            lggpu_rt_free(ybo);
        }
    }
    lggpu_blas_invalidate_range(w, 1);
    free(w); free(x); free(y_ref); free(y_gpu); free(bias);
    return rc;
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static void bench_one_q4k(const char* tag, int count, int64_t n_each, int64_t k) {
    const int64_t sbs = k / 256;
    const size_t wbytes = (size_t)n_each * (size_t)sbs * 144u;
    void* w[2] = { malloc(wbytes), count > 1 ? malloc(wbytes) : NULL };
    memset(w[0], 0x3c, wbytes);
    if (w[1]) memset(w[1], 0x3c, wbytes);
    float* x = (float*)malloc((size_t)k * sizeof(float));
    for (int64_t i = 0; i < k; ++i) x[i] = 0.01f * (float)(i % 17 - 8);
    float* y[2] = { (float*)malloc((size_t)n_each * sizeof(float)),
                    count > 1 ? (float*)malloc((size_t)n_each * sizeof(float)) : NULL };
    int64_t nl[2] = { n_each, n_each };
    const void* wl[2] = { w[0], w[1] };
    lggpu_gemv_q4k_multi(count, nl, k, wl, x, y, NULL);
    const int iters = (n_each * count * k > 20000000LL) ? 10 : 30;
    const double t0 = now_ms();
    for (int i = 0; i < iters; ++i) lggpu_gemv_q4k_multi(count, nl, k, wl, x, y, NULL);
    const double ms = (now_ms() - t0) / iters;
    const double bytes = (double)(count * n_each) * (double)sbs * 152.0;
    printf("BENCH %-20s %.4f ms  (%.2f GB/s)\n", tag, ms, bytes / (ms * 1e6));
    lggpu_blas_invalidate_range(w[0], wbytes);
    if (w[1]) lggpu_blas_invalidate_range(w[1], wbytes);
    free(w[0]); free(w[1]); free(x); free(y[0]); free(y[1]);
}

static void bench_one_q6k(const char* tag, int64_t n, int64_t k) {
    const int64_t sbs = k / 256;
    const size_t wbytes = (size_t)n * (size_t)sbs * 210u;
    void* w = malloc(wbytes);
    memset(w, 0x3c, wbytes);
    float* x = (float*)malloc((size_t)k * sizeof(float));
    for (int64_t i = 0; i < k; ++i) x[i] = 0.01f * (float)(i % 17 - 8);
    float* y = (float*)malloc((size_t)n * sizeof(float));
    lggpu_gemv_q6k(n, k, w, x, y, NULL, 0);
    const int iters = (n * k > 50000000LL) ? 5 : 20;
    const double t0 = now_ms();
    for (int i = 0; i < iters; ++i) lggpu_gemv_q6k(n, k, w, x, y, NULL, 0);
    const double ms = (now_ms() - t0) / iters;
    const double bytes = (double)n * (double)sbs * 212.0;
    printf("BENCH %-20s %.4f ms  (%.2f GB/s)\n", tag, ms, bytes / (ms * 1e6));
    lggpu_blas_invalidate_range(w, wbytes);
    free(w); free(x); free(y);
}

static void bench_one_i8(const char* tag, int64_t n, int64_t k) {
    const size_t wbytes = (size_t)n * (size_t)k;
    int8_t* w = (int8_t*)malloc(wbytes);
    memset(w, 1, wbytes);
    float* s = (float*)malloc((size_t)n * sizeof(float));
    for (int64_t i = 0; i < n; ++i) s[i] = 0.01f;
    float* x = (float*)malloc((size_t)k * sizeof(float));
    for (int64_t i = 0; i < k; ++i) x[i] = 0.01f * (float)(i % 17 - 8);
    float* y = (float*)malloc((size_t)n * sizeof(float));
    lggpu_gemv_i8(n, k, w, s, x, y, NULL, 0, 0);
    const int iters = (n * k > 50000000LL) ? 5 : 20;
    const double t0 = now_ms();
    for (int i = 0; i < iters; ++i) lggpu_gemv_i8(n, k, w, s, x, y, NULL, 0, 0);
    const double ms = (now_ms() - t0) / iters;
    const double bytes = (double)n * (double)k;
    printf("BENCH %-20s %.4f ms  (%.2f GB/s)\n", tag, ms, bytes / (ms * 1e6));
    lggpu_blas_invalidate_range(w, wbytes);
    free(w); free(s); free(x); free(y);
}

static void run_15b_bench(void) {
    bench_one_q4k("q4k_1536x1536", 1, 1536, 1536);
    bench_one_q4k("q4k_1792x1536_m2", 2, 896, 1536);
    bench_one_q4k("q4k_8960x1536", 1, 8960, 1536);
    bench_one_q4k("q4k_17920x1536_m2", 2, 8960, 1536);
    bench_one_q4k("q4k_1536x8960", 1, 1536, 8960);
    bench_one_q6k("q6k_1536x8960", 1536, 8960);
    bench_one_q6k("q6k_151936x1536", 151936, 1536);
    bench_one_i8("i8_1536x1536", 1536, 1536);
    bench_one_i8("i8_8960x1536", 8960, 1536);
    bench_one_i8("i8_1536x8960", 1536, 8960);
    bench_one_i8("i8_151936x1536", 151936, 1536);
}

#define RT_TEST_INIT_THREADS 8

struct init_thread_result {
    int init_rc;
    int live;
    int info_live;
    const char* err;
};

static void* init_thread_main(void* arg) {
    struct init_thread_result* r = (struct init_thread_result*)arg;
    r->init_rc = lggpu_rt_init();
    r->live = lggpu_rt_is_live() ? 1 : 0;
    lggpu_rt_info info;
    memset(&info, 0, sizeof(info));
    lggpu_rt_get_info(&info);
    r->info_live = info.live ? 1 : 0;
    r->err = lggpu_rt_last_error();
    return NULL;
}

static int test_runtime_init_threading(void) {
    pthread_t tids[RT_TEST_INIT_THREADS];
    struct init_thread_result results[RT_TEST_INIT_THREADS];
    memset(results, 0, sizeof(results));
    int created = 0;
    for (int i = 0; i < RT_TEST_INIT_THREADS; ++i) {
        if (pthread_create(&tids[i], NULL, init_thread_main, &results[i]) != 0) {
            fprintf(stderr, "FAIL pthread_create for init test\n");
            break;
        }
        ++created;
    }
    for (int i = 0; i < created; ++i) pthread_join(tids[i], NULL);
    if (created != RT_TEST_INIT_THREADS) return 1;
    const struct init_thread_result* first = &results[0];
    for (int i = 0; i < RT_TEST_INIT_THREADS; ++i) {
        if (results[i].init_rc != first->init_rc ||
            results[i].live != first->live ||
            results[i].info_live != first->info_live ||
            strcmp(results[i].err, first->err) != 0) {
            fprintf(stderr,
                    "FAIL init threading mismatch at %d: rc=%d/%d live=%d/%d info=%d/%d err='%s'/'%s'\n",
                    i, results[i].init_rc, first->init_rc,
                    results[i].live, first->live,
                    results[i].info_live, first->info_live,
                    results[i].err, first->err);
            return 1;
        }
    }
    printf("runtime threading: %d threads init_rc=%d live=%d err='%s'\n",
           created, first->init_rc, first->live, first->err);
    return 0;
}

#define RT_TEST_ENV_THREADS 8

struct env_thread_result {
    int async_enabled;
};

static void* env_thread_main(void* arg) {
    struct env_thread_result* r = (struct env_thread_result*)arg;
    r->async_enabled = lggpu_rt_async_enabled() ? 1 : 0;
    return NULL;
}

static int test_env_cache(void) {
    pthread_t tids[RT_TEST_ENV_THREADS];
    struct env_thread_result results[RT_TEST_ENV_THREADS];
    memset(results, 0, sizeof(results));
    int created = 0;
    for (int i = 0; i < RT_TEST_ENV_THREADS; ++i) {
        if (pthread_create(&tids[i], NULL, env_thread_main, &results[i]) != 0) {
            fprintf(stderr, "FAIL pthread_create for env test\n");
            break;
        }
        ++created;
    }
    for (int i = 0; i < created; ++i) pthread_join(tids[i], NULL);
    if (created != RT_TEST_ENV_THREADS) return 1;
    for (int i = 1; i < RT_TEST_ENV_THREADS; ++i) {
        if (results[i].async_enabled != results[0].async_enabled) {
            fprintf(stderr, "FAIL env threading mismatch at %d\n", i);
            return 1;
        }
    }
    const char* before = getenv("LGGPU_KCD_ASYNC");
    const bool had_before = before != NULL;
    char saved[256];
    saved[0] = '\0';
    if (had_before) snprintf(saved, sizeof(saved), "%s", before);
    const int first = results[0].async_enabled;
    if (had_before) unsetenv("LGGPU_KCD_ASYNC");
    else setenv("LGGPU_KCD_ASYNC", "1", 1);
    const int second = lggpu_rt_async_enabled() ? 1 : 0;
    if (had_before) setenv("LGGPU_KCD_ASYNC", saved, 1);
    else unsetenv("LGGPU_KCD_ASYNC");
    if (first != second) {
        fprintf(stderr, "FAIL env cache changed after first use: %d -> %d\n",
                first, second);
        return 1;
    }
    printf("env cache: %d threads async_enabled=%d after-change=%d (cached)\n",
           created, first, second);
    return 0;
}

static int test_gemm_f32_multi_chunk(void) {
    const int64_t M = 64, N = 64, K = 2112; /* > 2048 so 2-slot K-chunk ping-pong runs */
    float* A = (float*)malloc((size_t)(M * K) * sizeof(float));
    float* B = (float*)malloc((size_t)(N * K) * sizeof(float));
    float* C_ref = (float*)calloc((size_t)(M * N), sizeof(float));
    float* C_gpu = (float*)calloc((size_t)(M * N), sizeof(float));
    float* bias = (float*)malloc((size_t)N * sizeof(float));

    uint32_t rng = 0x2468ace1u;
    for (int64_t i = 0; i < M * K; ++i) A[i] = rand_f(&rng, 0.5f);
    for (int64_t i = 0; i < N * K; ++i) B[i] = rand_f(&rng, 0.5f);
    for (int64_t i = 0; i < N; ++i) bias[i] = rand_f(&rng, 0.5f);

    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            double acc = bias[n];
            for (int64_t k = 0; k < K; ++k) acc += (double)A[m * K + k] * (double)B[n * K + k];
            C_ref[m * N + n] = (float)acc;
        }
    }

    int rc = 0;
    if (!lggpu_gemm_f32(M, N, K, A, K, B, true, C_gpu, bias)) {
        fprintf(stderr, "FAIL gemm_f32_multi_chunk returned false\n");
        rc = 1;
    } else {
        float max_abs = 0.0f;
        for (int64_t i = 0; i < M * N; ++i) {
            float d = fabsf(C_ref[i] - C_gpu[i]);
            if (d > max_abs) max_abs = d;
        }
        double cos = cosine_f32(C_ref, C_gpu, (size_t)(M * N));
        printf("gemm_f32  64x64x2112: cos=%.7f maxabs=%.6g\n", cos, max_abs);
        if (!(cos > 0.9999 && max_abs < 2e-2f)) rc = 1;
    }

    free(A); free(B); free(C_ref); free(C_gpu); free(bias);
    return rc;
}

static int test_gemv_i8_batch(void) {
    const int64_t M = 10, N = 256, K = 512; /* M > 8 exercises 8-slot async wrap */
    int8_t* W = (int8_t*)malloc((size_t)(N * K));
    float* S = (float*)malloc((size_t)N * sizeof(float));
    float* X = (float*)malloc((size_t)(M * K) * sizeof(float));
    float* bias = (float*)malloc((size_t)N * sizeof(float));
    float* Y_ref = (float*)calloc((size_t)(M * N), sizeof(float));
    float* Y_gpu = (float*)calloc((size_t)(M * N), sizeof(float));

    uint32_t rng = 0x31415926u;
    for (int64_t i = 0; i < N * K; ++i) W[i] = (int8_t)((int32_t)(xorshift32(&rng) % 121) - 60);
    for (int64_t i = 0; i < N; ++i) {
        S[i] = 0.01f + fabsf(rand_f(&rng, 0.04f));
        bias[i] = rand_f(&rng, 0.25f);
    }
    for (int64_t i = 0; i < M * K; ++i) X[i] = rand_f(&rng, 1.0f);

    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int64_t k = 0; k < K; ++k) acc += (double)W[n * K + k] * (double)X[m * K + k];
            Y_ref[m * N + n] = (float)(acc * S[n] + bias[n]);
        }
    }

    int rc = 0;
    if (!lggpu_gemv_i8_batch(M, N, K, W, S, X, K, Y_gpu, N, bias)) {
        fprintf(stderr, "FAIL gemv_i8_batch returned false\n");
        rc = 1;
    } else {
        float max_abs = 0.0f;
        for (int64_t i = 0; i < M * N; ++i) {
            float d = fabsf(Y_ref[i] - Y_gpu[i]);
            if (d > max_abs) max_abs = d;
        }
        double cos = cosine_f32(Y_ref, Y_gpu, (size_t)(M * N));
        printf("gemv_i8_batch 10x256x512: cos=%.7f maxabs=%.6g\n", cos, max_abs);
        if (!(cos > 0.99999 && max_abs < 2e-3f)) rc = 1;
    }

    lggpu_blas_forget_weight(W);
    free(W); free(S); free(X); free(bias); free(Y_ref); free(Y_gpu);
    return rc;
}

static int test_gemv_q4k_multi_batch(void) {
    const int64_t M = 10, N0 = 270, N1 = 150, K = 512;
    const int64_t sbs = K / 256;
    uint32_t rng = 0x76543210u;
    test_q4k_blk* w0 = (test_q4k_blk*)malloc((size_t)(N0 * sbs) * sizeof(test_q4k_blk));
    test_q4k_blk* w1 = (test_q4k_blk*)malloc((size_t)(N1 * sbs) * sizeof(test_q4k_blk));
    float* x = (float*)malloc((size_t)(M * K) * sizeof(float));
    float* y0_ref = (float*)malloc((size_t)(M * N0) * sizeof(float));
    float* y1_ref = (float*)malloc((size_t)(M * N1) * sizeof(float));
    float* y0_gpu = (float*)calloc((size_t)(M * N0), sizeof(float));
    float* y1_gpu = (float*)calloc((size_t)(M * N1), sizeof(float));
    float* b0 = (float*)malloc((size_t)N0 * sizeof(float));
    float* b1 = (float*)malloc((size_t)N1 * sizeof(float));

    for (int64_t i = 0; i < M * K; ++i) x[i] = rand_f(&rng, 1.0f);
    for (int64_t i = 0; i < N0; ++i) b0[i] = rand_f(&rng, 0.25f);
    for (int64_t i = 0; i < N1; ++i) b1[i] = rand_f(&rng, 0.25f);

    for (int p = 0; p < 2; ++p) {
        test_q4k_blk* wp = (p == 0) ? w0 : w1;
        int64_t np = (p == 0) ? N0 : N1;
        for (int64_t c = 0; c < np; ++c) {
            for (int64_t sb = 0; sb < sbs; ++sb) {
                test_q4k_blk* blk = &wp[c * sbs + sb];
                blk->d = f32_to_f16_rt(0.004f + fabsf(rand_f(&rng, 0.012f)));
                blk->dmin = f32_to_f16_rt(0.002f + fabsf(rand_f(&rng, 0.008f)));
                for (int i = 0; i < 12; ++i) blk->scales[i] = (uint8_t)(xorshift32(&rng) & 0xffu);
                for (int i = 0; i < 128; ++i) blk->qs[i] = (uint8_t)(xorshift32(&rng) & 0xffu);
            }
        }
    }
    for (int64_t m = 0; m < M; ++m) {
        const float* xm = x + m * K;
        for (int p = 0; p < 2; ++p) {
            const test_q4k_blk* wp = (p == 0) ? w0 : w1;
            int64_t np = (p == 0) ? N0 : N1;
            float* yref = ((p == 0) ? y0_ref : y1_ref) + m * np;
            const float* bp = (p == 0) ? b0 : b1;
            for (int64_t c = 0; c < np; ++c) {
                double acc = bp[c];
                for (int64_t sb = 0; sb < sbs; ++sb) {
                    const test_q4k_blk* blk = &wp[c * sbs + sb];
                    float d = f16_to_f32_rt(blk->d), dm = f16_to_f32_rt(blk->dmin);
                    const uint8_t* q = blk->qs;
                    int is = 0;
                    for (int j = 0; j < 256; j += 64) {
                        uint8_t sc0 = (is < 4)
                            ? (blk->scales[is] & 63)
                            : ((blk->scales[is + 4] & 0xF) | ((blk->scales[is - 4] >> 6) << 4));
                        uint8_t m0 = (is < 4)
                            ? (blk->scales[is + 4] & 63)
                            : ((blk->scales[is + 4] >> 4) | ((blk->scales[is] >> 6) << 4));
                        int is1 = is + 1;
                        uint8_t sc1 = (is1 < 4)
                            ? (blk->scales[is1] & 63)
                            : ((blk->scales[is1 + 4] & 0xF) | ((blk->scales[is1 - 4] >> 6) << 4));
                        uint8_t m1 = (is1 < 4)
                            ? (blk->scales[is1 + 4] & 63)
                            : ((blk->scales[is1 + 4] >> 4) | ((blk->scales[is1] >> 6) << 4));
                        for (int l = 0; l < 32; ++l) {
                            acc += (d * sc0 * (q[l] & 0xF) - dm * m0) * xm[sb * 256 + j + l];
                            acc += (d * sc1 * (q[l] >> 4)  - dm * m1) * xm[sb * 256 + j + 32 + l];
                        }
                        q += 32;
                        is += 2;
                    }
                }
                yref[c] = (float)acc;
            }
        }
    }

    const int64_t ns[2] = {N0, N1};
    const void* ws[2] = {w0, w1};
    float* ys[2] = {y0_gpu, y1_gpu};
    const int64_t y_strides[2] = {N0, N1};
    const float* bs[2] = {b0, b1};
    int rc = 0;
    if (!lggpu_gemv_q4k_multi_batch(2, M, ns, K, ws, x, K, ys, y_strides, bs)) {
        fprintf(stderr, "FAIL gemv_q4k_multi_batch returned false\n");
        rc = 1;
    } else {
        double c0 = cosine_f32(y0_ref, y0_gpu, (size_t)(M * N0));
        double c1 = cosine_f32(y1_ref, y1_gpu, (size_t)(M * N1));
        printf("gemv_q4k_multi_batch 10x(270+150)x512: cos0=%.7f cos1=%.7f\n", c0, c1);
        if (!(c0 > 0.9999 && c1 > 0.9999)) rc = 1;
    }

    lggpu_blas_invalidate_range(w0, 1);
    lggpu_blas_invalidate_range(w1, 1);
    free(w0); free(w1); free(x); free(y0_ref); free(y1_ref); free(y0_gpu); free(y1_gpu); free(b0); free(b1);
    return rc;
}

static int test_gemv_q6k_batch(void) {
    const int64_t M = 10, N = 270, K = 512;
    const int64_t sbs = K / 256;
    uint32_t rng = 0x9e3779b9u;
    test_q6k_blk* w = (test_q6k_blk*)malloc((size_t)(N * sbs) * sizeof(test_q6k_blk));
    float* x = (float*)malloc((size_t)(M * K) * sizeof(float));
    float* y_ref = (float*)malloc((size_t)(M * N) * sizeof(float));
    float* y_gpu = (float*)calloc((size_t)(M * N), sizeof(float));
    float* bias = (float*)malloc((size_t)N * sizeof(float));

    for (int64_t i = 0; i < M * K; ++i) x[i] = rand_f(&rng, 1.0f);
    for (int64_t c = 0; c < N; ++c) {
        bias[c] = rand_f(&rng, 0.25f);
        for (int64_t sb = 0; sb < sbs; ++sb) {
            test_q6k_blk* blk = &w[c * sbs + sb];
            blk->d = f32_to_f16_rt(0.003f + fabsf(rand_f(&rng, 0.01f)));
            for (int i = 0; i < 16; ++i) blk->scales[i] = (int8_t)((int)(xorshift32(&rng) % 121) - 60);
            for (int i = 0; i < 128; ++i) blk->ql[i] = (uint8_t)(xorshift32(&rng) & 0xffu);
            for (int i = 0; i < 64; ++i) blk->qh[i] = (uint8_t)(xorshift32(&rng) & 0xffu);
        }
    }
    for (int64_t m = 0; m < M; ++m) {
        const float* xm = x + m * K;
        float* yref = y_ref + m * N;
        for (int64_t c = 0; c < N; ++c) {
            double acc = bias[c];
            for (int64_t sb = 0; sb < sbs; ++sb) {
                const test_q6k_blk* blk = &w[c * sbs + sb];
                float d = f16_to_f32_rt(blk->d);
                const uint8_t* ql = blk->ql;
                const uint8_t* qh = blk->qh;
                const int8_t* sc = blk->scales;
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        int is = l / 16;
                        int q1 = (int)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        int q3 = (int)((ql[l +  0]  >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        int q4 = (int)((ql[l + 32]  >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        acc += d * sc[is + 0] * q1 * xm[sb * 256 + n + l +  0];
                        acc += d * sc[is + 2] * q2 * xm[sb * 256 + n + l + 32];
                        acc += d * sc[is + 4] * q3 * xm[sb * 256 + n + l + 64];
                        acc += d * sc[is + 6] * q4 * xm[sb * 256 + n + l + 96];
                    }
                    ql += 64; qh += 32; sc += 8;
                }
            }
            yref[c] = (float)acc;
        }
    }

    int rc = 0;
    if (!lggpu_gemv_q6k_batch(M, N, K, w, x, K, y_gpu, N, bias)) {
        fprintf(stderr, "FAIL gemv_q6k_batch returned false\n");
        rc = 1;
    } else {
        double cos = cosine_f32(y_ref, y_gpu, (size_t)(M * N));
        printf("gemv_q6k_batch 10x270x512: cos=%.7f\n", cos);
        if (!(cos > 0.9999)) rc = 1;
    }
    lggpu_blas_invalidate_range(w, 1);
    free(w); free(x); free(y_ref); free(y_gpu); free(bias);
    return rc;
}

static int test_gemv_s6k(void) {
    const int64_t N = 270, K = 512;
    const int64_t sbs = K / 256;
    uint32_t rng = 0x56a12345u;
    typedef struct __attribute__((packed)) {
        uint16_t d;
        uint8_t scales[4];
        uint8_t ql[128];
        uint8_t qh[64];
    } test_s6k_blk;
    test_s6k_blk* w = (test_s6k_blk*)malloc((size_t)(N * sbs) * sizeof(test_s6k_blk));
    float* x = (float*)malloc((size_t)K * sizeof(float));
    float* y_ref = (float*)malloc((size_t)N * sizeof(float));
    float* y_gpu = (float*)malloc((size_t)N * sizeof(float));
    float* bias = (float*)malloc((size_t)N * sizeof(float));
    if (!w || !x || !y_ref || !y_gpu || !bias) {
        free(w); free(x); free(y_ref); free(y_gpu); free(bias);
        return 1;
    }
    for (int64_t i = 0; i < N * sbs; ++i) {
        w[i].d = 0x2c00u + (uint16_t)(xorshift32(&rng) & 0x07ffu);
        for (int g = 0; g < 4; ++g) w[i].scales[g] = (uint8_t)(xorshift32(&rng) & 0xffu);
        for (int j = 0; j < 128; ++j) w[i].ql[j] = (uint8_t)(xorshift32(&rng) & 0xffu);
        for (int j = 0; j < 64; ++j) w[i].qh[j] = (uint8_t)(xorshift32(&rng) & 0xffu);
    }
    for (int64_t i = 0; i < K; ++i) x[i] = rand_f(&rng, 1.0f);
    for (int64_t i = 0; i < N; ++i) bias[i] = rand_f(&rng, 0.25f);

    int8_t* xq = (int8_t*)malloc((size_t)K);
    float* xd = (float*)malloc((size_t)(sbs * 4) * sizeof(float));
    float* xs = (float*)malloc((size_t)(sbs * 4) * sizeof(float));
    for (int64_t sb = 0; sb < sbs; ++sb) {
        for (int g = 0; g < 4; ++g) {
            const float* gp = x + sb * 256 + g * 64;
            float amax = 0.0f;
            for (int i = 0; i < 64; ++i) {
                float v = fabsf(gp[i]);
                if (v > amax) amax = v;
            }
            float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int32_t sum_q = 0;
            for (int i = 0; i < 64; ++i) {
                long qi = lrintf(gp[i] * inv);
                if (qi > 127) qi = 127;
                else if (qi < -127) qi = -127;
                xq[sb * 256 + g * 64 + i] = (int8_t)qi;
                sum_q += (int32_t)qi;
            }
            xd[sb * 4 + g] = d;
            xs[sb * 4 + g] = (float)sum_q * d;
        }
    }
    for (int64_t r = 0; r < N; ++r) {
        double acc = (double)bias[r];
        for (int64_t sb = 0; sb < sbs; ++sb) {
            const test_s6k_blk* blk = &w[r * sbs + sb];
            float d0 = f16_to_f32_rt(blk->d) * (1.0f / 255.0f);
            for (int g = 0; g < 4; ++g) {
                const uint8_t* pl = blk->ql + g * 32;
                const uint8_t* ph = blk->qh + g * 16;
                const int8_t* qx = xq + sb * 256 + g * 64;
                int32_t du = 0;
                for (int i = 0; i < 64; ++i) {
                    int lo = (i & 1) ? (pl[i >> 1] >> 4) : (pl[i >> 1] & 15);
                    int hi = ((ph[i >> 2] >> (2 * (i & 3))) & 3) << 4;
                    du += (lo | hi) * (int32_t)qx[i];
                }
                acc += (double)(d0 * (float)blk->scales[g]) *
                       ((double)du * xd[sb * 4 + g] - 31.5 * xs[sb * 4 + g]);
            }
        }
        y_ref[r] = (float)acc;
    }
    int rc = 0;
    if (!lggpu_gemv_s6k(N, K, w, x, y_gpu, bias, 0)) {
        fprintf(stderr, "FAIL gemv_s6k returned false\n");
        rc = 1;
    } else {
        double cos = cosine_f32(y_ref, y_gpu, (size_t)N);
        printf("gemv_s6k 270x512: cos=%.7f\n", cos);
        if (!(cos > 0.999999)) rc = 1;
    }
    lggpu_blas_invalidate_range(w, 1);
    free(xq); free(xd); free(xs);
    free(w); free(x); free(y_ref); free(y_gpu); free(bias);
    return rc;
}

static int test_gemv_s8k(void) {
    const int64_t N = 270, K = 512;
    const int64_t sbs = K / 256;
    uint32_t rng = 0x58b98765u;
    typedef struct __attribute__((packed)) {
        uint16_t d;
        uint8_t scales[4];
        int8_t q[256];
    } test_s8k_blk;
    test_s8k_blk* w = (test_s8k_blk*)malloc((size_t)(N * sbs) * sizeof(test_s8k_blk));
    float* x = (float*)malloc((size_t)K * sizeof(float));
    float* y_ref = (float*)malloc((size_t)N * sizeof(float));
    float* y_gpu = (float*)malloc((size_t)N * sizeof(float));
    float* bias = (float*)malloc((size_t)N * sizeof(float));
    if (!w || !x || !y_ref || !y_gpu || !bias) {
        free(w); free(x); free(y_ref); free(y_gpu); free(bias);
        return 1;
    }
    for (int64_t i = 0; i < N * sbs; ++i) {
        w[i].d = 0x2c00u + (uint16_t)(xorshift32(&rng) & 0x07ffu);
        for (int g = 0; g < 4; ++g) w[i].scales[g] = (uint8_t)(xorshift32(&rng) & 0xffu);
        for (int j = 0; j < 256; ++j) w[i].q[j] = (int8_t)((int)(xorshift32(&rng) % 255u) - 127);
    }
    for (int64_t i = 0; i < K; ++i) x[i] = rand_f(&rng, 1.0f);
    for (int64_t i = 0; i < N; ++i) bias[i] = rand_f(&rng, 0.25f);

    int8_t* xq = (int8_t*)malloc((size_t)K);
    float* xd = (float*)malloc((size_t)(sbs * 4) * sizeof(float));
    for (int64_t sb = 0; sb < sbs; ++sb) {
        for (int g = 0; g < 4; ++g) {
            const float* gp = x + sb * 256 + g * 64;
            float amax = 0.0f;
            for (int i = 0; i < 64; ++i) {
                float v = fabsf(gp[i]);
                if (v > amax) amax = v;
            }
            float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            for (int i = 0; i < 64; ++i) {
                long qi = lrintf(gp[i] * inv);
                if (qi > 127) qi = 127;
                else if (qi < -127) qi = -127;
                xq[sb * 256 + g * 64 + i] = (int8_t)qi;
            }
            xd[sb * 4 + g] = d;
        }
    }
    for (int64_t r = 0; r < N; ++r) {
        double acc = (double)bias[r];
        for (int64_t sb = 0; sb < sbs; ++sb) {
            const test_s8k_blk* blk = &w[r * sbs + sb];
            float d0 = f16_to_f32_rt(blk->d) * (1.0f / 255.0f);
            for (int g = 0; g < 4; ++g) {
                int32_t dot = 0;
                for (int i = 0; i < 64; ++i) {
                    dot += (int32_t)blk->q[g * 64 + i] * (int32_t)xq[sb * 256 + g * 64 + i];
                }
                acc += (double)(d0 * (float)blk->scales[g] * xd[sb * 4 + g]) * (double)dot;
            }
        }
        y_ref[r] = (float)acc;
    }
    int rc = 0;
    if (!lggpu_gemv_s8k(N, K, w, x, y_gpu, bias, 0)) {
        fprintf(stderr, "FAIL gemv_s8k returned false\n");
        rc = 1;
    } else {
        double cos = cosine_f32(y_ref, y_gpu, (size_t)N);
        printf("gemv_s8k 270x512: cos=%.7f\n", cos);
        if (!(cos > 0.999999)) rc = 1;
    }
    lggpu_blas_invalidate_range(w, 1);
    free(xq); free(xd);
    free(w); free(x); free(y_ref); free(y_gpu); free(bias);
    return rc;
}

static int test_launch_lock_recursion(void) {
    const int rc1 = lggpu_rt_acquire();
    const int rc2 = (rc1 == 0) ? lggpu_rt_acquire() : -1;
    if (rc1 == 0) {
        if (rc2 == 0) lggpu_rt_release();
        lggpu_rt_release();
    }
    if (rc1 != 0 || rc2 != 0) {
        fprintf(stderr, "FAIL launch lock recursion: acquire1=%d acquire2=%d\n",
                rc1, rc2);
        return 1;
    }
    const int sync_rc = lggpu_rt_sync();
    if (sync_rc != 0) {
        fprintf(stderr, "FAIL launch lock recursion: sync rc=%d\n", sync_rc);
        return 1;
    }
    printf("launch lock: nested acquire/release and sync OK\n");
    return 0;
}

static int test_conv2d_gpu_f32(void) {
    const int64_t N = 1, C_in = 16, H = 16, W = 16, C_out = 64, KH = 3, KW = 3;
    const size_t in_n = (size_t)(N * C_in * H * W);
    const size_t w_n = (size_t)(C_out * C_in * KH * KW);
    const size_t out_n = (size_t)(N * C_out * H * W);
    float* in = (float*)malloc(in_n * sizeof(float));
    float* w = (float*)malloc(w_n * sizeof(float));
    float* bias = (float*)malloc((size_t)C_out * sizeof(float));
    float* ref = (float*)malloc(out_n * sizeof(float));
    float* got = (float*)malloc(out_n * sizeof(float));
    if (!in || !w || !bias || !ref || !got) {
        free(in); free(w); free(bias); free(ref); free(got);
        return 1;
    }
    for (size_t i = 0; i < in_n; ++i) in[i] = (float)((int)(i % 19) - 9) * 0.05f;
    for (size_t i = 0; i < w_n; ++i) w[i] = (float)((int)(i % 13) - 6) * 0.04f;
    for (int64_t i = 0; i < C_out; ++i) bias[i] = (float)(i - 32) * 0.01f;

    int rc = 0;
    struct timespec ts0, ts1, ts2;
    clock_gettime(CLOCK_MONOTONIC, &ts0);
    const bool ok_cpu = lggpu_conv2d_f32(
        ref, in, w, bias, N, C_in, H, W, C_out, KH, KW, 1, 1, 1, 1, 1, 1, 1);
    clock_gettime(CLOCK_MONOTONIC, &ts1);
    const bool ok_gpu = lggpu_conv2d_gpu_f32(
        got, in, w, bias, N, C_in, H, W, C_out, KH, KW, 1, 1, 1, 1, 1, 1, 1);
    clock_gettime(CLOCK_MONOTONIC, &ts2);
    if (!ok_cpu || !ok_gpu) {
        fprintf(stderr, "FAIL conv2d_gpu_f32 returned false\n");
        rc = 1;
    } else {
        double cpu_ms = (ts1.tv_sec - ts0.tv_sec) * 1e3 + (ts1.tv_nsec - ts0.tv_nsec) * 1e-6;
        double gpu_ms = (ts2.tv_sec - ts1.tv_sec) * 1e3 + (ts2.tv_nsec - ts1.tv_nsec) * 1e-6;
        double cos = cosine_f32(ref, got, out_n);
        float maxabs = 0.0f;
        for (size_t i = 0; i < out_n; ++i) {
            float d = fabsf(ref[i] - got[i]);
            if (d > maxabs) maxabs = d;
        }
        printf(
            "conv2d_gpu_f32 1x16x16x16->64: cos=%.7f maxabs=%g (cpu=%.2f ms gpu=%.2f ms)\n",
            cos, maxabs, cpu_ms, gpu_ms);
        if (!(cos > 0.999999 && maxabs < 1e-4f)) rc = 1;
    }

    // 1x1 pointwise zero-copy fast path (1x64x16x16 -> 64, 1x1, stride=1, pad=0)
    const int64_t P_CIN = 64, P_COUT = 64;
    const size_t pin_n = (size_t)(N * P_CIN * H * W);
    const size_t pw_n = (size_t)(P_COUT * P_CIN);
    const size_t pout_n = (size_t)(N * P_COUT * H * W);
    float* pin = (float*)malloc(pin_n * sizeof(float));
    float* pw = (float*)malloc(pw_n * sizeof(float));
    float* pref = (float*)malloc(pout_n * sizeof(float));
    float* pgot = (float*)malloc(pout_n * sizeof(float));
    if (!pin || !pw || !pref || !pgot) {
        free(pin); free(pw); free(pref); free(pgot);
        rc = 1;
    } else {
        for (size_t i = 0; i < pin_n; ++i) pin[i] = (float)((int)(i % 17) - 8) * 0.05f;
        for (size_t i = 0; i < pw_n; ++i) pw[i] = (float)((int)(i % 11) - 5) * 0.04f;
        clock_gettime(CLOCK_MONOTONIC, &ts0);
        const bool p_cpu = lggpu_conv2d_f32(
            pref, pin, pw, bias, N, P_CIN, H, W, P_COUT, 1, 1, 1, 1, 0, 0, 1, 1, 1);
        clock_gettime(CLOCK_MONOTONIC, &ts1);
        const bool p_gpu = lggpu_conv2d_gpu_f32(
            pgot, pin, pw, bias, N, P_CIN, H, W, P_COUT, 1, 1, 1, 1, 0, 0, 1, 1, 1);
        clock_gettime(CLOCK_MONOTONIC, &ts2);
        if (!p_cpu || !p_gpu) {
            fprintf(stderr, "FAIL conv2d_gpu_f32 1x1 returned false\n");
            rc = 1;
        } else {
            double pcpu_ms = (ts1.tv_sec - ts0.tv_sec) * 1e3 + (ts1.tv_nsec - ts0.tv_nsec) * 1e-6;
            double pgpu_ms = (ts2.tv_sec - ts1.tv_sec) * 1e3 + (ts2.tv_nsec - ts1.tv_nsec) * 1e-6;
            double pcos = cosine_f32(pref, pgot, pout_n);
            float pmax = 0.0f;
            for (size_t i = 0; i < pout_n; ++i) {
                float d = fabsf(pref[i] - pgot[i]);
                if (d > pmax) pmax = d;
            }
            printf(
                "conv2d_gpu_f32 1x64x16x16->64 (1x1): cos=%.7f maxabs=%g (cpu=%.2f ms gpu=%.2f ms)\n",
                pcos, pmax, pcpu_ms, pgpu_ms);
            if (!(pcos > 0.999999 && pmax < 1e-4f)) rc = 1;
        }
        lggpu_blas_invalidate_range(pw, 1);
        free(pin); free(pw); free(pref); free(pgot);
    }

    // Depthwise grouped conv (groups=16: 1x16x16x16 -> 16, 3x3, pad=1)
    const size_t dw_w_n = (size_t)(C_in * KH * KW);
    const size_t dw_out_n = (size_t)(N * C_in * H * W);
    float* dw_w = (float*)malloc(dw_w_n * sizeof(float));
    float* dw_ref = (float*)malloc(dw_out_n * sizeof(float));
    float* dw_got = (float*)malloc(dw_out_n * sizeof(float));
    if (!dw_w || !dw_ref || !dw_got) {
        free(dw_w); free(dw_ref); free(dw_got);
        rc = 1;
    } else {
        for (size_t i = 0; i < dw_w_n; ++i) dw_w[i] = (float)((int)(i % 9) - 4) * 0.05f;
        if (!lggpu_conv2d_f32(dw_ref, in, dw_w, bias, N, C_in, H, W, C_in, KH, KW, 1, 1, 1, 1, 1, 1, C_in) ||
            !lggpu_conv2d_gpu_f32(dw_got, in, dw_w, bias, N, C_in, H, W, C_in, KH, KW, 1, 1, 1, 1, 1, 1, C_in)) {
            fprintf(stderr, "FAIL conv2d_gpu_f32 depthwise returned false\n");
            rc = 1;
        } else {
            double dcos = cosine_f32(dw_ref, dw_got, dw_out_n);
            float dmax = 0.0f;
            for (size_t i = 0; i < dw_out_n; ++i) {
                float d = fabsf(dw_ref[i] - dw_got[i]);
                if (d > dmax) dmax = d;
            }
            printf("conv2d_gpu_f32 depthwise g=16: cos=%.7f maxabs=%g\n", dcos, dmax);
            if (!(dcos > 0.999999 && dmax < 1e-4f)) rc = 1;
        }
        lggpu_blas_invalidate_range(dw_w, 1);
        free(dw_w); free(dw_ref); free(dw_got);
    }
    lggpu_blas_invalidate_range(w, 1);
    free(in); free(w); free(bias); free(ref); free(got);
    return rc;
}

int main(void) {
    int rc = test_runtime_init_threading();
    if (lggpu_rt_init() != 0) {
        fprintf(stderr, "lggpu_rt_init failed: %s\n", lggpu_rt_last_error());
        return 2;
    }
    lggpu_rt_info info;
    lggpu_rt_get_info(&info);
    printf("lggpu-rt live=%d transport=%d gpu_id=%u kernels=%zu fp=%s\n",
           info.live ? 1 : 0, (int)info.transport, info.gpu_id,
           info.embedded_kernel_count,
           info.embedded_fingerprint ? info.embedded_fingerprint : "none");
    fflush(stdout);

    if (getenv("LGGPU_BENCH")) {
        run_15b_bench();
        return rc;
    }

    rc |= test_env_cache();
    rc |= test_launch_lock_recursion();
    rc |= test_gemm_f32();
    rc |= test_gemm_f32_multi_chunk();
    rc |= test_gemm_i8_raw();
    rc |= test_gemv_i8();
    rc |= test_gemv_i8_batch();
    rc |= test_gemv_i4();
    rc |= test_gemv_q4k();
    rc |= test_gemv_q4k_multi_batch();
    rc |= test_gemv_q6k();
    rc |= test_gemv_q6k_batch();
    rc |= test_gemv_s6k();
    rc |= test_gemv_s8k();
    rc |= test_gemm_w8a8();
    rc |= test_gemm_w8a8_k5120();
    rc |= test_gemm_w8a8_k8960();
    rc |= test_gemm_w8a8_outlier();
    rc |= test_gemm_w4a8_k3584();
    rc |= test_gemm_w8a8_dequant();
    rc |= test_conv2d_gpu_f32();
    printf("OVERALL: %s\n", rc == 0 ? "PASS" : "FAIL");
    return rc;
}
