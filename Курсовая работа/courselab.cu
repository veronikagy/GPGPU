/*
 * Курсовая работа: Flash Attention 2 (CUDA)
 *
 * Реализации:
 *   - CPU: стандартный attention O = softmax(Q K^T) V
 *   - GPU FA-1: один CUDA-блок на строку Q, online-softmax по тайлам (baseline)
 *   - GPU FA-2: online-softmax как FA-1; max по тайлу — warp shuffle (2 варпа)
 *
 * Сборка:
 *   nvcc -O2 -o courselab courselab.cu
 *
 * Запуск:
 *   courselab
 *   courselab 1024 64
 *   courselab 4096 128 20     (N, d, число итераций для усреднения)
 */

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>
#include <chrono>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,      \
                    cudaGetErrorString(err));                                  \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

#define WARP_SIZE 32
#define FA1_TILE 64          /* тайл по ключам для FA-1 */
#define FA2_TILE 64          /* тайл по ключам FA-2 (как FA-1, редукция max через warp shuffle) */
#define MAX_D 128

/* ---------- утилиты ---------- */

static float frand01(int i) {
    unsigned x = (unsigned)i * 1664525u + 1013904223u;
    x ^= x >> 13;
    x *= 1274126177u;
    return (x & 0x00ffffffu) / (float)0x01000000u;
}

static void initMatrices(float* Q, float* K, float* V, int N, int d) {
    for (int i = 0; i < N * d; i++) {
        float v = (frand01(i + 7) - 0.5f) * 2.0f;
        Q[i] = v;
        K[i] = frand01(i + 19) - 0.5f;
        V[i] = frand01(i + 31) - 0.5f;
    }
}

static float maxDiff(const float* a, const float* b, int n) {
    float m = 0.0f;
    for (int i = 0; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

static double timeKernelMs(void (*launch)(void*), void* ctx, int warmup, int iters) {
    cudaEvent_t a, b;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));

    for (int i = 0; i < warmup; i++)
        launch(ctx);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(a));
    for (int i = 0; i < iters; i++)
        launch(ctx);
    CUDA_CHECK(cudaEventRecord(b));
    CUDA_CHECK(cudaEventSynchronize(b));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return (double)ms / (double)iters;
}

/* ---------- CPU reference ---------- */

static void attentionCPU(const float* Q, const float* K, const float* V, float* O, int N, int d) {
    float* S = (float*)malloc((size_t)N * N * sizeof(float));
    float* P = (float*)malloc((size_t)N * N * sizeof(float));
    if (!S || !P) {
        fprintf(stderr, "CPU: не хватило памяти (уменьшите N)\n");
        exit(1);
    }

    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            float s = 0.0f;
            const float* qi = Q + (size_t)i * d;
            const float* kj = K + (size_t)j * d;
            for (int t = 0; t < d; t++) s += qi[t] * kj[t];
            S[(size_t)i * N + j] = s;
        }
    }

    for (int i = 0; i < N; i++) {
        float mx = -FLT_MAX;
        for (int j = 0; j < N; j++)
            mx = fmaxf(mx, S[(size_t)i * N + j]);
        float sum = 0.0f;
        for (int j = 0; j < N; j++) {
            float e = expf(S[(size_t)i * N + j] - mx);
            P[(size_t)i * N + j] = e;
            sum += e;
        }
        float inv = 1.0f / sum;
        for (int j = 0; j < N; j++) P[(size_t)i * N + j] *= inv;
    }

    for (int i = 0; i < N; i++) {
        for (int t = 0; t < d; t++) {
            float acc = 0.0f;
            for (int j = 0; j < N; j++)
                acc += P[(size_t)i * N + j] * V[(size_t)j * d + t];
            O[(size_t)i * d + t] = acc;
        }
    }

    free(S);
    free(P);
}

/* ---------- GPU Flash Attention 1.0 (baseline) ---------- */
/* Один блок = одна строка. Без atomicAdd: вклад тайла суммируется циклом по потокам. */

__global__ void flashAttention1Kernel(const float* Q, const float* K, const float* V,
                                    float* O, int N, int d) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    extern __shared__ float smem[];
    float* sh_q = smem;
    float* sh_acc = smem + d;
    float* sh_w = smem + 2 * d; /* размер FA1_TILE */

    __shared__ float sh_m;
    __shared__ float sh_l;
    __shared__ float sh_scale;

    if (row >= N) return;

    if (tid == 0) {
        sh_m = -FLT_MAX;
        sh_l = 0.0f;
    }
    for (int t = tid; t < d; t += blockDim.x) {
        sh_acc[t] = 0.0f;
        sh_q[t] = Q[(size_t)row * d + t];
    }
    __syncthreads();

    for (int tile = 0; tile < N; tile += FA1_TILE) {
        int j = tile + tid;
        float score = -FLT_MAX;
        if (j < N) {
            const float* kj = K + (size_t)j * d;
            float dot = 0.0f;
            for (int t = 0; t < d; t++) dot += sh_q[t] * kj[t];
            score = dot;
        }
        sh_w[tid] = score;
        __syncthreads();

        for (int off = FA1_TILE / 2; off > 0; off >>= 1) {
            if (tid < off) {
                float a = sh_w[tid];
                float b = sh_w[tid + off];
                sh_w[tid] = (a > b) ? a : b;
            }
            __syncthreads();
        }
        float tileMax = sh_w[0];

        if (tid == 0) {
            float old_m = sh_m;
            float new_m = fmaxf(old_m, tileMax);
            float scale = (sh_l == 0.0f) ? 0.0f : expf(old_m - new_m);
            sh_m = new_m;
            sh_l *= scale;
            sh_scale = scale;
        }
        __syncthreads();

        for (int t = tid; t < d; t += blockDim.x)
            sh_acc[t] *= sh_scale;
        __syncthreads();

        float m = sh_m;
        float w = 0.0f;
        if (j < N) {
            const float* kj = K + (size_t)j * d;
            float dot = 0.0f;
            for (int t = 0; t < d; t++) dot += sh_q[t] * kj[t];
            w = expf(dot - m);
        }
        sh_w[tid] = w;
        __syncthreads();

        if (tid == 0) {
            int cnt = (tile + FA1_TILE < N) ? FA1_TILE : (N - tile);
            for (int i = 0; i < cnt; i++) sh_l += sh_w[i];
        }
        __syncthreads();

        for (int dim = tid; dim < d; dim += blockDim.x) {
            float add = 0.0f;
            int cnt = (tile + FA1_TILE < N) ? FA1_TILE : (N - tile);
            for (int i = 0; i < cnt; i++) {
                int col = tile + i;
                add += sh_w[i] * V[(size_t)col * d + dim];
            }
            sh_acc[dim] += add;
        }
        __syncthreads();
    }

    float invL = 1.0f / sh_l;
    for (int t = tid; t < d; t += blockDim.x)
        O[(size_t)row * d + t] = sh_acc[t] * invL;
}

/* ---------- GPU Flash Attention 2 ---------- */
/* FA-2: один блок = одна строка; max по тайлу через warp shuffle. */

__device__ float warpReduceMax(float v) {
    unsigned mask = 0xffffffffu;
    for (int off = WARP_SIZE / 2; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_down_sync(mask, v, off));
    return v;
}

__device__ float warpReduceSum(float v) {
    unsigned mask = 0xffffffffu;
    for (int off = WARP_SIZE / 2; off > 0; off >>= 1)
        v += __shfl_down_sync(mask, v, off);
    return v;
}

/* FA-2: та же схема online-softmax, что FA-1; max по тайлу — через 2 warp shuffle (split-Q по варпам). */
__device__ float tileMaxWarpShuffle(const float* sh_w, int tid, int cnt) {
    float v = (tid < cnt) ? sh_w[tid] : -FLT_MAX;
    int lane = tid & 31;
    int warpId = tid >> 5;

    v = warpReduceMax(v);
    v = __shfl_sync(0xffffffffu, v, 0);

    __shared__ float warpMax[2];
    if (lane == 0) warpMax[warpId] = v;
    __syncthreads();

    if (tid == 0) warpMax[0] = fmaxf(warpMax[0], warpMax[1]);
    __syncthreads();

    return warpMax[0];
}

__global__ void flashAttention2Kernel(const float* Q, const float* K, const float* V,
                                      float* O, int N, int d) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    extern __shared__ float smem[];
    float* sh_q = smem;
    float* sh_acc = smem + d;
    float* sh_w = smem + 2 * d;

    __shared__ float sh_m;
    __shared__ float sh_l;
    __shared__ float sh_scale;

    if (row >= N) return;

    if (tid == 0) {
        sh_m = -FLT_MAX;
        sh_l = 0.0f;
    }
    for (int t = tid; t < d; t += blockDim.x) {
        sh_acc[t] = 0.0f;
        sh_q[t] = Q[(size_t)row * d + t];
    }
    __syncthreads();

    for (int tile = 0; tile < N; tile += FA2_TILE) {
        int j = tile + tid;
        int cnt = (tile + FA2_TILE < N) ? FA2_TILE : (N - tile);

        float score = -FLT_MAX;
        if (j < N) {
            const float* kj = K + (size_t)j * d;
            float dot = 0.0f;
            for (int t = 0; t < d; t++) dot += sh_q[t] * kj[t];
            score = dot;
        }
        sh_w[tid] = score;
        __syncthreads();

        float tileMax = tileMaxWarpShuffle(sh_w, tid, cnt);

        if (tid == 0) {
            float old_m = sh_m;
            float new_m = fmaxf(old_m, tileMax);
            float scale = (sh_l == 0.0f) ? 0.0f : expf(old_m - new_m);
            sh_m = new_m;
            sh_l *= scale;
            sh_scale = scale;
        }
        __syncthreads();

        for (int t = tid; t < d; t += blockDim.x)
            sh_acc[t] *= sh_scale;
        __syncthreads();

        float m = sh_m;
        float w = 0.0f;
        if (j < N) {
            const float* kj = K + (size_t)j * d;
            float dot = 0.0f;
            for (int t = 0; t < d; t++) dot += sh_q[t] * kj[t];
            w = expf(dot - m);
        }
        sh_w[tid] = w;
        __syncthreads();

        if (tid == 0) {
            for (int i = 0; i < cnt; i++) sh_l += sh_w[i];
        }
        __syncthreads();

        for (int dim = tid; dim < d; dim += blockDim.x) {
            float add = 0.0f;
            for (int i = 0; i < cnt; i++) {
                int col = tile + i;
                add += sh_w[i] * V[(size_t)col * d + dim];
            }
            sh_acc[dim] += add;
        }
        __syncthreads();
    }

    float invL = 1.0f / sh_l;
    for (int t = tid; t < d; t += blockDim.x)
        O[(size_t)row * d + t] = sh_acc[t] * invL;
}

/* ---------- контекст запуска ---------- */

struct LaunchCtx {
    const float *dQ, *dK, *dV;
    float *dO;
    int N, d;
    int which; /* 1 or 2 */
};

static void launchKernel(void* vp) {
    LaunchCtx* c = (LaunchCtx*)vp;
    if (c->which == 1) {
        size_t shmem = (size_t)(2 * c->d + FA1_TILE) * sizeof(float);
        flashAttention1Kernel<<<c->N, FA1_TILE, shmem>>>(c->dQ, c->dK, c->dV, c->dO, c->N, c->d);
    } else {
        size_t shmem = (size_t)(2 * c->d + FA2_TILE) * sizeof(float);
        flashAttention2Kernel<<<c->N, FA2_TILE, shmem>>>(c->dQ, c->dK, c->dV, c->dO, c->N, c->d);
    }
}

/* ---------- main ---------- */

int main(int argc, char** argv) {
    int N = 1024;
    int d = 64;
    int iters = 10;
    if (argc > 1) N = atoi(argv[1]);
    if (argc > 2) d = atoi(argv[2]);
    if (argc > 3) iters = atoi(argv[3]);

    if (N <= 0 || d <= 0 || d > MAX_D) {
        fprintf(stderr, "Использование: %s [N] [d<=128] [iters]\n", argv[0]);
        return 1;
    }

    size_t bytes = (size_t)N * d * sizeof(float);

    float *hQ = (float*)malloc(bytes);
    float *hK = (float*)malloc(bytes);
    float *hV = (float*)malloc(bytes);
    float *hO_cpu = (float*)malloc(bytes);
    float *hO_fa1 = (float*)malloc(bytes);
    float *hO_fa2 = (float*)malloc(bytes);
    if (!hQ || !hK || !hV || !hO_cpu || !hO_fa1 || !hO_fa2) {
        fprintf(stderr, "Нет памяти на host\n");
        return 1;
    }

    initMatrices(hQ, hK, hV, N, d);

    auto t0 = std::chrono::high_resolution_clock::now();
    attentionCPU(hQ, hK, hV, hO_cpu, N, d);
    auto t1 = std::chrono::high_resolution_clock::now();
    double cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    float *dQ, *dK, *dV, *dO;
    CUDA_CHECK(cudaMalloc(&dQ, bytes));
    CUDA_CHECK(cudaMalloc(&dK, bytes));
    CUDA_CHECK(cudaMalloc(&dV, bytes));
    CUDA_CHECK(cudaMalloc(&dO, bytes));
    CUDA_CHECK(cudaMemcpy(dQ, hQ, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dK, hK, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dV, hV, bytes, cudaMemcpyHostToDevice));

    LaunchCtx ctx{dQ, dK, dV, dO, N, d, 1};
    double fa1_ms = timeKernelMs(launchKernel, &ctx, 2, iters);
    CUDA_CHECK(cudaMemcpy(hO_fa1, dO, bytes, cudaMemcpyDeviceToHost));

    ctx.which = 2;
    double fa2_ms = timeKernelMs(launchKernel, &ctx, 2, iters);
    CUDA_CHECK(cudaMemcpy(hO_fa2, dO, bytes, cudaMemcpyDeviceToHost));

    float err1 = maxDiff(hO_cpu, hO_fa1, N * d);
    float err2 = maxDiff(hO_cpu, hO_fa2, N * d);
    int ok1 = err1 < 5e-3f;
    int ok2 = err2 < 5e-3f;

    int dev = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));

    printf("============================================================\n");
    printf("Курсовая: Flash Attention 2 (учебная CUDA-реализация)\n");
    printf("============================================================\n");
    printf("GPU: %s\n", prop.name);
    printf("N = %d, d = %d, усреднение по %d запускам\n", N, d, iters);
    printf("------------------------------------------------------------\n");
    printf("CPU (standard attention):     %8.3f ms\n", cpu_ms);
    printf("GPU Flash Attention 1.0:      %8.3f ms\n", fa1_ms);
    printf("GPU Flash Attention 2.0:      %8.3f ms\n", fa2_ms);
    if (fa1_ms > 0.0)
        printf("Ускорение FA-2 / FA-1:        %8.2f x\n", fa1_ms / fa2_ms);
    if (fa2_ms > 0.0)
        printf("Ускорение FA-2 / CPU:         %8.2f x\n", cpu_ms / fa2_ms);
    printf("------------------------------------------------------------\n");
    printf("Max error FA-1 vs CPU:        %8.3e  %s\n", err1, ok1 ? "OK" : "FAIL");
    printf("Max error FA-2 vs CPU:        %8.3e  %s\n", err2, ok2 ? "OK" : "FAIL");
    printf("============================================================\n");

    cudaFree(dQ);
    cudaFree(dK);
    cudaFree(dV);
    cudaFree(dO);
    free(hQ);
    free(hK);
    free(hV);
    free(hO_cpu);
    free(hO_fa1);
    free(hO_fa2);

    return (ok1 && ok2) ? 0 : 1;
}
