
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

static inline float frand01(int i) {
    // детерминированная случайность без rand()
    // чтобы результаты повторялись
    unsigned x = (unsigned)i * 1664525u + 1013904223u;
    x ^= x >> 13;
    x *= 1274126177u;
    return (x & 0x00ffffffu) / (float)0x01000000u; // [0,1)
}

static void initMatrix(float* M, int rows, int cols) {
    for (int i = 0; i < rows * cols; i++) {
        M[i] = (frand01(i) - 0.5f) * 2.0f; // [-1,1]
    }
}

static float maxDiff(const float* a, const float* b, int count) {
    float m = 0.0f;
    for (int i = 0; i < count; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

// ---------------- CPU: standard attention ----------------
// O = softmax(QK^T) V
// (с численной стабилизацией через вычитание max по строке)
static void attentionCPU(const float* Q, const float* K, const float* V, float* O, int N, int d) {
    float* S = (float*)malloc((size_t)N * N * sizeof(float));
    float* P = (float*)malloc((size_t)N * N * sizeof(float));
    if (!S || !P) {
        fprintf(stderr, "CPU: не хватило памяти под S/P (N слишком большой)\n");
        exit(1);
    }

    // S = Q * K^T
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            const float* qi = Q + (size_t)i * d;
            const float* kj = K + (size_t)j * d;
            for (int t = 0; t < d; t++) sum += qi[t] * kj[t];
            S[(size_t)i * N + j] = sum;
        }
    }

    // P = softmax(S) по строкам
    for (int i = 0; i < N; i++) {
        float rowMax = -FLT_MAX;
        for (int j = 0; j < N; j++) {
            float v = S[(size_t)i * N + j];
            if (v > rowMax) rowMax = v;
        }
        float denom = 0.0f;
        for (int j = 0; j < N; j++) {
            float e = expf(S[(size_t)i * N + j] - rowMax);
            P[(size_t)i * N + j] = e;
            denom += e;
        }
        float inv = 1.0f / denom;
        for (int j = 0; j < N; j++) {
            P[(size_t)i * N + j] *= inv;
        }
    }

    // O = P * V
    for (int i = 0; i < N; i++) {
        for (int t = 0; t < d; t++) {
            float sum = 0.0f;
            for (int j = 0; j < N; j++) {
                sum += P[(size_t)i * N + j] * V[(size_t)j * d + t];
            }
            O[(size_t)i * d + t] = sum;
        }
    }

    free(S);
    free(P);
}

// ---------------- GPU: FlashAttention 1.0 (упрощённо) ----------------
// Один CUDA-блок считает одну строку i результата O[i,:]
// По тайлам ключей/значений. Не создаём S или P целиком.
#ifndef BC
#define BC 128  // тайл по ключам/значениям
#endif

__global__ void flashAttention1(const float* Q, const float* K, const float* V, float* O, int N, int d) {
    int row = blockIdx.x;   // строка i
    int tid = threadIdx.x;  // 0..BC-1

    __shared__ float sh_m;
    __shared__ float sh_l;
    __shared__ float sh_scores[BC];
    extern __shared__ float shmem[];   // sh_acc[d] + sh_q[d]
    float* sh_acc = shmem;            // d
    float* sh_q   = shmem + d;        // d

    // Инициализация (одним блоком для одной строки)
    if (tid == 0) {
        sh_m = -FLT_MAX;
        sh_l = 0.0f;
    }
    for (int t = tid; t < d; t += blockDim.x) {
        sh_acc[t] = 0.0f;
        sh_q[t] = Q[(size_t)row * d + t];
    }
    __syncthreads();

    // Проходим по K,V тайлами по оси j (по ключам)
    for (int tileStart = 0; tileStart < N; tileStart += BC) {
        int j = tileStart + tid;

        // 1) считаем score_j = dot(q_i, k_j) для всех j тайла
        float score = -FLT_MAX;
        if (j < N) {
            const float* kj = K + (size_t)j * d;
            float sum = 0.0f;
            #pragma unroll 1
            for (int t = 0; t < d; t++) sum += sh_q[t] * kj[t];
            score = sum;
        }
        sh_scores[tid] = score;
        __syncthreads();

        // 2) находим max по тайлу (редукция по sh_scores)
        // простой вариант редукции в shared (BC должно быть степенью 2)
        for (int offset = BC / 2; offset > 0; offset >>= 1) {
            if (tid < offset) {
                float a = sh_scores[tid];
                float b = sh_scores[tid + offset];
                sh_scores[tid] = (a > b) ? a : b;
            }
            __syncthreads();
        }
        float tileMax = sh_scores[0];

        // 3) online-softmax: обновление m, rescale (l, acc) если вырос max
        if (tid == 0) {
            float old_m = sh_m;
            float new_m = (old_m > tileMax) ? old_m : tileMax;
            float scale = (sh_l == 0.0f) ? 0.0f : expf(old_m - new_m);
            sh_m = new_m;
            sh_l = sh_l * scale;
            // коэффициент scale применим к acc ниже (все потоки)
            sh_scores[0] = scale; // переиспользуем sh_scores[0] как "scale"
        }
        __syncthreads();
        float scale = sh_scores[0];

        // масштабируем аккумулятор под новый max
        for (int t = tid; t < d; t += blockDim.x) {
            sh_acc[t] *= scale;
        }
        __syncthreads();

        // 4) добавляем вклад текущего тайла: l += exp(score-new_m), acc += exp(score-new_m) * V_j
        float w = 0.0f;
        float m = sh_m;
        if (j < N) {
            // важно: score храним в регистре, но max уже использовали;
            // пересчитаем score ещё раз (чтобы не хранить отдельный массив оценок)
            const float* kj = K + (size_t)j * d;
            float sum = 0.0f;
            #pragma unroll 1
            for (int t = 0; t < d; t++) sum += sh_q[t] * kj[t];
            w = expf(sum - m);
        }

        // l (скаляр) — атомиком
        if (w != 0.0f) atomicAdd(&sh_l, w);

        // acc (вектор) — тоже атомиками по shared
        if (w != 0.0f) {
            const float* vj = V + (size_t)j * d;
            for (int t = 0; t < d; t++) {
                atomicAdd(&sh_acc[t], w * vj[t]);
            }
        }
        __syncthreads();
    }

    // 5) Нормализация: O = acc / l
    float inv_l = 1.0f / sh_l;
    for (int t = tid; t < d; t += blockDim.x) {
        O[(size_t)row * d + t] = sh_acc[t] * inv_l;
    }
}

int main(int argc, char** argv) {
    int N = 256;
    int d = 64;
    if (argc > 1) N = atoi(argv[1]);
    if (argc > 2) d = atoi(argv[2]);

    if (N <= 0 || d <= 0) {
        fprintf(stderr, "Использование: %s [N] [d]\n", argv[0]);
        return 1;
    }
    if (BC > 1024) {
        fprintf(stderr, "BC слишком большой\n");
        return 1;
    }

    size_t bytesQD = (size_t)N * d * sizeof(float);
    size_t bytesO  = bytesQD;

    float *h_Q = (float*)malloc(bytesQD);
    float *h_K = (float*)malloc(bytesQD);
    float *h_V = (float*)malloc(bytesQD);
    float *h_O_cpu = (float*)malloc(bytesO);
    float *h_O_gpu = (float*)malloc(bytesO);

    if (!h_Q || !h_K || !h_V || !h_O_cpu || !h_O_gpu) {
        fprintf(stderr, "Не хватило памяти на CPU\n");
        return 1;
    }

    initMatrix(h_Q, N, d);
    initMatrix(h_K, N, d);
    initMatrix(h_V, N, d);

    // --- CPU reference ---
    auto cpu0 = std::chrono::high_resolution_clock::now();
    attentionCPU(h_Q, h_K, h_V, h_O_cpu, N, d);
    auto cpu1 = std::chrono::high_resolution_clock::now();
    double cpu_ms = std::chrono::duration<double, std::milli>(cpu1 - cpu0).count();

    // --- GPU FlashAttention 1.0 ---
    float *d_Q, *d_K, *d_V, *d_O;
    CUDA_CHECK(cudaMalloc(&d_Q, bytesQD));
    CUDA_CHECK(cudaMalloc(&d_K, bytesQD));
    CUDA_CHECK(cudaMalloc(&d_V, bytesQD));
    CUDA_CHECK(cudaMalloc(&d_O, bytesO));

    CUDA_CHECK(cudaMemcpy(d_Q, h_Q, bytesQD, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_K, h_K, bytesQD, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_V, h_V, bytesQD, cudaMemcpyHostToDevice));

    dim3 block(BC, 1, 1);
    dim3 grid(N, 1, 1); // блок на строку

    size_t shmemBytes = (size_t)(2 * d) * sizeof(float); // sh_acc[d] + sh_q[d]

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // прогрев
    flashAttention1<<<grid, block, shmemBytes>>>(d_Q, d_K, d_V, d_O, N, d);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(start));
    flashAttention1<<<grid, block, shmemBytes>>>(d_Q, d_K, d_V, d_O, N, d);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float gpu_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, start, stop));

    CUDA_CHECK(cudaMemcpy(h_O_gpu, d_O, bytesO, cudaMemcpyDeviceToHost));

    float diff = maxDiff(h_O_cpu, h_O_gpu, N * d);
    int ok = (diff < 5e-3f); // для float + exp допускаем чуть больше

    printf("========================================\n");
    printf("Лаб. 3: FlashAttention 1.0 (CUDA)\n");
    printf("========================================\n");
    printf("Размерности: N=%d, d=%d\n", N, d);
    printf("Тайл по ключам BC:  %d\n", BC);
    printf("Grid (blocks):      %d (по строкам Q)\n", grid.x);
    printf("Block (threads):    %d\n", block.x);
    printf("Shared bytes:       %zu\n", shmemBytes);
    printf("----------------------------------------\n");
    printf("Время CPU (standard attention): %.3f ms\n", cpu_ms);
    printf("Время GPU (FlashAttention 1.0): %.3f ms\n", (double)gpu_ms);
    if (gpu_ms > 0.0f)
        printf("Ускорение (CPU/GPU): %.2f x\n", cpu_ms / (double)gpu_ms);
    printf("Макс. разница O:     %.6e\n", diff);
    printf("Результат:           %s\n", ok ? "OK (совпадает с CPU)" : "ОШИБКА");
    printf("========================================\n");

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_Q);
    cudaFree(d_K);
    cudaFree(d_V);
    cudaFree(d_O);

    free(h_Q);
    free(h_K);
    free(h_V);
    free(h_O_cpu);
    free(h_O_gpu);

    return ok ? 0 : 1;
}

