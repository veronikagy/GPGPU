

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <chrono>

#define WARP_SIZE 32
#define WARPS_PER_BLOCK 8   /* в одном CUDA-блоке 8 варпов = 8 элементов C */

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,      \
                    cudaGetErrorString(err));                                  \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

// --- CPU: эталон ---
void matrixMulCPU(const float* A, const float* B, float* C, int N) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < N; k++) {
                sum += A[i * N + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}


__global__ void matrixMulWarp(const float* A, const float* B, float* C, int N) {
    int lane = threadIdx.x;           /* номер потока внутри варпа: 0..31 */
    int warpInBlock = threadIdx.y;    /* номер варпа внутри блока: 0..7 */

    int globalWarpId = blockIdx.x * blockDim.y + warpInBlock;
    int row = globalWarpId / N;
    int col = globalWarpId % N;

    if (row >= N || col >= N)
        return;

    float sum = 0.0f;

    /* каждый поток считает свою часть индексов k */
    for (int k = lane; k < N; k += WARP_SIZE) {
        sum += A[row * N + k] * B[k * N + col];
    }

    /* суммирование partial sum внутри варпа (без shared memory) */
    unsigned mask = 0xffffffffu;
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(mask, sum, offset);
    }

    if (lane == 0)
        C[row * N + col] = sum;
}

void initMatrix(float* M, int N) {
    for (int i = 0; i < N * N; i++)
        M[i] = (float)(i % 17) * 0.01f;
}

float maxDiff(const float* a, const float* b, int count) {
    float m = 0.0f;
    for (int i = 0; i < count; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

int main(int argc, char** argv) {
    int N = 512;
    if (argc > 1)
        N = atoi(argv[1]);

    if (N <= 0) {
        fprintf(stderr, "Размер матрицы должен быть > 0\n");
        return 1;
    }

    size_t bytes = (size_t)N * N * sizeof(float);

    float *h_A = (float*)malloc(bytes);
    float *h_B = (float*)malloc(bytes);
    float *h_C_cpu = (float*)malloc(bytes);
    float *h_C_gpu = (float*)malloc(bytes);

    if (!h_A || !h_B || !h_C_cpu || !h_C_gpu) {
        fprintf(stderr, "Не хватило памяти на CPU\n");
        return 1;
    }

    initMatrix(h_A, N);
    initMatrix(h_B, N);

    // --- CPU ---
    auto t0 = std::chrono::high_resolution_clock::now();
    matrixMulCPU(h_A, h_B, h_C_cpu, N);
    auto t1 = std::chrono::high_resolution_clock::now();
    double cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // --- GPU ---
    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));

    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

    long long numElements = (long long)N * N;
    int numWarps = (int)((numElements + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);

    dim3 block(WARP_SIZE, WARPS_PER_BLOCK);  /* 32 x 8 = 256 потоков */
    dim3 grid(numWarps, 1);

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    matrixMulWarp<<<grid, block>>>(d_A, d_B, d_C, N);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(start));
    matrixMulWarp<<<grid, block>>>(d_A, d_B, d_C, N);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float gpu_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, start, stop));

    CUDA_CHECK(cudaMemcpy(h_C_gpu, d_C, bytes, cudaMemcpyDeviceToHost));

    float diff = maxDiff(h_C_cpu, h_C_gpu, N * N);
    int ok = (diff < 1e-3f);

    printf("========================================\n");
    printf("Лаб. 2: Matrix multiply (warp shuffle)\n");
    printf("========================================\n");
    printf("Размер матрицы:      %d x %d\n", N, N);
    printf("Размер варпа:        %d\n", WARP_SIZE);
    printf("Варпов в блоке:      %d\n", WARPS_PER_BLOCK);
    printf("Всего варпов (N*N):  %lld\n", numElements);
    printf("Grid (блоков):       %d\n", grid.x);
    printf("Block (потоков):     (%d, %d)\n", block.x, block.y);
    printf("----------------------------------------\n");
    printf("Время CPU:           %.3f ms\n", cpu_ms);
    printf("Время GPU:           %.3f ms\n", (double)gpu_ms);
    if (gpu_ms > 0.0f)
        printf("Ускорение (CPU/GPU): %.2f x\n", cpu_ms / (double)gpu_ms);
    printf("Макс. разница:       %.6e\n", diff);
    printf("Результат:           %s\n", ok ? "OK (совпадает с CPU)" : "ОШИБКА");
    printf("========================================\n");

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    free(h_A);
    free(h_B);
    free(h_C_cpu);
    free(h_C_gpu);

    return ok ? 0 : 1;
}
