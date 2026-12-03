#include <cuda_runtime.h>
#include <math.h>

__global__ void rms_norm_kernel(const float* input, const float* gamma, float* output, int M, int N, float eps) {
    __shared__ float row_sq[256];
    __shared__ float rms;
    int t = threadIdx.x;
    int j = blockIdx.x;
    int i = t + blockDim.x * j;
    float sum = 0.0f;
    for (size_t col = t; col < static_cast<size_t>(N); col += blockDim.x) {
        const float x = input[static_cast<size_t>(j) * N + col];
        sum += x * x;
    }
    row_sq[t] = sum;
    __syncthreads();
    
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (t < s && t < N && t + s < N) row_sq[t] += row_sq[t + s];
        __syncthreads();
    }
    float mean_sq = row_sq[0] / N;
    if (t == 0) rms = rsqrtf(mean_sq + eps);
    __syncthreads();
    for (size_t col = t; col < static_cast<size_t>(N); col += blockDim.x) {
        if (j < M) output[j*N + col] = input[j*N + col] * gamma[col] * rms;
        __syncthreads();
    }
}

extern "C" void solve(const float* input, const float* gamma, float* output, int M, int N, float eps) {
    int threads = 256;
    dim3 blocks(M);
    rms_norm_kernel<<<blocks, threads>>>(input, gamma, output, M, N, eps);
    cudaDeviceSynchronize();
}