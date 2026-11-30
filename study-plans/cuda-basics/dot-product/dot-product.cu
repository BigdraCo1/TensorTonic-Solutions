#include <cuda_runtime.h>

__global__ void dot_kernel(const float* A, const float* B, float* result, int N) {
    __shared__ float block_sum[256];
    int t = threadIdx.x;
    int i = t + blockIdx.x * blockDim.x;
    block_sum[t] = (i < N) ? A[i] * B[i] : 0;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (t < stride) block_sum[t] += block_sum[t+stride];
        __syncthreads();
    }
    if (t == 0) atomicAdd(result, block_sum[0]);
}

extern "C" void solve(const float* A, const float* B, float* result, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    cudaMemset(result, 0, sizeof(float));
    dot_kernel<<<blocks, threads>>>(A, B, result, N);
    cudaDeviceSynchronize();
}
