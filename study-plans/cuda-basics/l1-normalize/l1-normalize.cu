#include <cuda_runtime.h>
#include <math.h>

__global__ void l1_normalize_kernel(const float* input, float* output, int N) {
    __shared__ float abs_sum[256];
    int t = threadIdx.x;
    int i = t + blockIdx.x * blockDim.x;
    float sum = 0.0f;
    for (int col = t; col < N; col += blockDim.x) {
        sum += fabsf(input[t]);
    }
    abs_sum[t] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (t < s) abs_sum[t] += abs_sum[t + s];
        __syncthreads();
    }
    if (i < N) output[i] = input[i] / abs_sum[0];
}

extern "C" void solve(const float* input, float* output, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    l1_normalize_kernel<<<blocks, threads>>>(input, output, N);
    cudaDeviceSynchronize();
}
