#include <cuda_runtime.h>
#include <float.h>

__device__ float cross_max(float* result, float val) {
    int* result_as_i = (int*)result;
    int old = *result_as_i, assumed;
    do {
        assumed = old;
        if (__int_as_float(assumed) >= val) break;
        old = atomicCAS(result_as_i, assumed, __float_as_int(val));
    } while (assumed != old);
    return __int_as_float(old);
}

__global__ void max_kernel(const float* input, float* result, int N) {
    __shared__ float max_val[256];
    int t = threadIdx.x;
    int i = t + blockDim.x * blockIdx.x;
    max_val[t] = (i < N) ? input[i] : -FLT_MAX;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (t < s) max_val[t] = fmaxf(max_val[t], max_val[t+s]);
        __syncthreads();
    }
    if (t == 0) cross_max(result, max_val[0]);
}

extern "C" void solve(const float* input, float* result, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    float neg_inf = -FLT_MAX;
    cudaMemcpy(result, &neg_inf, sizeof(float), cudaMemcpyHostToDevice);
    max_kernel<<<blocks, threads>>>(input, result, N);
    cudaDeviceSynchronize();
}
