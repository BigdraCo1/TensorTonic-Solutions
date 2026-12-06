#include <cuda_runtime.h>
#include <float.h>

__global__ void init_result(float* result) {
    result[0] = FLT_MAX;
}

__device__ float atomicMinFloat(float* address, float val) {
    unsigned int* address_as_uint = (unsigned int*)address;
    unsigned int old = *address_as_uint;
    unsigned int assumed;

    do {
        assumed = old;
        float new_val = fminf(__uint_as_float(assumed), val);
        old = atomicCAS(address_as_uint, assumed, __float_as_uint(new_val));
    } while (assumed != old);

    return __uint_as_float(old);
}


__global__ void min_kernel(const float* input, float* result, int N) {
    __shared__ float min[256];
    int t = threadIdx.x;
    int i = t + blockIdx.x * blockDim.x;
    min[t] = (i < N) ? input[i] : FLT_MAX;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (t < s) {
            min[t] = fminf(min[t], min[t + s]);
        }
        __syncthreads();
    }
    if (t == 0) atomicMinFloat(result, min[0]);
    
}

extern "C" void solve(const float* input, float* result, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    init_result<<<1, 1>>>(result);
    min_kernel<<<blocks, threads>>>(input, result, N);
    cudaDeviceSynchronize();
}
