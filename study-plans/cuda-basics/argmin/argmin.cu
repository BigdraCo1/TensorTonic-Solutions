#include <cuda_runtime.h>
#include <float.h>

__global__ void argmin_kernel(const float* input, float* block_vals, int* block_idxs, int N) {
    __shared__ float b_val[256];
    __shared__ int b_idx[256];
    int t = threadIdx.x;
    int b = blockIdx.x;
    int i = t + b * blockDim.x;
    b_val[t] = (i < N) ? input[i] : +FLT_MAX;
    b_idx[t] = (i < N) ? i : -1;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (t < s) {
            if (b_val[t + s] <  b_val[t]) {
                b_val[t] = b_val[t + s];
                b_idx[t] = b_idx[t + s];
            }
        }
        __syncthreads();
    }
    if (t == 0) {
        block_vals[b] = b_val[0];
        block_idxs[b] = b_idx[0];
    }
}

__global__ void argmin_finalize_kernel(const float* block_vals, const int* block_idxs, int* result, int num_blocks) {
    __shared__ float cb_val[256];
    __shared__ int cb_idx[256];
    int t = threadIdx.x;
    int i = t + blockIdx.x * blockDim.x;
    
    float best = +FLT_MAX;
    int best_idx = -1;

    for (int b = t; b < num_blocks; b += blockDim.x) {
        float v = block_vals[b];
        int global_idx = block_idxs[b]; // first-stage index is block-local

        if (v < best || (v == best && global_idx < best_idx)) {
            best = v;
            best_idx = global_idx;
        }
    }

    cb_val[t] = best;
    cb_idx[t] = best_idx;
    __syncthreads();
    // cb_val[t] = (i < num_blocks) ? block_vals[i] : +FLT_MAX;
    // cb_idx[t] = (i < num_blocks) ? block_idxs[i] : -1;
    // __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (t < s) {
            if (cb_val[t + s] <  cb_val[t]) {
                cb_val[t] = cb_val[t + s];
                cb_idx[t] = cb_idx[t + s];
            }
        }
        __syncthreads();
    }
    if (t == 0) result[0] = cb_idx[0];
}

extern "C" void solve(const float* input, int* result, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    float* block_vals = nullptr;
    int* block_idxs = nullptr;
    cudaMalloc(&block_vals, blocks * sizeof(float));
    cudaMalloc(&block_idxs, blocks * sizeof(int));

    argmin_kernel<<<blocks, threads>>>(input, block_vals, block_idxs, N);
    argmin_finalize_kernel<<<1, threads>>>(block_vals, block_idxs, result, blocks);
    cudaDeviceSynchronize();

    cudaFree(block_vals);
    cudaFree(block_idxs);
}
