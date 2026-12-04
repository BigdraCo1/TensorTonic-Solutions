import torch
import triton
import triton.language as tl


@triton.jit
def transpose_kernel(
    a_ptr, out_ptr,
    M, N,
    stride_am, stride_an,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_x = tl.program_id(axis=0)
    pid_y = tl.program_id(axis=1)
    offset_x = pid_x * BLOCK_M + tl.arange(0, BLOCK_M)
    offset_y = pid_y * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_x = offset_x < M
    mask_y = offset_y < N
    mask = mask_x[:, None] & mask_y[None, :]
    a_ptrs = a_ptr + (offset_x[:, None] * stride_am + offset_y[None, :] * stride_an)
    a = tl.load(a_ptrs, mask=mask, other=0.0)
    a_t = tl.trans(a)
    mask_st = mask_y[:, None] & mask_x[None, :]
    out_ptrs = out_ptr + (offset_y[:, None] * stride_om + offset_x[None, :] * stride_on)
    tl.store(out_ptrs, a_t, mask=mask_st)


def solve(A: torch.Tensor, out: torch.Tensor) -> None:
    """Launch transpose_kernel: out[j, i] = A[i, j]."""
    M, N = A.shape
    BLOCK_M = 32
    BLOCK_N = 32
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    transpose_kernel[grid](
        A, out,
        M, N,
        A.stride(0), A.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
    )