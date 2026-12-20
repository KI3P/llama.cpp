#pragma once

#include "common-context.cuh"

// Matrix multiplication with a tiny inner dimension (K <= MM_SMALL_K_MAX_K) and few rows in src0
// (M <= MM_SMALL_K_MAX_M), e.g. the hyper-connection read/mix/write of NemoChonk, where the residual
// stream holds n_stream = 3 interleaved copies and every mixing step is a [3, M] x [3, N] product with
// N = n_embd * n_tokens. Such products are pure memory traffic; BLAS libraries pick GEMV/GEMM kernels
// that are badly suited to K = 3 (rocBLAS: ~9 ms for N = 1.5M on gfx1151, against ~0.1 ms of traffic).
#define MM_SMALL_K_MAX_K 8
#define MM_SMALL_K_MAX_M 16

bool ggml_cuda_should_use_mm_small_k(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);

void ggml_cuda_mul_mat_small_k(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// fuse the hyper-connection read (with the RMS norm after it) or write (with the rank-1 update) at node i; returns the nodes to skip
int ggml_cuda_try_fuse_mm_small_k(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i);
