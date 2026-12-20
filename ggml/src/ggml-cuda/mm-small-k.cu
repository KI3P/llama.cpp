#include "mm-small-k.cuh"
#include "convert.cuh"
#include "common-reduce.cuh"
#include "fusion.cuh"
#include "mmvq.cuh"

#include <type_traits>

// dst[n, m] = sum_k x[m, k] * y[n, k] (+ w[m] * u[n] with rank1) for one column n per thread.
// x: src0, M rows of K elements (row stride s01 elements). y: src1, N columns of K floats (stride s11).
// dst: N columns of M floats (stride sd1). src0 is tiny and stays in cache; y is read exactly once.
template <typename T, int K, bool rank1>
static __global__ void mul_mat_small_k(
        const T * __restrict__ x, const float * __restrict__ y, float * __restrict__ dst,
        const int M, const int64_t N, const int64_t s01, const int64_t s11, const int64_t sd1,
        const float * __restrict__ w, const float * __restrict__ u, const int64_t sw1, const int64_t su1) {
    const int64_t n = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (n >= N) {
        return;
    }

    float yv[K];
#pragma unroll
    for (int k = 0; k < K; ++k) {
        yv[k] = y[n*s11 + k];
    }
    [[maybe_unused]] float un = 0.0f;
    if constexpr (rank1) {
        un = u[n*su1];
    }

    for (int m = 0; m < M; ++m) {
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < K; ++k) {
            acc += ggml_cuda_cast<float>(x[m*s01 + k]) * yv[k];
        }
        if constexpr (rank1) {
            acc = w[m*sw1] * un + acc;
        }
        dst[n*sd1 + m] = acc;
    }
}

template <typename T, bool rank1>
static void launch_mul_mat_small_k(
        const T * x, const float * y, float * dst, const int K, const int M, const int64_t N,
        const int64_t s01, const int64_t s11, const int64_t sd1,
        const float * w, const float * u, const int64_t sw1, const int64_t su1, cudaStream_t stream) {
    constexpr int block_size = 256;
    const dim3 grid((N + block_size - 1) / block_size);
    auto launch = [&](auto k) {
        mul_mat_small_k<T, decltype(k)::value, rank1><<<grid, block_size, 0, stream>>>(x, y, dst, M, N, s01, s11, sd1, w, u, sw1, su1);
    };
    switch (K) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 5: launch(std::integral_constant<int, 5>{}); break;
        case 6: launch(std::integral_constant<int, 6>{}); break;
        case 7: launch(std::integral_constant<int, 7>{}); break;
        case 8: launch(std::integral_constant<int, 8>{}); break;
        default: GGML_ABORT("unsupported K for mul_mat_small_k: %d", K);
    }
    CUDA_CHECK(cudaGetLastError());
}

// sum_k x[m, k] * y[n, k] for every n, then an RMS norm over groups of n_embd consecutive n and a multiply by w.
// One block per group: dst[e, t] = v[e]/sqrt(mean_e(v^2) + eps) * w[e], v[e] = sum_k x[k] * y[e + t*n_embd, k]
template <typename T, int K, int block_size>
static __global__ void __launch_bounds__(block_size) mul_mat_small_k_rms_norm(
        const T * __restrict__ x, const float * __restrict__ y, const float * __restrict__ w, float * __restrict__ dst,
        const int n_embd, const int64_t s11, const int64_t sd1, const float eps) {
    extern __shared__ float v[];
    __shared__ float s_sum[32];

    const int64_t t = blockIdx.x;

    float xv[K];
#pragma unroll
    for (int k = 0; k < K; ++k) {
        xv[k] = ggml_cuda_cast<float>(x[k]);
    }

    // a single row (decode) is latency bound: issue all loads of a pass before the first use
    constexpr int U = 4;
    float sum = 0.0f;
    for (int e0 = 0; e0 < n_embd; e0 += U*block_size) {
        float yv[U][K];
#pragma unroll
        for (int j = 0; j < U; ++j) {
            const int e = e0 + j*block_size + threadIdx.x;
#pragma unroll
            for (int k = 0; k < K; ++k) {
                yv[j][k] = e < n_embd ? y[(e + t*n_embd)*s11 + k] : 0.0f;
            }
        }
#pragma unroll
        for (int j = 0; j < U; ++j) {
            const int e = e0 + j*block_size + threadIdx.x;
            float acc = 0.0f;
#pragma unroll
            for (int k = 0; k < K; ++k) {
                acc += xv[k] * yv[j][k];
            }
            if (e < n_embd) {
                v[e] = acc;
                sum += acc*acc;
            }
        }
    }
    sum = block_reduce<block_reduce_method::SUM, block_size>(sum, s_sum);

    const float scale = rsqrtf(sum/n_embd + eps);
    for (int e = threadIdx.x; e < n_embd; e += block_size) {
        dst[t*sd1 + e] = scale * v[e] * w[e];
    }
}

bool ggml_cuda_should_use_mm_small_k(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    // GGML_CUDA_NO_SMALL_K=1 restores the previous paths (for comparisons)
    static const bool disabled = getenv("GGML_CUDA_NO_SMALL_K") != nullptr;
    if (disabled) {
        return false;
    }
    if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_BF16) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[0] < 1 || src0->ne[0] > MM_SMALL_K_MAX_K || src0->ne[1] > MM_SMALL_K_MAX_M) {
        return false;
    }
    // 2D products only; batched/broadcast cases keep their existing paths
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    // elements along K (and along M in dst) must be contiguous; rows/columns may be strided
    if (src0->nb[0] != ggml_type_size(src0->type) || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if (src0->nb[1] % ggml_type_size(src0->type) != 0 || src1->nb[1] % sizeof(float) != 0 || dst->nb[1] % sizeof(float) != 0) {
        return false;
    }
    // a scaled matmul (weight scale) is left to the paths that apply the scale
    if (ggml_get_src_scale(dst, 0) != NULL) {
        return false;
    }
    return true;
}

void ggml_cuda_mul_mat_small_k(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_should_use_mm_small_k(src0, src1, dst));
    GGML_ASSERT(dst->ne[0] == src0->ne[1] && dst->ne[1] == src1->ne[1] && src0->ne[0] == src1->ne[0]);

    const int     K = (int) src0->ne[0];
    const int     M = (int) src0->ne[1];
    const int64_t N = src1->ne[1];
    if (N == 0 || M == 0) {
        return;
    }

    const int64_t s01 = src0->nb[1] / ggml_type_size(src0->type);
    const int64_t s11 = src1->nb[1] / sizeof(float);
    const int64_t sd1 = dst->nb[1]  / sizeof(float);

    const float * y = (const float *) src1->data;
    float       * d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    switch (src0->type) {
        case GGML_TYPE_F32:
            launch_mul_mat_small_k<std::remove_cv_t<std::remove_pointer_t<decltype((const float *) src0->data)>>, false>((const float *) src0->data, y, d, K, M, N, s01, s11, sd1, nullptr, nullptr, 0, 0, stream);
            break;
        case GGML_TYPE_F16:
            launch_mul_mat_small_k<std::remove_cv_t<std::remove_pointer_t<decltype((const half *) src0->data)>>, false>((const half *) src0->data, y, d, K, M, N, s01, s11, sd1, nullptr, nullptr, 0, 0, stream);
            break;
        case GGML_TYPE_BF16:
            launch_mul_mat_small_k<std::remove_cv_t<std::remove_pointer_t<decltype((const nv_bfloat16 *) src0->data)>>, false>((const nv_bfloat16 *) src0->data, y, d, K, M, N, s01, s11, sd1, nullptr, nullptr, 0, 0, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

template <typename F>
static void mm_small_k_dispatch_type(const ggml_tensor * src0, F && f) {
    switch (src0->type) {
        case GGML_TYPE_F32:  f((const float *)       src0->data); break;
        case GGML_TYPE_F16:  f((const half *)        src0->data); break;
        case GGML_TYPE_BF16: f((const nv_bfloat16 *) src0->data); break;
        default: GGML_ABORT("fatal error");
    }
}

// {MUL_MAT, MUL_MAT, ADD}: the stream update of hyper-connections, dst = A x B + w x u, with w x u a K = 1 product
static int mm_small_k_try_fuse_add(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    if (!ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_ADD }, { i + 2 })) {
        return 0;
    }
    const ggml_tensor * mm0 = cgraph->nodes[i];
    const ggml_tensor * mm1 = cgraph->nodes[i + 1];
    ggml_tensor *       add = cgraph->nodes[i + 2];
    if (!((add->src[0] == mm0 && add->src[1] == mm1) || (add->src[0] == mm1 && add->src[1] == mm0))) {
        return 0;
    }
    if (!ggml_cuda_should_use_mm_small_k(mm0->src[0], mm0->src[1], mm0) || !ggml_cuda_should_use_mm_small_k(mm1->src[0], mm1->src[1], mm1)) {
        return 0;
    }
    // r: the rank-1 product (K = 1, F32 weights), g: the other one
    const bool r0 = mm0->src[0]->ne[0] == 1 && mm0->src[0]->type == GGML_TYPE_F32;
    const bool r1 = mm1->src[0]->ne[0] == 1 && mm1->src[0]->type == GGML_TYPE_F32;
    if (!r0 && !r1) {
        return 0;
    }
    const ggml_tensor * r = r0 ? mm0 : mm1;
    const ggml_tensor * g = r0 ? mm1 : mm0;
    if (!ggml_are_same_shape(r, g) || !ggml_are_same_shape(add, g) || add->type != GGML_TYPE_F32 ||
            add->nb[0] != sizeof(float) || add->nb[1] % sizeof(float) != 0 || add->ne[2] != 1 || add->ne[3] != 1) {
        return 0;
    }

    const int     K   = (int) g->src[0]->ne[0];
    const int     M   = (int) g->src[0]->ne[1];
    const int64_t N   = g->src[1]->ne[1];
    const int64_t s01 = g->src[0]->nb[1] / ggml_type_size(g->src[0]->type);
    const int64_t s11 = g->src[1]->nb[1] / sizeof(float);
    const int64_t sd1 = add->nb[1] / sizeof(float);
    const int64_t sw1 = r->src[0]->nb[1] / sizeof(float);
    const int64_t su1 = r->src[1]->nb[1] / sizeof(float);

    // each thread reads its column of y before it writes the same column of dst
    const ggml_tensor * may_alias = K == M && s11 == sd1 ? g->src[1] : nullptr;
    const int out[] = { i + 2 };
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, out, 1, may_alias)) {
        return 0;
    }
    if (N == 0 || M == 0) {
        return 2;
    }

    const float * y = (const float *) g->src[1]->data;
    const float * w = (const float *) r->src[0]->data;
    const float * u = (const float *) r->src[1]->data;
    float       * d = (float *) add->data;
    mm_small_k_dispatch_type(g->src[0], [&](auto x) {
        launch_mul_mat_small_k<std::remove_cv_t<std::remove_pointer_t<decltype(x)>>, true>(x, y, d, K, M, N, s01, s11, sd1, w, u, sw1, su1, ctx->stream());
    });
    return 2;
}

// {MUL_MAT, RESHAPE, RMS_NORM, MUL}: the read of hyper-connections, an M = 1 product followed by the input norm
static int mm_small_k_try_fuse_rms_norm(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    if (!ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_RMS_NORM, GGML_OP_MUL }, { i + 3 })) {
        return 0;
    }
    if (!ggml_check_edges(cgraph, i, {{1, 0, 0}, {2, 0, 1}})) {
        return 0;
    }
    const ggml_tensor * mm  = cgraph->nodes[i];
    const ggml_tensor * rs  = cgraph->nodes[i + 1];
    const ggml_tensor * rms = cgraph->nodes[i + 2];
    ggml_tensor *       mul = cgraph->nodes[i + 3];
    if (mul->src[0] != rms && mul->src[1] != rms) {
        return 0;
    }
    const ggml_tensor * w = mul->src[0] == rms ? mul->src[1] : mul->src[0];

    if (!ggml_cuda_should_use_mm_small_k(mm->src[0], mm->src[1], mm) || mm->src[0]->ne[1] != 1 || !ggml_is_contiguous(mm)) {
        return 0;
    }
    const int64_t n_embd = rs->ne[0];
    if (rms->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(rs) || rs->ne[2] != 1 || rs->ne[3] != 1 || n_embd > 8192 ||
            w->ne[0] != n_embd || ggml_nrows(w) != 1 || w->nb[0] != sizeof(float) ||
            !ggml_are_same_shape(mul, rs) || mul->nb[0] != sizeof(float) || mul->nb[1] % sizeof(float) != 0) {
        return 0;
    }
    // at mat-vec batch sizes the RMS norm is fused with the q8_1 quantization for the next products instead
    if (rs->ne[1] <= MMVQ_MAX_BATCH_SIZE) {
        return 0;
    }
    const int out[] = { i + 3 };
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, 4, out, 1)) {
        return 0;
    }

    const int     K      = (int) mm->src[0]->ne[0];
    const int64_t n_rows = rs->ne[1];
    const int64_t s11    = mm->src[1]->nb[1] / sizeof(float);
    const int64_t sd1    = mul->nb[1] / sizeof(float);
    const float   eps    = ggml_get_op_params_f32(rms, 0);
    if (n_rows == 0) {
        return 3;
    }

    constexpr int block_size = 1024;
    const size_t smem = n_embd * sizeof(float);
    const float * y  = (const float *) mm->src[1]->data;
    const float * wd = (const float *) w->data;
    float       * d  = (float *) mul->data;
    mm_small_k_dispatch_type(mm->src[0], [&](auto x) {
        using T = std::remove_cv_t<std::remove_pointer_t<decltype(x)>>;
        auto launch = [&](auto k) {
            mul_mat_small_k_rms_norm<T, decltype(k)::value, block_size><<<n_rows, block_size, smem, ctx->stream()>>>(x, y, wd, d, (int) n_embd, s11, sd1, eps);
        };
        switch (K) {
            case 1: launch(std::integral_constant<int, 1>{}); break;
            case 2: launch(std::integral_constant<int, 2>{}); break;
            case 3: launch(std::integral_constant<int, 3>{}); break;
            case 4: launch(std::integral_constant<int, 4>{}); break;
            default: GGML_ABORT("fatal error");
        }
    });
    CUDA_CHECK(cudaGetLastError());
    return 3;
}

int ggml_cuda_try_fuse_mm_small_k(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT) {
        return 0;
    }
    static const bool disabled = getenv("GGML_CUDA_NO_SMALL_K") != nullptr;
    if (disabled) {
        return 0;
    }
    if (int n = mm_small_k_try_fuse_add(ctx, cgraph, i)) {
        return n;
    }
    const ggml_tensor * mm = cgraph->nodes[i];
    if (mm->src[0]->ne[0] <= 4) {
        return mm_small_k_try_fuse_rms_norm(ctx, cgraph, i);
    }
    return 0;
}
