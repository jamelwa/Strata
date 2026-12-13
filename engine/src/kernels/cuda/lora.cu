// src/kernels/cuda/lora.cu - see include/strata/kernels/lora.hpp.
//
// Two paths for y += B (A x), both reading the request flag on the device:
//   * small (n <= SMALL_N tokens per launch, the decode and verify windows): h = A x, then y += B h, two kernels
//     through the layer's own h (plus a fused pair path for QSA K+V sharing x).  Vectorized float4/half4 loads when
//     aligned; optional FP16 weight storage (STRATA_LORA_FP16, default 1 on HIP) halves decode/verify LoRA bandwidth.
//   * prompt (n > 4*SMALL_N, eager): cuBLAS/hipBLAS FP16 Tensor-Core GEMM for lora_apply_f16 (STRATA_LORA_BLAS,
//     default 1) and cublasSgemm for lora_apply, with tiled fp32 GEMM fallback.
#include "strata/kernels/lora.hpp"

#include "strata/kernels/f16_bits.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>

namespace strata::kernels {
namespace {

constexpr int SMALL_N = 8;          // tokens per launch pair of the small path
constexpr int DOWN_THREADS = 256;   // A x: one block per row of A
constexpr int DOWN_WARPS = DOWN_THREADS / 32;
constexpr int UP_THREADS = 128;     // B h: one output per thread
constexpr int TILE = 64, TK = 16, TILE_THREADS = 256;
constexpr int kMaxSplits = 32, kSplitBlocks = 512;   // the tiled A x fallback: K split until about this many blocks

bool env_flag_default(const char* name, bool def) {
    const char* v = std::getenv(name);
    if (!v || !*v) return def;
    return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "off") == 0);
}
bool lora_blas_enabled() {
    static const bool on = env_flag_default("STRATA_LORA_BLAS", true);
    return on;
}
bool lora_fp16_weights_enabled() {
    static const bool on = env_flag_default("STRATA_LORA_FP16", false);
    return on;
}

Lora g_lora;
bool g_on_host = false;
constexpr int kDevices = 64;
// a: rank x n_in, bt: rank x n_out (B transposed), h: the small path's A x (SMALL_N x rank).
struct LayerDev {
    float* a = nullptr;
    float* bt = nullptr;
    uint16_t* a_f16 = nullptr;
    uint16_t* bt_f16 = nullptr;
    float* h = nullptr;
};
struct Scratch {
    float* h = nullptr;
    int64_t tokens = 0;         // tiled fallback scratch: (kMaxSplits+1) * tokens * rank_max
    uint16_t* h16 = nullptr;
    int64_t tokens16 = 0;       // BLAS FP16 prompt scratch: tokens16 * rank_max
    float* h32 = nullptr;
    int64_t tokens32 = 0;       // BLAS FP32 prompt scratch: tokens32 * rank_max
};
struct DevTables {
    std::vector<LayerDev> layers;
    int* on = nullptr;
    cublasHandle_t blas = nullptr;
    std::map<cudaStream_t, Scratch> scratch;   // per stream; guarded by g_scratch_mu
    bool ready() const { return on != nullptr; }
};
DevTables g_dev[kDevices];
std::mutex g_blas_mu[kDevices];
struct LayerHost {
    int64_t rank = 0, n_in = 0, n_out = 0;
    std::vector<float> a, bt;
    std::vector<uint16_t> a_f16, bt_f16;
};
std::vector<LayerHost> g_host;
std::mutex g_scratch_mu;

int cur_device() {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= kDevices) d = 0;
    return d;
}
void free_tables(DevTables& t) {
    for (LayerDev& l : t.layers) {
        cudaFree(l.a);
        cudaFree(l.bt);
        cudaFree(l.a_f16);
        cudaFree(l.bt_f16);
        cudaFree(l.h);
    }
    cudaFree(t.on);
    if (t.blas) cublasDestroy(t.blas);
    for (auto& [stream, sc] : t.scratch) {
        cudaFree(sc.h);
        cudaFree(sc.h16);
        cudaFree(sc.h32);
    }
    t = DevTables{};
}
bool upload_here(std::string& err) {
    DevTables& t = g_dev[cur_device()];
    if (t.ready()) return true;
    const int flag = g_on_host ? 1 : 0;
    t.layers.assign(g_host.size(), LayerDev{});
    bool ok = cudaMalloc(&t.on, sizeof(int)) == cudaSuccess &&
              cudaMemcpy(t.on, &flag, sizeof(int), cudaMemcpyHostToDevice) == cudaSuccess;
    for (size_t l = 0; ok && l < g_host.size(); ++l) {
        const LayerHost& h = g_host[l];
        if (h.rank == 0) continue;
        LayerDev& d = t.layers[l];
        ok = cudaMalloc(&d.a, h.a.size() * sizeof(float)) == cudaSuccess &&
             cudaMalloc(&d.bt, h.bt.size() * sizeof(float)) == cudaSuccess &&
             cudaMalloc(&d.a_f16, h.a_f16.size() * sizeof(uint16_t)) == cudaSuccess &&
             cudaMalloc(&d.bt_f16, h.bt_f16.size() * sizeof(uint16_t)) == cudaSuccess &&
             cudaMalloc(&d.h, (size_t) SMALL_N * h.rank * sizeof(float)) == cudaSuccess &&
             cudaMemcpy(d.a, h.a.data(), h.a.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(d.bt, h.bt.data(), h.bt.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(d.a_f16, h.a_f16.data(), h.a_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(d.bt_f16, h.bt_f16.data(), h.bt_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess;
    }
    if (ok && cublasCreate(&t.blas) != CUBLAS_STATUS_SUCCESS) {
        t.blas = nullptr;   // graceful fallback to tiled kernel
    }
    if (!ok) {
        err = "lora: device allocation failed";
        free_tables(t);
        return false;
    }
    return true;
}

__device__ __forceinline__ float load_val(const float* p, int64_t i) { return __ldg(p + i); }
__device__ __forceinline__ float load_val(const uint16_t* p, int64_t i) { return f32_from_f16(__ldg(p + i)); }

__device__ __forceinline__ float4 load_val4(const float* p, int64_t i) {
    return *reinterpret_cast<const float4*>(p + i);
}
__device__ __forceinline__ float4 load_val4(const uint16_t* p, int64_t i) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p + i);
    return make_float4(f32_from_f16((uint16_t) (raw.x & 0xffffu)), f32_from_f16((uint16_t) (raw.x >> 16)),
                       f32_from_f16((uint16_t) (raw.y & 0xffffu)), f32_from_f16((uint16_t) (raw.y >> 16)));
}

// The small path (decode, verify, short eager calls), two kernels per SMALL_N tokens, deterministic (fixed
// summation order, no atomics) and capturable (no host sync, the per-layer h allocated at upload):
//   down: h[t, r] = sum_k a[r, k] x[t, k]    one block per row r of A (A read once, x from L2)
//   up:   y[t, o] += sum_r bt[r, o] h[t, r]  one thread per output o (bt coalesced across the warp)
template <typename XT, typename WT, int NT>
__global__ void __launch_bounds__(DOWN_THREADS) lora_down_kernel(const WT* __restrict__ a, const XT* __restrict__ x,
                                                                 int64_t ldx, float* __restrict__ h, int rank, int n_in,
                                                                 const int* __restrict__ on) {
    if (*on == 0) return;
    __shared__ float red[NT][DOWN_WARPS];
    const int r = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const WT* ar = a + (int64_t) r * n_in;
    float p[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) p[t] = 0.0f;
    if ((n_in & 3) == 0 && (ldx & 3) == 0) {
        const int n4 = n_in >> 2;
#pragma unroll 2
        for (int k4 = threadIdx.x; k4 < n4; k4 += DOWN_THREADS) {
            const int k = k4 << 2;
            const float4 av = load_val4(ar, k);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float4 xv = load_val4(x, (int64_t) t * ldx + k);
                p[t] = fmaf(av.x, xv.x, fmaf(av.y, xv.y, fmaf(av.z, xv.z, fmaf(av.w, xv.w, p[t]))));
            }
        }
    } else {
#pragma unroll 4
        for (int k = threadIdx.x; k < n_in; k += DOWN_THREADS) {
            const float av = load_val(ar, k);
#pragma unroll
            for (int t = 0; t < NT; ++t) p[t] = fmaf(av, load_val(x, (int64_t) t * ldx + k), p[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v = p[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) red[t][warp] = v;
    }
    __syncthreads();
    if (threadIdx.x < NT) {
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < DOWN_WARPS; ++w) v += red[threadIdx.x][w];
        h[threadIdx.x * rank + r] = v;
    }
}

template <typename WT, int NT>
__global__ void __launch_bounds__(UP_THREADS) lora_up_kernel(const WT* __restrict__ bt, const float* __restrict__ h,
                                                             float* __restrict__ y, int64_t ldy, int rank, int n_out,
                                                             const int* __restrict__ on) {
    if (*on == 0) return;
    extern __shared__ float hs[];   // NT x rank
    for (int i = threadIdx.x; i < NT * rank; i += UP_THREADS) hs[i] = h[i];
    __syncthreads();
    const int o = blockIdx.x * UP_THREADS + threadIdx.x;
    if (o >= n_out) return;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
#pragma unroll 8
    for (int r = 0; r < rank; ++r) {
        const float bv = load_val(bt, (int64_t) r * n_out + o);
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = fmaf(bv, hs[t * rank + r], acc[t]);
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) y[(int64_t) t * ldy + o] += acc[t];
}

// Fused pair small path (e.g. QSA K and V sharing x): 1 down launch + 1 up launch instead of 4 launches.
template <typename WT, int NT>
__global__ void __launch_bounds__(DOWN_THREADS) lora_down_pair_kernel(const WT* __restrict__ a0, float* __restrict__ h0,
                                                                      int rank0, const WT* __restrict__ a1,
                                                                      float* __restrict__ h1, int rank1,
                                                                      const float* __restrict__ x, int64_t ldx, int n_in,
                                                                      const int* __restrict__ on) {
    if (*on == 0) return;
    __shared__ float red[NT][DOWN_WARPS];
    const bool second = (int) blockIdx.x >= rank0;
    const int r = second ? ((int) blockIdx.x - rank0) : (int) blockIdx.x;
    const int rank = second ? rank1 : rank0;
    const WT* ar = (second ? a1 : a0) + (int64_t) r * n_in;
    float* h = second ? h1 : h0;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float p[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) p[t] = 0.0f;
    if ((n_in & 3) == 0 && (ldx & 3) == 0) {
        const int n4 = n_in >> 2;
#pragma unroll 2
        for (int k4 = threadIdx.x; k4 < n4; k4 += DOWN_THREADS) {
            const int k = k4 << 2;
            const float4 av = load_val4(ar, k);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float4 xv = load_val4(x, (int64_t) t * ldx + k);
                p[t] = fmaf(av.x, xv.x, fmaf(av.y, xv.y, fmaf(av.z, xv.z, fmaf(av.w, xv.w, p[t]))));
            }
        }
    } else {
#pragma unroll 4
        for (int k = threadIdx.x; k < n_in; k += DOWN_THREADS) {
            const float av = load_val(ar, k);
#pragma unroll
            for (int t = 0; t < NT; ++t) p[t] = fmaf(av, load_val(x, (int64_t) t * ldx + k), p[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v = p[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) red[t][warp] = v;
    }
    __syncthreads();
    if (threadIdx.x < NT) {
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < DOWN_WARPS; ++w) v += red[threadIdx.x][w];
        h[threadIdx.x * rank + r] = v;
    }
}

template <typename WT, int NT>
__global__ void __launch_bounds__(UP_THREADS) lora_up_pair_kernel(const WT* __restrict__ bt0, const float* __restrict__ h0,
                                                                  float* __restrict__ y0, int64_t ldy0, int rank0,
                                                                  int n_out0, int blocks0, const WT* __restrict__ bt1,
                                                                  const float* __restrict__ h1, float* __restrict__ y1,
                                                                  int64_t ldy1, int rank1, int n_out1,
                                                                  const int* __restrict__ on) {
    if (*on == 0) return;
    extern __shared__ float hs[];
    const bool second = (int) blockIdx.x >= blocks0;
    const int blk = second ? ((int) blockIdx.x - blocks0) : (int) blockIdx.x;
    const int rank = second ? rank1 : rank0;
    const int n_out = second ? n_out1 : n_out0;
    const WT* bt = second ? bt1 : bt0;
    const float* h = second ? h1 : h0;
    float* y = second ? y1 : y0;
    const int64_t ldy = second ? ldy1 : ldy0;
    for (int i = threadIdx.x; i < NT * rank; i += UP_THREADS) hs[i] = h[i];
    __syncthreads();
    const int o = blk * UP_THREADS + threadIdx.x;
    if (o >= n_out) return;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
#pragma unroll 8
    for (int r = 0; r < rank; ++r) {
        const float bv = load_val(bt, (int64_t) r * n_out + o);
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = fmaf(bv, hs[t * rank + r], acc[t]);
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) y[(int64_t) t * ldy + o] += acc[t];
}

// The up kernel when B fits in registers (rank <= PDL_RANK) and the device has programmatic dependent launch:
// CUDA only: HIP has no PDL, and its compiler has no __ldcg.
#if !defined(__HIPCC__)
constexpr bool kPdl = true;
constexpr int PDL_RANK = 64;
template <typename WT, int NT>
__global__ void __launch_bounds__(UP_THREADS) lora_up_pdl_kernel(const WT* __restrict__ bt, const float* h,
                                                                 float* __restrict__ y, int64_t ldy, int rank, int n_out,
                                                                 const int* __restrict__ on) {
    if (*on == 0) return;
    extern __shared__ float hs[];   // NT x rank
    const int o = blockIdx.x * UP_THREADS + threadIdx.x;
    float bv[PDL_RANK];
#pragma unroll
    for (int r = 0; r < PDL_RANK; ++r) bv[r] = (r < rank && o < n_out) ? load_val(bt, (int64_t) r * n_out + o) : 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();   // h written and visible; before sm_90 the launch is an ordinary one
#endif
    for (int i = threadIdx.x; i < NT * rank; i += UP_THREADS) hs[i] = __ldcg(h + i);
    __syncthreads();
    if (o >= n_out) return;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
#pragma unroll
    for (int r = 0; r < PDL_RANK; ++r) {
        if (r < rank) {
#pragma unroll
            for (int t = 0; t < NT; ++t) acc[t] = fmaf(bv[r], hs[t * rank + r], acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) y[(int64_t) t * ldy + o] += acc[t];
}
#endif   // !__HIPCC__

template <typename XT, typename WT, int NT>
void launch_small(const WT* a, const WT* bt, float* h, const XT* x, int64_t ldx, float* y, int64_t ldy, int rank,
                  int n_in, int n_out, const int* on, cudaStream_t s) {
    lora_down_kernel<XT, WT, NT><<<(unsigned) rank, DOWN_THREADS, 0, s>>>(a, x, ldx, h, rank, n_in, on);
    const unsigned up_blocks = (unsigned) ((n_out + UP_THREADS - 1) / UP_THREADS);
    const size_t up_smem = (size_t) NT * rank * sizeof(float);
#if !defined(__HIPCC__)
    if (kPdl && rank <= PDL_RANK) {
        cudaLaunchAttribute attr[1] = {};
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(up_blocks);
        cfg.blockDim = dim3(UP_THREADS);
        cfg.dynamicSmemBytes = up_smem;
        cfg.stream = s;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        cudaLaunchKernelEx(&cfg, lora_up_pdl_kernel<WT, NT>, bt, (const float*) h, y, ldy, rank, n_out, on);
        return;
    }
#endif
    lora_up_kernel<WT, NT><<<up_blocks, UP_THREADS, up_smem, s>>>(bt, h, y, ldy, rank, n_out, on);
}

template <typename WT, int NT>
void launch_small_pair(const WT* a0, const WT* bt0, float* h0, int rank0, int n_out0, float* y0, int64_t ldy0,
                       const WT* a1, const WT* bt1, float* h1, int rank1, int n_out1, float* y1, int64_t ldy1,
                       const float* x, int64_t ldx, int n_in, const int* on, cudaStream_t s) {
    lora_down_pair_kernel<WT, NT><<<(unsigned) (rank0 + rank1), DOWN_THREADS, 0, s>>>(a0, h0, rank0, a1, h1, rank1, x,
                                                                                      ldx, n_in, on);
    const int blocks0 = (n_out0 + UP_THREADS - 1) / UP_THREADS;
    const int blocks1 = (n_out1 + UP_THREADS - 1) / UP_THREADS;
    const size_t up_smem = (size_t) NT * std::max(rank0, rank1) * sizeof(float);
    lora_up_pair_kernel<WT, NT><<<(unsigned) (blocks0 + blocks1), UP_THREADS, up_smem, s>>>(
        bt0, h0, y0, ldy0, rank0, n_out0, blocks0, bt1, h1, y1, ldy1, rank1, n_out1, on);
}

// C[T, N] (=, or += with `add`) X[T, K] . W, W given as [N, K] (w_nk) or [K, N] row-major, all fp32 but X.
template <typename XT, bool W_NK>
__global__ void __launch_bounds__(TILE_THREADS) lora_tiled_kernel(const XT* __restrict__ X, int64_t ldx,
                                                                  const float* __restrict__ W, int64_t ldw,
                                                                  float* __restrict__ C, int64_t ldc, int T, int N, int K,
                                                                  int kc, int64_t split_stride, int add,
                                                                  const int* __restrict__ on) {
    if (*on == 0) return;
    const int kb = blockIdx.z * kc, ke = min(K, kb + kc);
    C += blockIdx.z * split_stride;
    __shared__ float xs[TK][TILE + 1];
    __shared__ float ws[TK][TILE + 1];
    const int t0 = blockIdx.y * TILE, n0 = blockIdx.x * TILE;
    const int tx = threadIdx.x % 16, ty = threadIdx.x / 16;   // outputs (t0 + ty + 16 i, n0 + tx + 16 j)
    float acc[4][4] = {};
    for (int k0 = kb; k0 < ke; k0 += TK) {
        for (int i = threadIdx.x; i < TILE * TK; i += TILE_THREADS) {
            const int row = i / TK, kk = i % TK, k = k0 + kk;
            const int t = t0 + row, nn = n0 + row;
            xs[kk][row] = t < T && k < ke ? load_val(X, (int64_t) t * ldx + k) : 0.0f;
            if (W_NK) ws[kk][row] = nn < N && k < ke ? __ldg(W + (int64_t) nn * ldw + k) : 0.0f;
        }
        if (!W_NK)
            for (int i = threadIdx.x; i < TILE * TK; i += TILE_THREADS) {
                const int kk = i / TILE, col = i % TILE, k = k0 + kk, nn = n0 + col;
                ws[kk][col] = nn < N && k < ke ? __ldg(W + (int64_t) k * ldw + nn) : 0.0f;
            }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < TK; ++kk) {
            float xv[4], wv[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) { xv[i] = xs[kk][ty + 16 * i]; wv[i] = ws[kk][tx + 16 * i]; }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(xv[i], wv[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int t = t0 + ty + 16 * i;
        if (t >= T) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int nn = n0 + tx + 16 * j;
            if (nn >= N) continue;
            float* c = C + (int64_t) t * ldc + nn;
            *c = add ? *c + acc[i][j] : acc[i][j];
        }
    }
}

// out[i] = sum_z part[z * count + i], z in order
__global__ void lora_sum_kernel(const float* __restrict__ part, int splits, int64_t count, float* __restrict__ out,
                                const int* __restrict__ on) {
    if (*on == 0) return;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float v = 0.0f;
    for (int z = 0; z < splits; ++z) v += part[z * count + i];
    out[i] = v;
}

bool capturing(cudaStream_t s) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(s, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone;
}

bool try_blas_prompt(int dev, DevTables& t, const LayerHost& h, const LayerDev& d, const uint16_t* x, int64_t ldx,
                     int64_t n, float* y, int64_t ldy, cudaStream_t s) {
    if (!t.blas || !lora_blas_enabled() || n < 1024) return false;
    uint16_t* h16 = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_scratch_mu);
        Scratch& sc = t.scratch[s];
        if (sc.tokens16 < n) {
            cudaStreamSynchronize(s);
            cudaFree(sc.h16);
            sc.h16 = nullptr;
            sc.tokens16 = 0;
            if (cudaMalloc(&sc.h16, (size_t) n * g_lora.rank_max * sizeof(uint16_t)) != cudaSuccess) return false;
            sc.tokens16 = n;
        }
        h16 = sc.h16;
    }
    const float one = 1.0f, zero = 0.0f;
    std::lock_guard<std::mutex> blas_lock(g_blas_mu[dev]);
    if (cublasSetStream(t.blas, s) != CUBLAS_STATUS_SUCCESS) return false;
    const cublasStatus_t s1 = cublasGemmEx(t.blas, CUBLAS_OP_T, CUBLAS_OP_N, (int) h.rank, (int) n, (int) h.n_in, &one,
                                           d.a_f16, CUDA_R_16F, (int) h.n_in, x, CUDA_R_16F, (int) ldx, &zero, h16,
                                           CUDA_R_16F, (int) h.rank, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (s1 != CUBLAS_STATUS_SUCCESS) return false;
    const cublasStatus_t s2 = cublasGemmEx(t.blas, CUBLAS_OP_N, CUBLAS_OP_N, (int) h.n_out, (int) n, (int) h.rank, &one,
                                           d.bt_f16, CUDA_R_16F, (int) h.n_out, h16, CUDA_R_16F, (int) h.rank, &one, y,
                                           CUDA_R_32F, (int) ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    return s2 == CUBLAS_STATUS_SUCCESS;
}

bool try_blas_prompt(int dev, DevTables& t, const LayerHost& h, const LayerDev& d, const float* x, int64_t ldx,
                     int64_t n, float* y, int64_t ldy, cudaStream_t s) {
    if (!t.blas || !lora_blas_enabled() || n < 1024) return false;
    float* h32 = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_scratch_mu);
        Scratch& sc = t.scratch[s];
        if (sc.tokens32 < n) {
            cudaStreamSynchronize(s);
            cudaFree(sc.h32);
            sc.h32 = nullptr;
            sc.tokens32 = 0;
            if (cudaMalloc(&sc.h32, (size_t) n * g_lora.rank_max * sizeof(float)) != cudaSuccess) return false;
            sc.tokens32 = n;
        }
        h32 = sc.h32;
    }
    const float one = 1.0f, zero = 0.0f;
    std::lock_guard<std::mutex> blas_lock(g_blas_mu[dev]);
    if (cublasSetStream(t.blas, s) != CUBLAS_STATUS_SUCCESS) return false;
    const cublasStatus_t s1 = cublasSgemm(t.blas, CUBLAS_OP_T, CUBLAS_OP_N, (int) h.rank, (int) n, (int) h.n_in, &one,
                                          d.a, (int) h.n_in, x, (int) ldx, &zero, h32, (int) h.rank);
    if (s1 != CUBLAS_STATUS_SUCCESS) return false;
    const cublasStatus_t s2 = cublasSgemm(t.blas, CUBLAS_OP_N, CUBLAS_OP_N, (int) h.n_out, (int) n, (int) h.rank, &one,
                                          d.bt, (int) h.n_out, h32, (int) h.rank, &one, y, (int) ldy);
    return s2 == CUBLAS_STATUS_SUCCESS;
}

template <typename XT, typename WT>
void dispatch_small(const WT* a, const WT* bt, float* h, const XT* x, int64_t ldx, int64_t n, float* y, int64_t ldy,
                    int R, int I, int O, const int* on, cudaStream_t s) {
    for (int64_t t0 = 0; t0 < n; t0 += SMALL_N) {
        const int nb = (int) std::min<int64_t>(SMALL_N, n - t0);
        const XT* xt = x + t0 * ldx;
        float* yt = y + t0 * ldy;
        switch (nb) {
        case 1: launch_small<XT, WT, 1>(a, bt, h, xt, ldx, yt, ldy, R, I, O, on, s); break;
        case 2: launch_small<XT, WT, 2>(a, bt, h, xt, ldx, yt, ldy, R, I, O, on, s); break;
        case 3: launch_small<XT, WT, 3>(a, bt, h, xt, ldx, yt, ldy, R, I, O, on, s); break;
        case 4: launch_small<XT, WT, 4>(a, bt, h, xt, ldx, yt, ldy, R, I, O, on, s); break;
        case 5: launch_small<XT, WT, 5>(a, bt, h, xt, ldx, yt, ldy, R, I, O, on, s); break;
        case 6: launch_small<XT, WT, 6>(a, bt, h, xt, ldx, yt, ldy, R, I, O, on, s); break;
        case 7: launch_small<XT, WT, 7>(a, bt, h, xt, ldx, yt, ldy, R, I, O, on, s); break;
        default: launch_small<XT, WT, 8>(a, bt, h, xt, ldx, yt, ldy, R, I, O, on, s); break;
        }
    }
}

template <typename XT>
void apply(int64_t layer, const XT* x, int64_t ldx, int64_t n, float* y, int64_t ldy, void* stream) {
    if (!g_lora.covers(layer) || n < 1) return;
    const int dev = cur_device();
    DevTables& t = g_dev[dev];
    if (!t.ready()) throw std::runtime_error("lora_apply: the adapter is not on this device (lora_replicate)");
    const LayerHost& h = g_host[(size_t) layer];
    const LayerDev& d = t.layers[(size_t) layer];
    const cudaStream_t s = (cudaStream_t) stream;
    if (ldx == 0) ldx = h.n_in;
    if (ldy == 0) ldy = h.n_out;
    const bool cap = capturing(s);
    if (cap && n > kLoraCaptureTokens) throw std::runtime_error("lora_apply: too many tokens for a captured call");
    if (cap || n <= 4 * SMALL_N) {
        const int R = (int) h.rank, I = (int) h.n_in, O = (int) h.n_out;
        if (lora_fp16_weights_enabled())
            dispatch_small<XT, uint16_t>(d.a_f16, d.bt_f16, d.h, x, ldx, n, y, ldy, R, I, O, t.on, s);
        else
            dispatch_small<XT, float>(d.a, d.bt, d.h, x, ldx, n, y, ldy, R, I, O, t.on, s);
    } else {
        if (!g_on_host) return;   // eager: the host flag is the device flag
        if (try_blas_prompt(dev, t, h, d, x, ldx, n, y, ldy, s)) {
            if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("lora_apply: blas launch failed");
            return;
        }
        float* hs = nullptr;
        {
            std::lock_guard<std::mutex> lock(g_scratch_mu);
            Scratch& sc = t.scratch[s];
            if (sc.tokens < n) {   // only this stream uses it: what it queued must finish first
                cudaStreamSynchronize(s);
                cudaFree(sc.h);
                sc.h = nullptr;
                sc.tokens = 0;
                if (cudaMalloc(&sc.h, (size_t) (kMaxSplits + 1) * n * g_lora.rank_max * sizeof(float)) != cudaSuccess)
                    throw std::runtime_error("lora_apply: scratch allocation failed");
                sc.tokens = n;
            }
            hs = sc.h;
        }
        const int64_t tiles = ((h.rank + TILE - 1) / TILE) * ((n + TILE - 1) / TILE);
        const int64_t slabs = (h.n_in + TK - 1) / TK;
        const int splits = (int) std::max<int64_t>(1, std::min<int64_t>({(int64_t) kMaxSplits, (kSplitBlocks + tiles - 1) / tiles,
                                                                         slabs / 8}));
        const int kc = (int) (((slabs + splits - 1) / splits) * TK);
        const int64_t count = n * h.rank;
        float* hsum = hs + (int64_t) splits * count;
        const dim3 g1((unsigned) ((h.rank + TILE - 1) / TILE), (unsigned) ((n + TILE - 1) / TILE), (unsigned) splits);
        lora_tiled_kernel<XT, true><<<g1, TILE_THREADS, 0, s>>>(x, ldx, d.a, h.n_in, hs, h.rank, (int) n, (int) h.rank,
                                                               (int) h.n_in, kc, count, 0, t.on);
        lora_sum_kernel<<<(unsigned) ((count + 255) / 256), 256, 0, s>>>(hs, splits, count, hsum, t.on);
        const dim3 g2((unsigned) ((h.n_out + TILE - 1) / TILE), (unsigned) ((n + TILE - 1) / TILE));
        lora_tiled_kernel<float, false><<<g2, TILE_THREADS, 0, s>>>(hsum, h.rank, d.bt, h.n_out, y, ldy, (int) n,
                                                                    (int) h.n_out, (int) h.rank, (int) h.rank, 0, 1, t.on);
    }
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("lora_apply: launch failed");
}

}  // namespace

const Lora& lora() { return g_lora; }

bool lora_upload(const std::vector<LoraLayerHost>& layers, std::string& err) {
    return lora_upload(layers, (int64_t) layers.size(), err);
}

bool lora_upload(const std::vector<LoraLayerHost>& layers, int64_t n_layers, std::string& err) {
    if (g_lora.loaded) { err = "lora: an adapter is already loaded"; return false; }
    if (n_layers < 1 || layers.size() % (size_t) n_layers != 0 ||
        layers.size() > (size_t) n_layers * (size_t) LoraTarget::kCount) {
        err = "lora: " + std::to_string(layers.size()) + " slots for " + std::to_string((long long) n_layers) + " layers";
        return false;
    }
    g_host.assign(layers.size(), LayerHost{});
    Lora l;
    l.n_layers = n_layers;
    l.adapted.assign(layers.size(), false);
    l.n_out.assign(layers.size(), 0);
    for (size_t i = 0; i < layers.size(); ++i) {
        const LoraLayerHost& src = layers[i];
        if (src.rank == 0) continue;
        if (src.rank < 0 || src.rank > kLoraMaxRank || src.n_in < 1 || src.n_out < 1 ||
            src.a.size() != (size_t) (src.rank * src.n_in) || src.b.size() != (size_t) (src.n_out * src.rank)) {
            err = "lora: bad tables for slot " + std::to_string(i);
            g_host.clear();
            return false;
        }
        LayerHost& h = g_host[i];
        h.rank = src.rank; h.n_in = src.n_in; h.n_out = src.n_out;
        h.a = src.a;
        h.bt.resize(src.b.size());
        for (int64_t o = 0; o < src.n_out; ++o)
            for (int64_t r = 0; r < src.rank; ++r) h.bt[(size_t) (r * src.n_out + o)] = src.b[(size_t) (o * src.rank + r)];
        h.a_f16.resize(h.a.size());
        for (size_t k = 0; k < h.a.size(); ++k) h.a_f16[k] = f16_from_f32(h.a[k]);
        h.bt_f16.resize(h.bt.size());
        for (size_t k = 0; k < h.bt.size(); ++k) h.bt_f16[k] = f16_from_f32(h.bt[k]);
        l.adapted[i] = true;
        l.n_out[i] = src.n_out;
        l.rank_max = std::max(l.rank_max, src.rank);
    }
    if (l.rank_max == 0) { err = "lora: the adapter covers no projection"; g_host.clear(); return false; }
    g_on_host = true;
    if (!upload_here(err)) { g_host.clear(); return false; }
    l.loaded = true;
    g_lora = l;
    return true;
}

bool lora_add_rows(LoraTarget dst, LoraTarget src, const std::vector<int32_t>& rows, std::string& err) {
    if (!g_lora.covers(src)) return true;
    const int64_t ds = g_lora.slot(dst), ss = g_lora.slot(src);
    if (ds < 0 || ds >= (int64_t) g_host.size() || ds == ss) { err = "lora: no slot for the rows"; return false; }
    const LayerHost& sh = g_host[(size_t) ss];
    if (g_lora.covers(ds)) {
        if (g_host[(size_t) ds].n_out == (int64_t) rows.size()) return true;
        err = "lora: the draft head's rows differ from the first drafter's";
        return false;
    }
    LayerHost h;
    h.rank = sh.rank; h.n_in = sh.n_in; h.n_out = (int64_t) rows.size();
    h.a = sh.a;
    h.a_f16 = sh.a_f16;
    h.bt.resize((size_t) (h.rank * h.n_out));
    h.bt_f16.resize((size_t) (h.rank * h.n_out));
    for (int64_t i = 0; i < h.n_out; ++i) {
        const int32_t row = rows[(size_t) i];
        if (row < 0 || row >= sh.n_out) { err = "lora: row " + std::to_string(row) + " is past the head's " + std::to_string(sh.n_out); return false; }
        for (int64_t r = 0; r < h.rank; ++r) {
            const float v = sh.bt[(size_t) (r * sh.n_out + row)];
            h.bt[(size_t) (r * h.n_out + i)] = v;
            h.bt_f16[(size_t) (r * h.n_out + i)] = f16_from_f32(v);
        }
    }
    int prev = 0;
    cudaGetDevice(&prev);
    for (int d = 0; d < kDevices; ++d) {
        DevTables& t = g_dev[d];
        if (!t.ready()) continue;
        cudaSetDevice(d);
        LayerDev& ld = t.layers[(size_t) ds];
        const bool ok = cudaMalloc(&ld.a, h.a.size() * sizeof(float)) == cudaSuccess &&
                        cudaMalloc(&ld.bt, h.bt.size() * sizeof(float)) == cudaSuccess &&
                        cudaMalloc(&ld.a_f16, h.a_f16.size() * sizeof(uint16_t)) == cudaSuccess &&
                        cudaMalloc(&ld.bt_f16, h.bt_f16.size() * sizeof(uint16_t)) == cudaSuccess &&
                        cudaMalloc(&ld.h, (size_t) SMALL_N * h.rank * sizeof(float)) == cudaSuccess &&
                        cudaMemcpy(ld.a, h.a.data(), h.a.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                        cudaMemcpy(ld.bt, h.bt.data(), h.bt.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                        cudaMemcpy(ld.a_f16, h.a_f16.data(), h.a_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess &&
                        cudaMemcpy(ld.bt_f16, h.bt_f16.data(), h.bt_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess;
        if (!ok) {
            cudaSetDevice(prev);
            err = "lora: device allocation failed (draft head rows)";
            return false;
        }
    }
    cudaSetDevice(prev);
    g_host[(size_t) ds] = std::move(h);
    g_lora.adapted[(size_t) ds] = true;
    g_lora.n_out[(size_t) ds] = (int64_t) rows.size();
    return true;
}

bool lora_replicate(std::string& err) { return !g_lora.loaded || upload_here(err); }

void lora_set_enabled(bool on) {
    if (!g_lora.loaded || on == g_on_host) return;
    int prev = 0;
    cudaGetDevice(&prev);
    const int v = on ? 1 : 0;
    for (int d = 0; d < kDevices; ++d) {
        if (!g_dev[d].ready()) continue;
        cudaSetDevice(d);
        cudaDeviceSynchronize();
        cudaMemcpy(g_dev[d].on, &v, sizeof(int), cudaMemcpyHostToDevice);
    }
    cudaSetDevice(prev);
    g_on_host = on;
}

bool lora_enabled() { return g_lora.loaded && g_on_host; }

uint64_t lora_device_bytes(const std::vector<LoraLayerHost>& layers) {
    uint64_t b = sizeof(int);
    for (const LoraLayerHost& l : layers)
        b += (uint64_t) (l.a.size() + l.b.size()) * (sizeof(float) + sizeof(uint16_t)) +
             (uint64_t) (SMALL_N * l.rank) * sizeof(float);
    return b;
}

uint64_t lora_device_bytes() {
    uint64_t b = sizeof(int);
    for (const LayerHost& l : g_host)
        b += (uint64_t) (l.a.size() + l.bt.size()) * (sizeof(float) + sizeof(uint16_t)) +
             (uint64_t) (SMALL_N * l.rank) * sizeof(float);
    return b;
}

void lora_apply(int64_t layer, const float* x, int64_t ldx, int64_t n, float* y, int64_t ldy, void* stream) {
    apply<float>(layer, x, ldx, n, y, ldy, stream);
}

void lora_apply_pair(int64_t layer0, int64_t layer1, const float* x, int64_t ldx, int64_t n,
                     float* y0, int64_t ldy0, float* y1, int64_t ldy1, void* stream) {
    const bool c0 = g_lora.covers(layer0), c1 = g_lora.covers(layer1);
    if ((!c0 && !c1) || n < 1) return;
    if (!c0) { apply<float>(layer1, x, ldx, n, y1, ldy1, stream); return; }
    if (!c1) { apply<float>(layer0, x, ldx, n, y0, ldy0, stream); return; }
    const LayerHost& h0 = g_host[(size_t) layer0];
    const LayerHost& h1 = g_host[(size_t) layer1];
    const cudaStream_t s = (cudaStream_t) stream;
    const bool cap = capturing(s);
    if (h0.n_in != h1.n_in || (!cap && n > 4 * SMALL_N)) {
        apply<float>(layer0, x, ldx, n, y0, ldy0, stream);
        apply<float>(layer1, x, ldx, n, y1, ldy1, stream);
        return;
    }
    if (cap && n > kLoraCaptureTokens) throw std::runtime_error("lora_apply_pair: too many tokens for a captured call");
    const int dev = cur_device();
    DevTables& t = g_dev[dev];
    if (!t.ready()) throw std::runtime_error("lora_apply_pair: the adapter is not on this device (lora_replicate)");
    const LayerDev& d0 = t.layers[(size_t) layer0];
    const LayerDev& d1 = t.layers[(size_t) layer1];
    if (ldx == 0) ldx = h0.n_in;
    if (ldy0 == 0) ldy0 = h0.n_out;
    if (ldy1 == 0) ldy1 = h1.n_out;
    const int R0 = (int) h0.rank, O0 = (int) h0.n_out;
    const int R1 = (int) h1.rank, O1 = (int) h1.n_out;
    const int I = (int) h0.n_in;
    const bool fp16 = lora_fp16_weights_enabled();
    for (int64_t t0 = 0; t0 < n; t0 += SMALL_N) {
        const int nb = (int) std::min<int64_t>(SMALL_N, n - t0);
        const float* xt = x + t0 * ldx;
        float* yt0 = y0 + t0 * ldy0;
        float* yt1 = y1 + t0 * ldy1;
        if (fp16) {
            switch (nb) {
            case 1: launch_small_pair<uint16_t, 1>(d0.a_f16, d0.bt_f16, d0.h, R0, O0, yt0, ldy0, d1.a_f16, d1.bt_f16, d1.h, R1, O1, yt1, ldy1, xt, ldx, I, t.on, s); break;
            case 2: launch_small_pair<uint16_t, 2>(d0.a_f16, d0.bt_f16, d0.h, R0, O0, yt0, ldy0, d1.a_f16, d1.bt_f16, d1.h, R1, O1, yt1, ldy1, xt, ldx, I, t.on, s); break;
            case 3: launch_small_pair<uint16_t, 3>(d0.a_f16, d0.bt_f16, d0.h, R0, O0, yt0, ldy0, d1.a_f16, d1.bt_f16, d1.h, R1, O1, yt1, ldy1, xt, ldx, I, t.on, s); break;
            case 4: launch_small_pair<uint16_t, 4>(d0.a_f16, d0.bt_f16, d0.h, R0, O0, yt0, ldy0, d1.a_f16, d1.bt_f16, d1.h, R1, O1, yt1, ldy1, xt, ldx, I, t.on, s); break;
            case 5: launch_small_pair<uint16_t, 5>(d0.a_f16, d0.bt_f16, d0.h, R0, O0, yt0, ldy0, d1.a_f16, d1.bt_f16, d1.h, R1, O1, yt1, ldy1, xt, ldx, I, t.on, s); break;
            case 6: launch_small_pair<uint16_t, 6>(d0.a_f16, d0.bt_f16, d0.h, R0, O0, yt0, ldy0, d1.a_f16, d1.bt_f16, d1.h, R1, O1, yt1, ldy1, xt, ldx, I, t.on, s); break;
            case 7: launch_small_pair<uint16_t, 7>(d0.a_f16, d0.bt_f16, d0.h, R0, O0, yt0, ldy0, d1.a_f16, d1.bt_f16, d1.h, R1, O1, yt1, ldy1, xt, ldx, I, t.on, s); break;
            default: launch_small_pair<uint16_t, 8>(d0.a_f16, d0.bt_f16, d0.h, R0, O0, yt0, ldy0, d1.a_f16, d1.bt_f16, d1.h, R1, O1, yt1, ldy1, xt, ldx, I, t.on, s); break;
            }
        } else {
            switch (nb) {
            case 1: launch_small_pair<float, 1>(d0.a, d0.bt, d0.h, R0, O0, yt0, ldy0, d1.a, d1.bt, d1.h, R1, O1, yt1, ldy1, xt, ldx, I, t.on, s); break;
            case 2: launch_small_pair<float, 2>(d0.a, d0.bt, d0.h, R0, O0, yt0, ldy0, d1.a, d1.bt, d1.h, R1, O1, yt1, ldy1, xt, ldx, I, t.on, s); break;
            case 3: launch_small_pair<float, 3>(d0.a, d0.bt, d0.h, R0, O0, yt0, ldy0, d1.a, d1.bt, d1.h, R1, O1, yt1, ldy1, xt, ldx, I, t.on, s); break;
            case 4: launch_small_pair<float, 4>(d0.a, d0.bt, d0.h, R0, O0, yt0, ldy0, d1.a, d1.bt, d1.h, R1, O1, yt1, ldy1, xt, ldx, I, t.on, s); break;
            case 5: launch_small_pair<float, 5>(d0.a, d0.bt, d0.h, R0, O0, yt0, ldy0, d1.a, d1.bt, d1.h, R1, O1, yt1, ldy1, xt, ldx, I, t.on, s); break;
            case 6: launch_small_pair<float, 6>(d0.a, d0.bt, d0.h, R0, O0, yt0, ldy0, d1.a, d1.bt, d1.h, R1, O1, yt1, ldy1, xt, ldx, I, t.on, s); break;
            case 7: launch_small_pair<float, 7>(d0.a, d0.bt, d0.h, R0, O0, yt0, ldy0, d1.a, d1.bt, d1.h, R1, O1, yt1, ldy1, xt, ldx, I, t.on, s); break;
            default: launch_small_pair<float, 8>(d0.a, d0.bt, d0.h, R0, O0, yt0, ldy0, d1.a, d1.bt, d1.h, R1, O1, yt1, ldy1, xt, ldx, I, t.on, s); break;
            }
        }
    }
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("lora_apply_pair: launch failed");
}

void lora_apply_f16(int64_t layer, const uint16_t* x, int64_t ldx, int64_t n, float* y, int64_t ldy, void* stream) {
    apply<uint16_t>(layer, x, ldx, n, y, ldy, stream);
}

}  // namespace strata::kernels
