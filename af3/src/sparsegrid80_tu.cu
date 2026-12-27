// sparsegrid80_tu.cu - Separate translation unit for evolved O(N^2 K) block-sparse triangle attention.
// Guarded strictly by #if LF_SPARSE_GRID80 (empty TU when 0) and device bodies guarded by __CUDA_ARCH__ >= 800
// so multi-arch builds including sm_75 compile cleanly with zero warnings.
//
// Embedded Tensor Core kernel `bean_emitted::pf_tri_dqkvg_cbias_rb8_bk8` is emitted verbatim from
// `af3/src/bean/pf_tri_dqkvg_cbias_rb8_bk8.bean` via bean-lang==0.5.3 (128 regs, 0 B spills, 8192 B smem on sm_86).
#include "sparsegrid80.h"
#if LF_SPARSE_GRID80
#include <cmath>
#include <cstdint>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define SPARSEGRID80_DEV 1
#else
#define SPARSEGRID80_DEV 0
#endif

namespace sparsegrid80 {
namespace {

#if !LF_SPARSE_GRID80_SHARED_BIAS
#if SPARSEGRID80_DEV
constexpr float INV_LOG2E = 0.6931471805599453f;
constexpr float C_ENV = 0.45f;
constexpr float W_PM = 3.0f;
constexpr float W_BM = 0.35f;
constexpr float W_LSE = 1.0f;
constexpr float INV_T_PM = 1.0f / 1.25f;
#endif

// ---------------------------------------------------------------------------
// Kernel 1: Direct-QKVg Warp-Per-Block Pooler (1 warp = 32 threads = D=32)
//   - Q_blk: mean Q over (sampled rows in group g) x (QB tokens) + mean L2 radius
//   - K_blk: norm-weighted mean K + mean L2 radius
// Reads gridIn128's QKVg[B, N, 16, 32] directly (zero unpack).
// ---------------------------------------------------------------------------
template <int BLK, bool NORM_WEIGHTED>
__global__ void pool_direct_qkvg_k(
    const half* __restrict__ qkvg,  // [B, N, 16, 32]
    float* __restrict__ mean_out,   // [G, H, NB, 32]
    float* __restrict__ rad_out,    // [G, H, NB]
    int B, int N, int G, int NB, int slot_offset) {
#if SPARSEGRID80_DEV
  (void)G;
  const int warp_id = threadIdx.x >> 5;
  const int d = threadIdx.x & 31;
  const int blk = blockIdx.x * 4 + warp_id;
  if (blk >= NB) return;

  const int gh = blockIdx.y;
  const int g = gh / HEADS;
  const int h = gh % HEADS;
  const int fh = slot_offset + h;  // 0..3 for Q, 4..7 for K

  const int b0 = g * RB;
  const int b1 = min(B, b0 + RB);
  const int t0 = blk * BLK;
  const int t1 = min(N, t0 + BLK);
  const int b_step = (RB >= 8) ? 2 : 1;

  float acc = 0.0f;
  float wsum = 0.0f;
  int count = 0;

  for (int b = b0; b < b1; b += b_step) {
    const size_t b_base = (size_t)b * N;
    for (int t = t0; t < t1; ++t) {
      const size_t off = ((b_base + t) * 16 + fh) * 32 + d;
      const float v = __half2float(qkvg[off]);
      if constexpr (NORM_WEIGHTED) {
        float n2 = v * v;
        for (int mask = 16; mask > 0; mask >>= 1) n2 += __shfl_xor_sync(0xffffffffu, n2, mask);
        const float w = sqrtf(n2 + 1e-8f);
        acc += v * w;
        wsum += w;
      } else {
        acc += v;
      }
      ++count;
    }
  }

  float m;
  if constexpr (NORM_WEIGHTED) {
    m = (wsum > 1e-8f) ? (acc / wsum) : 0.0f;
  } else {
    m = (count > 0) ? (acc / (float)count) : 0.0f;
  }
  mean_out[(((size_t)g * HEADS + h) * NB + blk) * 32 + d] = m;

  float rad_sum = 0.0f;
  for (int b = b0; b < b1; b += b_step) {
    const size_t b_base = (size_t)b * N;
    for (int t = t0; t < t1; ++t) {
      const size_t off = ((b_base + t) * 16 + fh) * 32 + d;
      const float diff = __half2float(qkvg[off]) - m;
      float d2 = diff * diff;
      for (int mask = 16; mask > 0; mask >>= 1) d2 += __shfl_xor_sync(0xffffffffu, d2, mask);
      rad_sum += sqrtf(d2 + 1e-12f);
    }
  }
  if (d == 0) {
    rad_out[((size_t)g * HEADS + h) * NB + blk] = (count > 0) ? (rad_sum / (float)count) : 0.0f;
  }
#else
  (void)qkvg; (void)mean_out; (void)rad_out; (void)B; (void)N; (void)G; (void)NB; (void)slot_offset;
#endif
}

// ---------------------------------------------------------------------------
// Kernel 2: Evolved PairBias Block Aggregator (L2-resident)
// Computes per (h, qb, kb):
//   - b_lse[h, qb, kb]   = log-mean-exp over (QB x BK) in natural units
//   - b_mean[h, qb, kb]  = mean over (QB x BK) in natural units
//   - b_pmass[h, qb, kb] = softmax(b_lse / T=1.25) across kb
// One block (128 threads) per (h, qb). Supports NK_BLK <= 512.
// ---------------------------------------------------------------------------
template <int BK_T>
__global__ void agg_bias_evolved_k(
    const half* __restrict__ bias_log2,  // [H, N, stride]
    float* __restrict__ b_lse_out,       // [H, NQ_BLK, NK_BLK]
    float* __restrict__ b_mean_out,      // [H, NQ_BLK, NK_BLK]
    float* __restrict__ b_pmass_out,     // [H, NQ_BLK, NK_BLK]
    int N, int stride, int NQ_BLK, int NK_BLK) {
#if SPARSEGRID80_DEV
  const int qb = blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  const int q0 = qb * QB;
  const int q1 = min(N, q0 + QB);
  const half* bHead = bias_log2 + (size_t)h * N * stride;

  __shared__ float s_lse_t[MAX_NK_BLK];
  __shared__ float s_wmax[4];
  __shared__ float s_wsum[4];

  float local_max_t = -1e30f;

  for (int kb = tid; kb < NK_BLK; kb += blockDim.x) {
    const int k0 = kb * BK_T;
    const int k1 = min(N, k0 + BK_T);
    float mx = -1e30f;
    float sum = 0.0f;
    int cnt = 0;
    for (int q = q0; q < q1; ++q) {
      const half* row = bHead + (size_t)q * stride;
      for (int k = k0; k < k1; ++k) {
        const float v = __half2float(row[k]) * INV_LOG2E;
        if (v > mx) mx = v;
        sum += v;
        ++cnt;
      }
    }
    float esum = 0.0f;
    for (int q = q0; q < q1; ++q) {
      const half* row = bHead + (size_t)q * stride;
      for (int k = k0; k < k1; ++k) {
        const float v = __half2float(row[k]) * INV_LOG2E;
        esum += __expf(v - mx);
      }
    }
    const float lse = mx + logf(esum / (float)max(cnt, 1) + 1e-12f);
    const float mean = sum / (float)max(cnt, 1);

    const size_t o = ((size_t)h * NQ_BLK + qb) * NK_BLK + kb;
    b_lse_out[o] = lse;
    b_mean_out[o] = mean;
    const float lt = lse * INV_T_PM;
    s_lse_t[kb] = lt;
    if (lt > local_max_t) local_max_t = lt;
  }

  for (int off = 16; off > 0; off >>= 1) local_max_t = fmaxf(local_max_t, __shfl_down_sync(0xffffffffu, local_max_t, off));
  if ((tid & 31) == 0) s_wmax[tid >> 5] = local_max_t;
  __syncthreads();
  const float gmax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
  __syncthreads();

  float local_esum = 0.0f;
  for (int kb = tid; kb < NK_BLK; kb += blockDim.x) {
    const float e = __expf(s_lse_t[kb] - gmax);
    s_lse_t[kb] = e;
    local_esum += e;
  }
  for (int off = 16; off > 0; off >>= 1) local_esum += __shfl_down_sync(0xffffffffu, local_esum, off);
  if ((tid & 31) == 0) s_wsum[tid >> 5] = local_esum;
  __syncthreads();
  const float gsum = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3] + 1e-12f;

  for (int kb = tid; kb < NK_BLK; kb += blockDim.x) {
    const size_t o = ((size_t)h * NQ_BLK + qb) * NK_BLK + kb;
    b_pmass_out[o] = s_lse_t[kb] / gsum;
  }
#else
  (void)bias_log2; (void)b_lse_out; (void)b_mean_out; (void)b_pmass_out;
  (void)N; (void)stride; (void)NQ_BLK; (void)NK_BLK;
#endif
}

#else
#if SPARSEGRID80_DEV
// One thread per key block, rounded up to whole warps. At most 512 threads.
template <bool MAXIMUM>
__device__ __forceinline__ float bias_reduce(float x) {
  __shared__ float partial[MAX_NK_BLK / 32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int d = 16; d; d >>= 1) {
    const float other = __shfl_down_sync(~0u, x, d);
    x = MAXIMUM ? fmaxf(x, other) : x + other;
  }
  if (!lane) partial[warp] = x;
  __syncthreads();
  x = lane < (blockDim.x >> 5) ? partial[lane] : (MAXIMUM ? -1.e30f : 0.f);
#pragma unroll
  for (int d = MAX_NK_BLK / 64; d; d >>= 1) {
    const float other = __shfl_down_sync(~0u, x, d);
    x = MAXIMUM ? fmaxf(x, other) : x + other;
  }
  return __shfl_sync(~0u, x, 0);
}
#endif

// Normalize independently for each query so that a large additive bias in one
// query cannot dominate its tile. The original attention still uses each row's
// Q/K and the unmodified bias on the selected keys.
__global__ void shared_bias_mass_k(const half* __restrict__ bias, float* __restrict__ mass,
                                  int n, int stride, int nkBlk) {
#if SPARSEGRID80_DEV
  const int row = blockIdx.y * n + blockIdx.x;
  const int kb = threadIdx.x;
  const int k0 = kb * BK;
  float x[BK];
  float mx = -1.e30f;
#pragma unroll
  for (int j = 0; j < BK; ++j) {
    x[j] = k0 + j < n ? __half2float(bias[(size_t)row * stride + k0 + j]) : -1.e30f;
    mx = fmaxf(mx, x[j]);
  }
  mx = bias_reduce<true>(mx);
  float sum = 0.f;
#pragma unroll
  for (int j = 0; j < BK; ++j) sum += exp2f(x[j] - mx);
  const float total = bias_reduce<false>(sum);
  if (kb < nkBlk) mass[(size_t)row * nkBlk + kb] = sum / total;
#else
  (void)bias; (void)mass; (void)n; (void)stride; (void)nkBlk;
#endif
}
#endif

// ---------------------------------------------------------------------------
// Kernel 3: Fused Evolved Score + Exact Top-K + Ascending Sort + PairBias Gather
// One block (128 threads) per (g, h, qb).
// ---------------------------------------------------------------------------
template <int BK_T>
__global__ void evolved_topk_gather_bias_k(
    const float* __restrict__ Q_blk,     // [G, H, NQ_BLK, 32]
    const float* __restrict__ q_rad,     // [G, H, NQ_BLK]
    const float* __restrict__ K_blk,     // [G, H, NK_BLK, 32]
    const float* __restrict__ k_rad,     // [G, H, NK_BLK]
    const float* __restrict__ b_lse,     // [H, NQ_BLK, NK_BLK]
    const float* __restrict__ b_mean,    // [H, NQ_BLK, NK_BLK]
    const float* __restrict__ b_pmass,   // [H, NQ_BLK, NK_BLK] or [H, N, NK_BLK] with SHARED_BIAS
    const half* __restrict__ bias_log2,  // [H, N, stride]
    int32_t* __restrict__ BlkIdx,        // [G, H, NQ_BLK, NK_KEEP]
    half* __restrict__ PairBias_sel,     // [G, H, N, K_KEEP]
    int N, int stride, int NQ_BLK, int NK_BLK, float scale) {
#if SPARSEGRID80_DEV
  const int qb = blockIdx.x;
  const int gh = blockIdx.y;
  const int g = gh / HEADS;
  const int h = gh % HEADS;
  const int tid = threadIdx.x;

  __shared__ float s_scores[MAX_NK_BLK];
  __shared__ int s_sel[128];
  __shared__ float s_val[4];
  __shared__ int s_idx[4];

#if LF_SPARSE_GRID80_SHARED_BIAS
  {
    const int q0 = qb * QB, q1 = min(N, q0 + QB);
    for (int kb = tid; kb < NK_BLK; kb += blockDim.x) {
      float sum = 0.0f;
      for (int q = q0; q < q1; ++q) sum += b_pmass[((size_t)h * N + q) * NK_BLK + kb];
      s_scores[kb] = sum;
    }
  }
#else
  __shared__ float s_q[32];
  const float* q_ptr = Q_blk + (((size_t)g * HEADS + h) * NQ_BLK + qb) * 32;
  if (tid < 32) s_q[tid] = q_ptr[tid];
  const float qr = q_rad[((size_t)g * HEADS + h) * NQ_BLK + qb];
  __syncthreads();

  const float* k_base = K_blk + (((size_t)g * HEADS + h) * NK_BLK) * 32;
  const float* kr_base = k_rad + ((size_t)g * HEADS + h) * NK_BLK;
  const size_t b_off = ((size_t)h * NQ_BLK + qb) * NK_BLK;

  for (int kb = tid; kb < NK_BLK; kb += blockDim.x) {
    const float* kp = k_base + (size_t)kb * 32;
    float dot = 0.0f;
#pragma unroll
    for (int d = 0; d < 32; ++d) dot += s_q[d] * kp[d];
    const float bm = b_mean[b_off + kb];
    s_scores[kb] = (dot + C_ENV * qr * kr_base[kb]) * scale
                 + W_LSE * b_lse[b_off + kb]
                 + W_PM * b_pmass[b_off + kb]
                 + W_BM * (bm > 0.0f ? bm : 0.0f);
  }
#endif
  __syncthreads();

  for (int r = 0; r < NK_KEEP; ++r) {
    float best_v = -1e30f;
    int best_i = 0;
    for (int kb = tid; kb < NK_BLK; kb += blockDim.x) {
      const float v = s_scores[kb];
      if (v > best_v) { best_v = v; best_i = kb; }
    }
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
      const int oi = __shfl_down_sync(0xffffffffu, best_i, off);
      if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    if ((tid & 31) == 0) { s_val[tid >> 5] = best_v; s_idx[tid >> 5] = best_i; }
    __syncthreads();
    if (tid == 0) {
      float fv = s_val[0];
      int fi = s_idx[0];
      for (int w = 1; w < 4; ++w) {
        if (s_val[w] > fv) { fv = s_val[w]; fi = s_idx[w]; }
      }
      s_sel[r] = fi;
      s_scores[fi] = -1e30f;
    }
    __syncthreads();
  }

  if (tid == 0) {
    for (int i = 1; i < NK_KEEP; ++i) {
      const int key = s_sel[i];
      int j = i - 1;
      while (j >= 0 && s_sel[j] > key) { s_sel[j + 1] = s_sel[j]; --j; }
      s_sel[j + 1] = key;
    }
  }
  __syncthreads();

  int32_t* out_idx = BlkIdx + (((size_t)g * HEADS + h) * NQ_BLK + qb) * NK_KEEP;
  for (int r = tid; r < NK_KEEP; r += blockDim.x) out_idx[r] = s_sel[r];

  const int q0 = qb * QB;
  const int q1 = min(N, q0 + QB);
  const int nq_local = q1 - q0;
  const half* bHead = bias_log2 + (size_t)h * N * stride;
  half* dst_base = PairBias_sel + (((size_t)g * HEADS + h) * N) * K_KEEP;
  const half neg_inf = __float2half(-65504.f);          // (the least half: a padding key repeats the last one)

  const int total_blks = nq_local * NK_KEEP;
  for (int u = tid; u < total_blks; u += blockDim.x) {
    const int rq = u / NK_KEEP;
    const int r = u % NK_KEEP;
    const int q = q0 + rq;
    const int phys_k0 = s_sel[r] * BK_T;
    half* dst = dst_base + (size_t)q * K_KEEP + r * BK_T;
    const half* src = bHead + (size_t)q * stride + phys_k0;
    if (phys_k0 + BK_T <= N) {
      if ((((uintptr_t)src | (uintptr_t)dst) & 15) == 0) {
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
      } else {
#pragma unroll
        for (int j = 0; j < BK_T; ++j) dst[j] = src[j];
      }
    } else {
#pragma unroll
      for (int j = 0; j < BK_T; ++j) {
        dst[j] = (phys_k0 + j < N) ? src[j] : neg_inf;
      }
    }
  }
#else
  (void)Q_blk; (void)q_rad; (void)K_blk; (void)k_rad; (void)b_lse; (void)b_mean; (void)b_pmass;
  (void)bias_log2; (void)BlkIdx; (void)PairBias_sel; (void)N; (void)stride; (void)NQ_BLK; (void)NK_BLK; (void)scale;
#endif
}

}  // namespace

// ---------------------------------------------------------------------------
// Kernel 4: Bean v0.5.3 Zero-Spill Direct-QKVg Tensor Core Sparse Attention
// Emitted from af3/src/bean/pf_tri_dqkvg_cbias_rb8_bk8.bean (sha256: 070b1d8ab1917179)
// ---------------------------------------------------------------------------
#pragma nv_diag_suppress 177
namespace bean_emitted {
// Auto-generated by Bean Generic KernelIR->CUDA Backend (zero-header NVRTC)
// Program: pf_tri_dqkvg_cbias_rb8_bk8 | KernelIR fingerprint: 48c5fb1496082d17
typedef unsigned long long u64;

__device__ __forceinline__ void bean_lse_combine(float &m1, float &l1, float m2, float l2) {
  if (l2 == 0.0f) return;
  if (l1 == 0.0f) { m1 = m2; l1 = l2; return; }
  float mn = fmaxf(m1, m2);
  l1 = l1 * expf(m1 - mn) + l2 * expf(m2 - mn);
  m1 = mn;
}
__device__ __forceinline__ void bean_lse_combine_fast(float &m1, float &l1, float m2, float l2) {
  if (l2 == 0.0f) return;
  if (l1 == 0.0f) { m1 = m2; l1 = l2; return; }
  float mn = fmaxf(m1, m2);
  l1 = l1 * __expf(m1 - mn) + l2 * __expf(m2 - mn);
  m1 = mn;
}
__device__ __forceinline__ int bean_clamp_idx(int i, int bound) {
  if (bound <= 0) return 0;
  return (i < 0) ? 0 : ((i < bound) ? i : (bound - 1));
}
__device__ __forceinline__ int bean_wrap_idx(int i, int bound) {
  if (bound <= 0) return 0;
  int r = i % bound;
  return (r < 0) ? (r + bound) : r;
}
__device__ __forceinline__ float bean_qnan_f32() {
  return __uint_as_float(0x7FC00000u);
}
__device__ __forceinline__ float bean_fault_or(float val, const bool &fault) {
  return fault ? bean_qnan_f32() : val;
}
__device__ __forceinline__ float bean_sigmoid(float x) {
  if (x >= 0.0f) return 1.0f / (1.0f + expf(-x));
  float e = expf(x); return e / (1.0f + e);
}
__device__ __forceinline__ float bean_softplus(float x) {
  return (x >= 0.0f) ? (x + log1pf(expf(-x))) : log1pf(expf(x));
}
__device__ __forceinline__ float bean_logsigmoid(float x) {
  return (x >= 0.0f) ? (-log1pf(expf(-x))) : (x - log1pf(expf(x)));
}
__device__ __forceinline__ float bean_quant_i8(float x, float s) {
  if (!(s > 0.0f) || !isfinite(s) || !isfinite(x)) return __uint_as_float(0x7FC00000u);
  float q = roundf(x / s);
  q = (q < -127.0f) ? -127.0f : ((q > 127.0f) ? 127.0f : q);
  return q * s;
}
__device__ __forceinline__ void bean_welford_combine(float &c1, float &m1, float &q1, float c2, float m2, float q2) {
  if (c2 == 0.0f) return;
  if (c1 == 0.0f) { c1 = c2; m1 = m2; q1 = q2; return; }
  float c = c1 + c2; float d = m2 - m1;
  m1 = m1 + d * (c2 / c);
  q1 = q1 + q2 + d * d * (c1 * c2 / c);
  c1 = c;
}
__device__ __forceinline__ void bean_argmin_combine(float &v1, int &i1, float v2, int i2) {
  if (i2 < 0) return;
  if (i1 < 0 || v2 < v1 || (v2 == v1 && i2 < i1)) { v1 = v2; i1 = i2; }
}
__device__ __forceinline__ void bean_argmax_combine(float &v1, int &i1, float v2, int i2) {
  if (i2 < 0) return;
  if (i1 < 0 || v2 > v1 || (v2 == v1 && i2 < i1)) { v1 = v2; i1 = i2; }
}
__device__ __forceinline__ void bean_entropy_combine(float &m1, float &l1, float &s1, float m2, float l2, float s2) {
  if (l2 == 0.0f) return;
  if (l1 == 0.0f) { m1 = m2; l1 = l2; s1 = s2; return; }
  float mn = fmaxf(m1, m2);
  float a1 = expf(m1 - mn), a2 = expf(m2 - mn);
  l1 = l1 * a1 + l2 * a2; s1 = s1 * a1 + s2 * a2; m1 = mn;
}
__device__ __forceinline__ int bean_floordiv(int a, int b, bool &fault) {
  if (b == 0 || (a == (-2147483647 - 1) && b == -1)) { fault = true; return 0; }
  int q = a / b, r = a % b;
  if (r != 0 && ((r < 0) != (b < 0))) --q;
  return q;
}
__device__ __forceinline__ int bean_mod(int a, int b, bool &fault) {
  if (b == 0 || (a == (-2147483647 - 1) && b == -1)) { fault = true; return 0; }
  int r = a % b;
  if (r != 0 && ((r < 0) != (b < 0))) r += b;
  return r;
}
__device__ __forceinline__ float bean_bf16_to_f32(unsigned short h) {
  return __uint_as_float(((unsigned int)h) << 16);
}
__device__ __forceinline__ unsigned short bean_f32_to_bf16(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  unsigned short h;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x));
  return h;
#else
  unsigned int u = __float_as_uint(x);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
  return (unsigned short)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
#endif
}
__device__ __forceinline__ float bean_f16_to_f32(unsigned short h) {
  float f;
  asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
  return f;
}
__device__ __forceinline__ unsigned short bean_f32_to_f16(float x) {
  unsigned short h;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
  return h;
}
__device__ __forceinline__ unsigned int bean_pack_bf16x2(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  unsigned int r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
  return r;
#else
  return (unsigned int)bean_f32_to_bf16(a) | (((unsigned int)bean_f32_to_bf16(b)) << 16);
#endif
}
__device__ __forceinline__ uint2 bean_pack_bf16x4(float a, float b, float c, float d) {
  return make_uint2(bean_pack_bf16x2(a, b), bean_pack_bf16x2(c, d));
}
__device__ __forceinline__ uint4 bean_pack_bf16x8(float a, float b, float c, float d, float e, float f, float g, float h) {
  return make_uint4(bean_pack_bf16x2(a, b), bean_pack_bf16x2(c, d), bean_pack_bf16x2(e, f), bean_pack_bf16x2(g, h));
}
__device__ __forceinline__ float bean_exp2_approx_ftz(float x) {
#if defined(__CUDA_ARCH__)
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
#else
  return exp2f(x);
#endif
}
__device__ __forceinline__ unsigned int bean_pack_f16x2(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  unsigned int r;
  asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
  return r;
#else
  return (unsigned int)bean_f32_to_f16(a) | (((unsigned int)bean_f32_to_f16(b)) << 16);
#endif
}
__device__ __forceinline__ uint2 bean_pack_f16x4(float a, float b, float c, float d) {
  return make_uint2(bean_pack_f16x2(a, b), bean_pack_f16x2(c, d));
}
__device__ __forceinline__ uint4 bean_pack_f16x8(float a, float b, float c, float d, float e, float f, float g, float h) {
  return make_uint4(bean_pack_f16x2(a, b), bean_pack_f16x2(c, d), bean_pack_f16x2(e, f), bean_pack_f16x2(g, h));
}
__device__ __forceinline__ void bean_atomic_add_bf16(unsigned short* addr, float val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  unsigned short old = *addr, assumed;
  do {
    assumed = old;
    unsigned short nxt = bean_f32_to_bf16(bean_bf16_to_f32(assumed) + val);
    old = atomicCAS(addr, assumed, nxt);
  } while (old != assumed);
#else
  unsigned long long a_ull = (unsigned long long)addr;
  unsigned int* base = (unsigned int*)(a_ull & ~3ULL);
  unsigned int shift = (unsigned int)((a_ull & 2ULL) << 3);
  unsigned int mask = 0xFFFFu << shift;
  unsigned int old = *base, assumed;
  do {
    assumed = old;
    float cur = bean_bf16_to_f32((unsigned short)((assumed >> shift) & 0xFFFFu));
    unsigned int nxt = (assumed & ~mask) | ((unsigned int)bean_f32_to_bf16(cur + val) << shift);
    old = atomicCAS(base, assumed, nxt);
  } while (old != assumed);
#endif
}
__device__ __forceinline__ void bean_atomic_add_f16(unsigned short* addr, float val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  unsigned short old = *addr, assumed;
  do {
    assumed = old;
    unsigned short nxt = bean_f32_to_f16(bean_f16_to_f32(assumed) + val);
    old = atomicCAS(addr, assumed, nxt);
  } while (old != assumed);
#else
  unsigned long long a_ull = (unsigned long long)addr;
  unsigned int* base = (unsigned int*)(a_ull & ~3ULL);
  unsigned int shift = (unsigned int)((a_ull & 2ULL) << 3);
  unsigned int mask = 0xFFFFu << shift;
  unsigned int old = *base, assumed;
  do {
    assumed = old;
    float cur = bean_f16_to_f32((unsigned short)((assumed >> shift) & 0xFFFFu));
    unsigned int nxt = (assumed & ~mask) | ((unsigned int)bean_f32_to_f16(cur + val) << shift);
    old = atomicCAS(base, assumed, nxt);
  } while (old != assumed);
#endif
}

__device__ __forceinline__ int bean_popc_u32(unsigned int x) { return (int)__popc(x); }
__device__ __forceinline__ unsigned int bean_bfe_u32(unsigned int x, int pos, int width) {
  unsigned int p = (unsigned int)(pos & 31);
  unsigned int w = (unsigned int)(width < 0 ? 0 : (width > 32 ? 32 : width));
  unsigned int out;
  asm("bfe.u32 %0, %1, %2, %3;" : "=r"(out) : "r"(x), "r"(p), "r"(w));
  return out;
}
__device__ __forceinline__ unsigned int bean_bfi_u32(unsigned int dst, unsigned int src, int pos, int width) {
  unsigned int p = (unsigned int)(pos & 31);
  unsigned int w = (unsigned int)(width < 0 ? 0 : (width > 32 ? 32 : width));
  unsigned int out;
  asm("bfi.b32 %0, %1, %2, %3, %4;" : "=r"(out) : "r"(src), "r"(dst), "r"(p), "r"(w));
  return out;
}
__device__ __forceinline__ unsigned int bean_fshl_u32(unsigned int hi, unsigned int lo, int shift) {
  return __funnelshift_l(lo, hi, (unsigned int)(shift & 31));
}
__device__ __forceinline__ unsigned int bean_fshr_u32(unsigned int hi, unsigned int lo, int shift) {
  return __funnelshift_r(lo, hi, (unsigned int)(shift & 31));
}
__device__ __forceinline__ float bean_warp_lut_f32(float val, int lane) {
  unsigned int __mask = __activemask();
  int __src = lane & 31;
  unsigned int __self;
  asm("mov.u32 %0, %%laneid;" : "=r"(__self));
  int __valid = (int)((__mask >> __src) & 1u);
  float __res = __shfl_sync(__mask, val, __valid ? __src : (int)__self);
  return __valid ? __res : val;
}
__device__ __forceinline__ unsigned int bean_warp_lut_u32(unsigned int val, int lane) {
  unsigned int __mask = __activemask();
  int __src = lane & 31;
  unsigned int __self;
  asm("mov.u32 %0, %%laneid;" : "=r"(__self));
  int __valid = (int)((__mask >> __src) & 1u);
  unsigned int __res = __shfl_sync(__mask, val, __valid ? __src : (int)__self);
  return __valid ? __res : val;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ unsigned int bean_smem_u32_ptr(const void* p) {
  unsigned int addr;
  asm volatile("{ .reg .u64 u; cvta.to.shared.u64 u, %1; cvt.u32.u64 %0, u; }" : "=r"(addr) : "l"(p));
  return addr;
}
__device__ __forceinline__ void bean_cp_async_cg_16(void* smem_dst, const void* gmem_src, bool pred) {
  unsigned int dst = bean_smem_u32_ptr(smem_dst);
  int src_bytes = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(gmem_src), "r"(src_bytes));
}
__device__ __forceinline__ void bean_cp_async_cg_16_unpred(void* smem_dst, const void* gmem_src) {
  unsigned int dst = bean_smem_u32_ptr(smem_dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(gmem_src));
}
__device__ __forceinline__ void bean_cp_async_commit() {
  asm volatile("cp.async.commit_group;\n");
}
template <int N> __device__ __forceinline__ void bean_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}
__device__ __forceinline__ void bean_ldmatrix_x4(unsigned int d[4], const void* smem_ptr) {
  unsigned int addr = bean_smem_u32_ptr(smem_ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(addr));
}
__device__ __forceinline__ void bean_ldmatrix_x4_trans(unsigned int d[4], const void* smem_ptr) {
  unsigned int addr = bean_smem_u32_ptr(smem_ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(addr));
}
__device__ __forceinline__ void bean_ldmatrix_x2(unsigned int d[2], const void* smem_ptr) {
  unsigned int addr = bean_smem_u32_ptr(smem_ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
      : "=r"(d[0]), "=r"(d[1]) : "r"(addr));
}
__device__ __forceinline__ void bean_ldmatrix_x2_trans(unsigned int d[2], const void* smem_ptr) {
  unsigned int addr = bean_smem_u32_ptr(smem_ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
      : "=r"(d[0]), "=r"(d[1]) : "r"(addr));
}
__device__ __forceinline__ void bean_ldmatrix_x1(unsigned int &d0, const void* smem_ptr) {
  unsigned int addr = bean_smem_u32_ptr(smem_ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];\n"
      : "=r"(d0) : "r"(addr));
}
#endif

__global__ void __launch_bounds__(64)
pf_tri_dqkvg_cbias_rb8_bk8(
    const unsigned short* __restrict__ QKVg,
    const unsigned short* __restrict__ PairBias,
    const int* __restrict__ BlkIdx,
    float eff_scale,
    unsigned short* __restrict__ O,
    int B,
    int N,
    int FH,
    int D,
    int G,
    int H,
    int KB,
    int NQ_BLK,
    int NK_BLK)
{
#if SPARSEGRID80_DEV
  extern __shared__ __align__(16) unsigned char __bean_dyn_smem_raw[];
  int _flat_by = blockIdx.y;
  int _total_by = ((H) * (B));
  if (((_flat_by) >= (_total_by))) return;
  int _rem_by = _flat_by;
  int b = ((_rem_by) % (B));
  _rem_by = ((_rem_by) / (B));
  int h = _rem_by;
  int tid = threadIdx.x;
  int wid = ((tid) >> (5));
  int lane = ((tid) & (31));
  int mg = ((lane) >> (2));
  int mt = ((lane) & (3));
  int g = bean_clamp_idx((int)(((b) / (8.0f))), (int)(G));
  int hq = bean_clamp_idx((int)(h), (int)(FH));
  int hk = bean_clamp_idx((int)(((4) + (h))), (int)(FH));
  int hv = bean_clamp_idx((int)(((8) + (h))), (int)(FH));
  int hg = bean_clamp_idx((int)(((12) + (h))), (int)(FH));
  unsigned short* sK_c0 = reinterpret_cast<unsigned short*>(__bean_dyn_smem_raw + 0);
  unsigned short* sV = reinterpret_cast<unsigned short*>(__bean_dyn_smem_raw + 4096);
  bool al_q = (((((((u64)QKVg) & (15ULL))) == (0ULL))) && (((((D) & (7))) == (0))));
  bool al_k = (((((((u64)QKVg) & (15ULL))) == (0ULL))) && (((((D) & (7))) == (0))));
  bool al_v = (((((((u64)QKVg) & (15ULL))) == (0ULL))) && (((((D) & (7))) == (0))));
  float _neg_inf = __uint_as_float(0xFF800000u);
  float _s_mult = 1.0f;
  __shared__ int sBlk_k[64];
  const unsigned short* __restrict__ _Qh = QKVg + (((((((u64)(b) * (u64)(N)) + 0ULL) * (u64)(FH)) + (u64)(hq)) * (u64)(D)) + 0ULL);
  int _q_rstride = ((FH) * (D));
  const unsigned short* __restrict__ _Kh = QKVg + (((((((u64)(b) * (u64)(N)) + 0ULL) * (u64)(FH)) + (u64)(bean_clamp_idx((int)(((4) + (h))), (int)(FH)))) * (u64)(D)) + 0ULL);
  int _k_rstride = ((FH) * (D));
  const unsigned short* __restrict__ _Vh = QKVg + (((((((u64)(b) * (u64)(N)) + 0ULL) * (u64)(FH)) + (u64)(bean_clamp_idx((int)(((8) + (h))), (int)(FH)))) * (u64)(D)) + 0ULL);
  int _v_rstride = ((FH) * (D));
  int q_base = ((blockIdx.x) * (32));
  if (((q_base) >= (N))) return;
  int qblk = bean_clamp_idx((int)(((q_base) / (32.0f))), (int)(NQ_BLK));
  unsigned int _q_frag[2][4];
  {
    int _qr0 = ((q_base) + (((((wid) * (16))) + (mg))));
    int _qr1 = ((_qr0) + (8));
    int _q_off0 = ((_qr0) * (_q_rstride));
    int _q_off1 = ((_qr1) * (_q_rstride));
    if (al_q) {
      _q_frag[0][0] = ((((((_qr0) < (N))) && (((((0) + (((mt) * (2))))) < (D))))) ? ((*reinterpret_cast<const unsigned int*>(&_Qh[(unsigned int)(((_q_off0) + (((0) + (((mt) * (2)))))))]))) : (0));
      _q_frag[0][1] = ((((((_qr1) < (N))) && (((((0) + (((mt) * (2))))) < (D))))) ? ((*reinterpret_cast<const unsigned int*>(&_Qh[(unsigned int)(((_q_off1) + (((0) + (((mt) * (2)))))))]))) : (0));
      _q_frag[0][2] = ((((((_qr0) < (N))) && (((((((0) + (((mt) * (2))))) + (8))) < (D))))) ? ((*reinterpret_cast<const unsigned int*>(&_Qh[(unsigned int)(((_q_off0) + (((((0) + (((mt) * (2))))) + (8)))))]))) : (0));
      _q_frag[0][3] = ((((((_qr1) < (N))) && (((((((0) + (((mt) * (2))))) + (8))) < (D))))) ? ((*reinterpret_cast<const unsigned int*>(&_Qh[(unsigned int)(((_q_off1) + (((((0) + (((mt) * (2))))) + (8)))))]))) : (0));
      _q_frag[1][0] = ((((((_qr0) < (N))) && (((((16) + (((mt) * (2))))) < (D))))) ? ((*reinterpret_cast<const unsigned int*>(&_Qh[(unsigned int)(((_q_off0) + (((16) + (((mt) * (2)))))))]))) : (0));
      _q_frag[1][1] = ((((((_qr1) < (N))) && (((((16) + (((mt) * (2))))) < (D))))) ? ((*reinterpret_cast<const unsigned int*>(&_Qh[(unsigned int)(((_q_off1) + (((16) + (((mt) * (2)))))))]))) : (0));
      _q_frag[1][2] = ((((((_qr0) < (N))) && (((((((16) + (((mt) * (2))))) + (8))) < (D))))) ? ((*reinterpret_cast<const unsigned int*>(&_Qh[(unsigned int)(((_q_off0) + (((((16) + (((mt) * (2))))) + (8)))))]))) : (0));
      _q_frag[1][3] = ((((((_qr1) < (N))) && (((((((16) + (((mt) * (2))))) + (8))) < (D))))) ? ((*reinterpret_cast<const unsigned int*>(&_Qh[(unsigned int)(((_q_off1) + (((((16) + (((mt) * (2))))) + (8)))))]))) : (0));
    } else {
      _q_frag[0][0] = ((((((((_qr0) < (N))) && (((((0) + (((mt) * (2))))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off0) + (((0) + (((mt) * (2)))))))])) : (0))) | (((((((((_qr0) < (N))) && (((((((0) + (((mt) * (2))))) + (1))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off0) + (((((0) + (((mt) * (2))))) + (1)))))])) : (0))) << (16))));
      _q_frag[0][1] = ((((((((_qr1) < (N))) && (((((0) + (((mt) * (2))))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off1) + (((0) + (((mt) * (2)))))))])) : (0))) | (((((((((_qr1) < (N))) && (((((((0) + (((mt) * (2))))) + (1))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off1) + (((((0) + (((mt) * (2))))) + (1)))))])) : (0))) << (16))));
      _q_frag[0][2] = ((((((((_qr0) < (N))) && (((((((0) + (((mt) * (2))))) + (8))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off0) + (((((0) + (((mt) * (2))))) + (8)))))])) : (0))) | (((((((((_qr0) < (N))) && (((((((((0) + (((mt) * (2))))) + (8))) + (1))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off0) + (((((((0) + (((mt) * (2))))) + (8))) + (1)))))])) : (0))) << (16))));
      _q_frag[0][3] = ((((((((_qr1) < (N))) && (((((((0) + (((mt) * (2))))) + (8))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off1) + (((((0) + (((mt) * (2))))) + (8)))))])) : (0))) | (((((((((_qr1) < (N))) && (((((((((0) + (((mt) * (2))))) + (8))) + (1))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off1) + (((((((0) + (((mt) * (2))))) + (8))) + (1)))))])) : (0))) << (16))));
      _q_frag[1][0] = ((((((((_qr0) < (N))) && (((((16) + (((mt) * (2))))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off0) + (((16) + (((mt) * (2)))))))])) : (0))) | (((((((((_qr0) < (N))) && (((((((16) + (((mt) * (2))))) + (1))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off0) + (((((16) + (((mt) * (2))))) + (1)))))])) : (0))) << (16))));
      _q_frag[1][1] = ((((((((_qr1) < (N))) && (((((16) + (((mt) * (2))))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off1) + (((16) + (((mt) * (2)))))))])) : (0))) | (((((((((_qr1) < (N))) && (((((((16) + (((mt) * (2))))) + (1))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off1) + (((((16) + (((mt) * (2))))) + (1)))))])) : (0))) << (16))));
      _q_frag[1][2] = ((((((((_qr0) < (N))) && (((((((16) + (((mt) * (2))))) + (8))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off0) + (((((16) + (((mt) * (2))))) + (8)))))])) : (0))) | (((((((((_qr0) < (N))) && (((((((((16) + (((mt) * (2))))) + (8))) + (1))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off0) + (((((((16) + (((mt) * (2))))) + (8))) + (1)))))])) : (0))) << (16))));
      _q_frag[1][3] = ((((((((_qr1) < (N))) && (((((((16) + (((mt) * (2))))) + (8))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off1) + (((((16) + (((mt) * (2))))) + (8)))))])) : (0))) | (((((((((_qr1) < (N))) && (((((((((16) + (((mt) * (2))))) + (8))) + (1))) < (D))))) ? (((unsigned int)_Qh[(unsigned int)(((_q_off1) + (((((((16) + (((mt) * (2))))) + (8))) + (1)))))])) : (0))) << (16))));
    }
  }
  for (int d0 = 0; d0 < D; d0 += 32) {
    float O_acc[1][4][4];
    #pragma unroll
    for (int __i = 0; __i < 1; ++__i)
      #pragma unroll
      for (int __j = 0; __j < 4; ++__j)
        #pragma unroll
        for (int __k = 0; __k < 4; ++__k) O_acc[__i][__j][__k] = 0.0f;
    float m_acc[2];
    #pragma unroll
    for (int __i = 0; __i < 2; ++__i) m_acc[__i] = _neg_inf;
    float l_acc[2];
    #pragma unroll
    for (int __i = 0; __i < 2; ++__i) l_acc[__i] = 0.0f;
    if (((0) < (KB))) {
      int _k_slot = 0;
      for (int c0 = 0; c0 < KB; c0 += 64) {
        float S_acc_c0[1][8][4];
        int c_len = ((((((c0) + (64))) < (KB))) ? (64) : (((KB) - (c0))));
        for (int _g_ri_bk = tid; _g_ri_bk < 64; _g_ri_bk += 64) {
          int _g_rm_bk = ((c0) + (_g_ri_bk));
          int _g_bk_bk = ((((((_g_rm_bk) >> (3))) < (0))) ? (0) : (((((((_g_rm_bk) >> (3))) >= (NK_BLK))) ? (((NK_BLK) - (1))) : (((_g_rm_bk) >> (3))))));
          int _g_raw_bk = ((((_g_rm_bk) < (KB))) ? (BlkIdx[(((((((u64)(bean_clamp_idx((int)(((b) / (8.0f))), (int)(G))) * (u64)(H)) + (u64)(h)) * (u64)(NQ_BLK)) + (u64)(bean_clamp_idx((int)(((q_base) / (32.0f))), (int)(NQ_BLK)))) * (u64)(NK_BLK)) + (u64)(_g_bk_bk))]) : (0));
          int _g_pr_bk = ((((_g_raw_bk) * (8))) + (((_g_rm_bk) & (7))));
          int _g_cl_bk = ((((_g_pr_bk) < (0))) ? (0) : (((((_g_pr_bk) >= (N))) ? (((N) - (1))) : (_g_pr_bk))));
          sBlk_k[_g_ri_bk] = _g_cl_bk;
        }
        __syncthreads();
        if (((al_k) && (((((((c0) + (64))) <= (KB))) && (((((0) + (32))) <= (D))))))) {
          #pragma unroll 4
          for (int idx = tid; idx < 256; idx += 64) {
            int c_i = ((idx) >> (2));
            int k8_i = ((idx) & (3));
            int _gkv = sBlk_k[c_i];
            int _gk = ((k8_i) << (3));
            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            bean_cp_async_cg_16_unpred(&sK_c0[(0) * 2048 + (c_i) * 32 + (((k8_i) ^ ((c_i) & 3)) << 3)], _Kh + (unsigned int)(((((_gkv) * (_k_rstride))) + (_gk))));
            #else
            *reinterpret_cast<uint4*>(&sK_c0[(0) * 2048 + (c_i) * 32 + (((k8_i) ^ ((c_i) & 3)) << 3)]) = *reinterpret_cast<const uint4*>(_Kh + (unsigned int)(((((_gkv) * (_k_rstride))) + (_gk))));
            #endif
          }
        } else {
          for (int idx = tid; idx < 256; idx += 64) {
            int c_i = ((idx) >> (2));
            int k8_i = ((idx) & (3));
            int _gkv = ((c0) + (c_i));
            int _pkv = sBlk_k[c_i];
            int _gk = ((k8_i) << (3));
            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            if ((al_k) && ((_gk) + 8 <= (D))) {
              bean_cp_async_cg_16(&sK_c0[(0) * 2048 + (c_i) * 32 + (((k8_i) ^ ((c_i) & 3)) << 3)], _Kh + (unsigned int)(((((_pkv) * (_k_rstride))) + (_gk))), (((_gkv) < (KB))));
            } else {
              bool __rv = (((_gkv) < (KB)));
              #pragma unroll
              for (int __e = 0; __e < 8; ++__e) {
                sK_c0[(0) * 2048 + (c_i) * 32 + (((k8_i) ^ ((c_i) & 3)) << 3) + __e] = (__rv && ((_gk) + __e < (D))) ? _Kh[(unsigned int)(((((_pkv) * (_k_rstride))) + (_gk))) + __e] : 0u;
              }
            }
            #else
            {
              bool __rv = (((_gkv) < (KB)));
              #pragma unroll
              for (int __e = 0; __e < 8; ++__e) {
                sK_c0[(0) * 2048 + (c_i) * 32 + (((k8_i) ^ ((c_i) & 3)) << 3) + __e] = (__rv && ((_gk) + __e < (D))) ? _Kh[(unsigned int)(((((_pkv) * (_k_rstride))) + (_gk))) + __e] : 0u;
              }
            }
            #endif
          }
        }
        if (((al_v) && (((((((c0) + (64))) <= (KB))) && (((((d0) + (32))) <= (D))))))) {
          #pragma unroll 4
          for (int idx = tid; idx < 256; idx += 64) {
            int _vj = ((idx) >> (2));
            int _vd8 = ((idx) & (3));
            int _vkv = sBlk_k[_vj];
            int _vd = ((d0) + (((_vd8) << (3))));
            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            bean_cp_async_cg_16_unpred(&sV[(_vj) * 32 + (((_vd8) ^ ((_vj) & 3)) << 3)], _Vh + (unsigned int)(((((_vkv) * (_v_rstride))) + (_vd))));
            #else
            *reinterpret_cast<uint4*>(&sV[(_vj) * 32 + (((_vd8) ^ ((_vj) & 3)) << 3)]) = *reinterpret_cast<const uint4*>(_Vh + (unsigned int)(((((_vkv) * (_v_rstride))) + (_vd))));
            #endif
          }
        } else {
          for (int idx = tid; idx < 256; idx += 64) {
            int _vj = ((idx) >> (2));
            int _vd8 = ((idx) & (3));
            int _vkv = ((c0) + (_vj));
            int _pvkv = sBlk_k[_vj];
            int _vd = ((d0) + (((_vd8) << (3))));
            #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            if ((al_v) && ((_vd) + 8 <= (D))) {
              bean_cp_async_cg_16(&sV[(_vj) * 32 + (((_vd8) ^ ((_vj) & 3)) << 3)], _Vh + (unsigned int)(((((_pvkv) * (_v_rstride))) + (_vd))), (((_vkv) < (KB))));
            } else {
              bool __rv = (((_vkv) < (KB)));
              #pragma unroll
              for (int __e = 0; __e < 8; ++__e) {
                sV[(_vj) * 32 + (((_vd8) ^ ((_vj) & 3)) << 3) + __e] = (__rv && ((_vd) + __e < (D))) ? _Vh[(unsigned int)(((((_pvkv) * (_v_rstride))) + (_vd))) + __e] : 0u;
              }
            }
            #else
            {
              bool __rv = (((_vkv) < (KB)));
              #pragma unroll
              for (int __e = 0; __e < 8; ++__e) {
                sV[(_vj) * 32 + (((_vd8) ^ ((_vj) & 3)) << 3) + __e] = (__rv && ((_vd) + __e < (D))) ? _Vh[(unsigned int)(((((_pvkv) * (_v_rstride))) + (_vd))) + __e] : 0u;
              }
            }
            #endif
          }
        }
        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        bean_cp_async_commit();
        #endif
        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        bean_cp_async_wait<0>();
        #endif
        __syncthreads();
        S_acc_c0[0][0][0] = 0.0f;
        S_acc_c0[0][0][1] = 0.0f;
        S_acc_c0[0][0][2] = 0.0f;
        S_acc_c0[0][0][3] = 0.0f;
        S_acc_c0[0][1][0] = 0.0f;
        S_acc_c0[0][1][1] = 0.0f;
        S_acc_c0[0][1][2] = 0.0f;
        S_acc_c0[0][1][3] = 0.0f;
        S_acc_c0[0][2][0] = 0.0f;
        S_acc_c0[0][2][1] = 0.0f;
        S_acc_c0[0][2][2] = 0.0f;
        S_acc_c0[0][2][3] = 0.0f;
        S_acc_c0[0][3][0] = 0.0f;
        S_acc_c0[0][3][1] = 0.0f;
        S_acc_c0[0][3][2] = 0.0f;
        S_acc_c0[0][3][3] = 0.0f;
        S_acc_c0[0][4][0] = 0.0f;
        S_acc_c0[0][4][1] = 0.0f;
        S_acc_c0[0][4][2] = 0.0f;
        S_acc_c0[0][4][3] = 0.0f;
        S_acc_c0[0][5][0] = 0.0f;
        S_acc_c0[0][5][1] = 0.0f;
        S_acc_c0[0][5][2] = 0.0f;
        S_acc_c0[0][5][3] = 0.0f;
        S_acc_c0[0][6][0] = 0.0f;
        S_acc_c0[0][6][1] = 0.0f;
        S_acc_c0[0][6][2] = 0.0f;
        S_acc_c0[0][6][3] = 0.0f;
        S_acc_c0[0][7][0] = 0.0f;
        S_acc_c0[0][7][1] = 0.0f;
        S_acc_c0[0][7][2] = 0.0f;
        S_acc_c0[0][7][3] = 0.0f;
        #pragma unroll 2
        for (int __ks = 0; __ks < 32; __ks += 16) {
          int __mo = (((wid) * (16))), __no = (0);
        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
          unsigned int __fA[1][4];
          int __kt = (__ks >> 4);
          __fA[0][0] = _q_frag[__kt][0];
          __fA[0][1] = _q_frag[__kt][1];
          __fA[0][2] = _q_frag[__kt][2];
          __fA[0][3] = _q_frag[__kt][3];
          unsigned int __kv[2][4];
          {
            int __rB = __no + (0) * 16 + ((lane >> 4) * 8) + (lane & 7);
            int __k8B = (__ks >> 3) + ((lane >> 3) & 1);
            bean_ldmatrix_x4(__kv[0], &sK_c0[(_k_slot) * 2048 + __rB * 32 + ((__k8B ^ (__rB & 3)) << 3)]);
          }
          #pragma unroll
          for (int __tp = 0; __tp < 4; ++__tp) {
            if (__tp + 1 < 4) {
              {
                int __rB = __no + (__tp + 1) * 16 + ((lane >> 4) * 8) + (lane & 7);
                int __k8B = (__ks >> 3) + ((lane >> 3) & 1);
                bean_ldmatrix_x4(__kv[(__tp + 1) & 1], &sK_c0[(_k_slot) * 2048 + __rB * 32 + ((__k8B ^ (__rB & 3)) << 3)]);
              }
            }
            int __cur = __tp & 1;
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(S_acc_c0[0][2 * __tp][0]), "+f"(S_acc_c0[0][2 * __tp][1]), "+f"(S_acc_c0[0][2 * __tp][2]), "+f"(S_acc_c0[0][2 * __tp][3])
                : "r"(__fA[0][0]), "r"(__fA[0][1]), "r"(__fA[0][2]), "r"(__fA[0][3]), "r"(__kv[__cur][0]), "r"(__kv[__cur][1]));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(S_acc_c0[0][2 * __tp + 1][0]), "+f"(S_acc_c0[0][2 * __tp + 1][1]), "+f"(S_acc_c0[0][2 * __tp + 1][2]), "+f"(S_acc_c0[0][2 * __tp + 1][3])
                : "r"(__fA[0][0]), "r"(__fA[0][1]), "r"(__fA[0][2]), "r"(__fA[0][3]), "r"(__kv[__cur][2]), "r"(__kv[__cur][3]));
          }
        #else
          #pragma unroll
          for (int __kk = 0; __kk < 16; ++__kk) {
            int __k_cur = __ks + __kk;
            float __va0[1], __va1[1], __vb0[8], __vb1[8];
            int __kt = (__ks >> 4);
            int __src_ln = (mg << 2) | ((__kk & 7) >> 1);
            unsigned int __uA0 = __shfl_sync(0xFFFFFFFFu, ((__kk < 8) ? _q_frag[__kt][0] : _q_frag[__kt][2]), __src_ln);
            unsigned int __uA1 = __shfl_sync(0xFFFFFFFFu, ((__kk < 8) ? _q_frag[__kt][1] : _q_frag[__kt][3]), __src_ln);
            __va0[0] = bean_f16_to_f32((unsigned short)((__kk & 1) ? (__uA0 >> 16) : (__uA0 & 0xFFFFu)));
            __va1[0] = bean_f16_to_f32((unsigned short)((__kk & 1) ? (__uA1 >> 16) : (__uA1 & 0xFFFFu)));
            #pragma unroll
            for (int __tn = 0; __tn < 8; ++__tn) {
              int __c0 = __no + __tn * 8 + 2 * mt, __c1 = __c0 + 1;
              __vb0[__tn] = bean_f16_to_f32(sK_c0[(_k_slot) * 2048 + (__c0) * 32 + ((((__k_cur) >> 3) ^ ((__c0) & 3)) << 3) + ((__k_cur) & 7)]);
              __vb1[__tn] = bean_f16_to_f32(sK_c0[(_k_slot) * 2048 + (__c1) * 32 + ((((__k_cur) >> 3) ^ ((__c1) & 3)) << 3) + ((__k_cur) & 7)]);
            }
            #pragma unroll
            for (int __tm = 0; __tm < 1; ++__tm) {
              #pragma unroll
              for (int __tn = 0; __tn < 8; ++__tn) {
                S_acc_c0[__tm][__tn][0] = fmaf(__va0[__tm], __vb0[__tn], S_acc_c0[__tm][__tn][0]);
                S_acc_c0[__tm][__tn][1] = fmaf(__va0[__tm], __vb1[__tn], S_acc_c0[__tm][__tn][1]);
                S_acc_c0[__tm][__tn][2] = fmaf(__va1[__tm], __vb0[__tn], S_acc_c0[__tm][__tn][2]);
                S_acc_c0[__tm][__tn][3] = fmaf(__va1[__tm], __vb1[__tn], S_acc_c0[__tm][__tn][3]);
              }
            }
          }
        #endif
        }
        if (((D) > (32))) {
          int _xqr0 = ((q_base) + (((((wid) * (16))) + (mg))));
          int _xqr1 = ((((q_base) + (((((wid) * (16))) + (mg))))) + (8));
          bool _xq0_ok = ((_xqr0) < (N));
          bool _xq1_ok = ((_xqr1) < (N));
          int _xq0_b = ((_xqr0) * (_q_rstride));
          int _xq1_b = ((_xqr1) * (_q_rstride));
          int _xk_c0 = ((((((c0) + (((mt) * (2))))) * (_k_rstride))) + (0));
          #pragma unroll 1
          for (int _kb = 32; _kb < D; _kb += 1) {
            float _xq0 = ((_xq0_ok) ? (bean_f16_to_f32(_Qh[(unsigned int)(((_xq0_b) + (_kb)))])) : (0.0f));
            float _xq1 = ((_xq1_ok) ? (bean_f16_to_f32(_Qh[(unsigned int)(((_xq1_b) + (_kb)))])) : (0.0f));
            float _xk0 = 0.0f;
            float _xk1 = 0.0f;
            _xk0 = ((((((0) + (((mt) * (2))))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((0) + (((mt) * (2))))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            _xk1 = ((((((((0) + (((mt) * (2))))) + (1))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((((0) + (((mt) * (2))))) + (1))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            S_acc_c0[0][0][0] = fmaf(_xq0, _xk0, S_acc_c0[0][0][0]);
            S_acc_c0[0][0][1] = fmaf(_xq0, _xk1, S_acc_c0[0][0][1]);
            S_acc_c0[0][0][2] = fmaf(_xq1, _xk0, S_acc_c0[0][0][2]);
            S_acc_c0[0][0][3] = fmaf(_xq1, _xk1, S_acc_c0[0][0][3]);
            _xk0 = ((((((8) + (((mt) * (2))))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((8) + (((mt) * (2))))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            _xk1 = ((((((((8) + (((mt) * (2))))) + (1))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((((8) + (((mt) * (2))))) + (1))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            S_acc_c0[0][1][0] = fmaf(_xq0, _xk0, S_acc_c0[0][1][0]);
            S_acc_c0[0][1][1] = fmaf(_xq0, _xk1, S_acc_c0[0][1][1]);
            S_acc_c0[0][1][2] = fmaf(_xq1, _xk0, S_acc_c0[0][1][2]);
            S_acc_c0[0][1][3] = fmaf(_xq1, _xk1, S_acc_c0[0][1][3]);
            _xk0 = ((((((16) + (((mt) * (2))))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((16) + (((mt) * (2))))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            _xk1 = ((((((((16) + (((mt) * (2))))) + (1))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((((16) + (((mt) * (2))))) + (1))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            S_acc_c0[0][2][0] = fmaf(_xq0, _xk0, S_acc_c0[0][2][0]);
            S_acc_c0[0][2][1] = fmaf(_xq0, _xk1, S_acc_c0[0][2][1]);
            S_acc_c0[0][2][2] = fmaf(_xq1, _xk0, S_acc_c0[0][2][2]);
            S_acc_c0[0][2][3] = fmaf(_xq1, _xk1, S_acc_c0[0][2][3]);
            _xk0 = ((((((24) + (((mt) * (2))))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((24) + (((mt) * (2))))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            _xk1 = ((((((((24) + (((mt) * (2))))) + (1))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((((24) + (((mt) * (2))))) + (1))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            S_acc_c0[0][3][0] = fmaf(_xq0, _xk0, S_acc_c0[0][3][0]);
            S_acc_c0[0][3][1] = fmaf(_xq0, _xk1, S_acc_c0[0][3][1]);
            S_acc_c0[0][3][2] = fmaf(_xq1, _xk0, S_acc_c0[0][3][2]);
            S_acc_c0[0][3][3] = fmaf(_xq1, _xk1, S_acc_c0[0][3][3]);
            _xk0 = ((((((32) + (((mt) * (2))))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((32) + (((mt) * (2))))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            _xk1 = ((((((((32) + (((mt) * (2))))) + (1))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((((32) + (((mt) * (2))))) + (1))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            S_acc_c0[0][4][0] = fmaf(_xq0, _xk0, S_acc_c0[0][4][0]);
            S_acc_c0[0][4][1] = fmaf(_xq0, _xk1, S_acc_c0[0][4][1]);
            S_acc_c0[0][4][2] = fmaf(_xq1, _xk0, S_acc_c0[0][4][2]);
            S_acc_c0[0][4][3] = fmaf(_xq1, _xk1, S_acc_c0[0][4][3]);
            _xk0 = ((((((40) + (((mt) * (2))))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((40) + (((mt) * (2))))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            _xk1 = ((((((((40) + (((mt) * (2))))) + (1))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((((40) + (((mt) * (2))))) + (1))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            S_acc_c0[0][5][0] = fmaf(_xq0, _xk0, S_acc_c0[0][5][0]);
            S_acc_c0[0][5][1] = fmaf(_xq0, _xk1, S_acc_c0[0][5][1]);
            S_acc_c0[0][5][2] = fmaf(_xq1, _xk0, S_acc_c0[0][5][2]);
            S_acc_c0[0][5][3] = fmaf(_xq1, _xk1, S_acc_c0[0][5][3]);
            _xk0 = ((((((48) + (((mt) * (2))))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((48) + (((mt) * (2))))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            _xk1 = ((((((((48) + (((mt) * (2))))) + (1))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((((48) + (((mt) * (2))))) + (1))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            S_acc_c0[0][6][0] = fmaf(_xq0, _xk0, S_acc_c0[0][6][0]);
            S_acc_c0[0][6][1] = fmaf(_xq0, _xk1, S_acc_c0[0][6][1]);
            S_acc_c0[0][6][2] = fmaf(_xq1, _xk0, S_acc_c0[0][6][2]);
            S_acc_c0[0][6][3] = fmaf(_xq1, _xk1, S_acc_c0[0][6][3]);
            _xk0 = ((((((56) + (((mt) * (2))))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((56) + (((mt) * (2))))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            _xk1 = ((((((((56) + (((mt) * (2))))) + (1))) < (c_len))) ? (bean_f16_to_f32(_Kh[(unsigned int)(((((sBlk_k[((((56) + (((mt) * (2))))) + (1))]) * (_k_rstride))) + (_kb)))])) : (0.0f));
            S_acc_c0[0][7][0] = fmaf(_xq0, _xk0, S_acc_c0[0][7][0]);
            S_acc_c0[0][7][1] = fmaf(_xq0, _xk1, S_acc_c0[0][7][1]);
            S_acc_c0[0][7][2] = fmaf(_xq1, _xk0, S_acc_c0[0][7][2]);
            S_acc_c0[0][7][3] = fmaf(_xq1, _xk1, S_acc_c0[0][7][3]);
          }
        }
        {
          int _gq_h = ((q_base) + (((((wid) * (16))) + (((mg) + (0))))));
          if (((((_gq_h) < (N))) && (((((0) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][0][0]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (0ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][0][0] = sc;
          } else {
            S_acc_c0[0][0][0] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((1) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][0][1]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (1ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][0][1] = sc;
          } else {
            S_acc_c0[0][0][1] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((8) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][1][0]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (8ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][1][0] = sc;
          } else {
            S_acc_c0[0][1][0] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((9) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][1][1]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (9ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][1][1] = sc;
          } else {
            S_acc_c0[0][1][1] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((16) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][2][0]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (16ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][2][0] = sc;
          } else {
            S_acc_c0[0][2][0] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((17) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][2][1]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (17ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][2][1] = sc;
          } else {
            S_acc_c0[0][2][1] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((24) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][3][0]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (24ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][3][0] = sc;
          } else {
            S_acc_c0[0][3][0] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((25) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][3][1]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (25ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][3][1] = sc;
          } else {
            S_acc_c0[0][3][1] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((32) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][4][0]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (32ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][4][0] = sc;
          } else {
            S_acc_c0[0][4][0] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((33) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][4][1]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (33ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][4][1] = sc;
          } else {
            S_acc_c0[0][4][1] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((40) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][5][0]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (40ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][5][0] = sc;
          } else {
            S_acc_c0[0][5][0] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((41) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][5][1]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (41ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][5][1] = sc;
          } else {
            S_acc_c0[0][5][1] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((48) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][6][0]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (48ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][6][0] = sc;
          } else {
            S_acc_c0[0][6][0] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((49) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][6][1]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (49ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][6][1] = sc;
          } else {
            S_acc_c0[0][6][1] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((56) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][7][0]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (56ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][7][0] = sc;
          } else {
            S_acc_c0[0][7][0] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((57) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][7][1]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (57ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][7][1] = sc;
          } else {
            S_acc_c0[0][7][1] = _neg_inf;
          }
          float _m_loc = S_acc_c0[0][0][0];
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][0][1]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][1][0]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][1][1]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][2][0]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][2][1]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][3][0]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][3][1]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][4][0]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][4][1]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][5][0]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][5][1]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][6][0]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][6][1]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][7][0]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][7][1]);
          #pragma unroll
          for (int __off = 2; __off > 0; __off >>= 1) {
            _m_loc = fmaxf(_m_loc, __shfl_xor_sync(0xffffffffu, _m_loc, __off));
          }
          float _m_old = m_acc[0];
          float _m_new = fmaxf(_m_old, _m_loc);
          float _m_sub = ((((_m_new) > (-1e+38f))) ? (_m_new) : (0.0f));
          float _neg_m_sc = (((-(_m_sub))) * (_s_mult));
          if (((_m_new) > (_m_old))) {
            float _l_old = l_acc[0];
            if (((_l_old) > (0.0f))) {
              float _alpha = expf(((((_m_old) - (_m_sub))) * (_s_mult)));
              l_acc[0] = ((_l_old) * (_alpha));
              O_acc[0][0][0] = ((O_acc[0][0][0]) * (_alpha));
              O_acc[0][0][1] = ((O_acc[0][0][1]) * (_alpha));
              O_acc[0][1][0] = ((O_acc[0][1][0]) * (_alpha));
              O_acc[0][1][1] = ((O_acc[0][1][1]) * (_alpha));
              O_acc[0][2][0] = ((O_acc[0][2][0]) * (_alpha));
              O_acc[0][2][1] = ((O_acc[0][2][1]) * (_alpha));
              O_acc[0][3][0] = ((O_acc[0][3][0]) * (_alpha));
              O_acc[0][3][1] = ((O_acc[0][3][1]) * (_alpha));
            }
            m_acc[0] = _m_new;
          }
          float _l_blk = 0.0f;
          float _p0 = 0.0f;
          float _p1 = 0.0f;
          _p0 = expf(((((S_acc_c0[0][0][0]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][0][1]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][0][0] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][1][0]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][1][1]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][1][0] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][2][0]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][2][1]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][2][0] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][3][0]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][3][1]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][3][0] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][4][0]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][4][1]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][4][0] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][5][0]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][5][1]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][5][0] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][6][0]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][6][1]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][6][0] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][7][0]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][7][1]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][7][0] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          #pragma unroll
          for (int __off = 2; __off > 0; __off >>= 1) {
            _l_blk += __shfl_xor_sync(0xffffffffu, _l_blk, __off);
          }
          l_acc[0] = ((l_acc[0]) + (_l_blk));
        }
        {
          int _gq_h = ((q_base) + (((((wid) * (16))) + (((mg) + (8))))));
          if (((((_gq_h) < (N))) && (((((0) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][0][2]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (0ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][0][2] = sc;
          } else {
            S_acc_c0[0][0][2] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((1) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][0][3]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (1ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][0][3] = sc;
          } else {
            S_acc_c0[0][0][3] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((8) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][1][2]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (8ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][1][2] = sc;
          } else {
            S_acc_c0[0][1][2] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((9) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][1][3]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (9ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][1][3] = sc;
          } else {
            S_acc_c0[0][1][3] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((16) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][2][2]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (16ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][2][2] = sc;
          } else {
            S_acc_c0[0][2][2] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((17) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][2][3]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (17ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][2][3] = sc;
          } else {
            S_acc_c0[0][2][3] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((24) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][3][2]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (24ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][3][2] = sc;
          } else {
            S_acc_c0[0][3][2] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((25) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][3][3]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (25ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][3][3] = sc;
          } else {
            S_acc_c0[0][3][3] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((32) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][4][2]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (32ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][4][2] = sc;
          } else {
            S_acc_c0[0][4][2] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((33) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][4][3]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (33ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][4][3] = sc;
          } else {
            S_acc_c0[0][4][3] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((40) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][5][2]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (40ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][5][2] = sc;
          } else {
            S_acc_c0[0][5][2] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((41) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][5][3]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (41ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][5][3] = sc;
          } else {
            S_acc_c0[0][5][3] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((48) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][6][2]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (48ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][6][2] = sc;
          } else {
            S_acc_c0[0][6][2] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((49) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][6][3]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (49ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][6][3] = sc;
          } else {
            S_acc_c0[0][6][3] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((56) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][7][2]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (56ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][7][2] = sc;
          } else {
            S_acc_c0[0][7][2] = _neg_inf;
          }
          if (((((_gq_h) < (N))) && (((((57) + (((mt) * (2))))) < (c_len))))) {
            float sc = ((((S_acc_c0[0][7][3]) * (eff_scale))) + (((((float)(bean_f16_to_f32(PairBias[(((((((u64)(g) * (u64)(H)) + (u64)(h)) * (u64)(N)) + (u64)(_gq_h)) * (u64)(KB)) + ((u64)(c0) + (57ULL + ((u64)(mt) * 2ULL))))])))) * (0.69314718f))));
            S_acc_c0[0][7][3] = sc;
          } else {
            S_acc_c0[0][7][3] = _neg_inf;
          }
          float _m_loc = S_acc_c0[0][0][2];
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][0][3]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][1][2]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][1][3]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][2][2]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][2][3]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][3][2]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][3][3]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][4][2]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][4][3]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][5][2]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][5][3]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][6][2]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][6][3]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][7][2]);
          _m_loc = fmaxf(_m_loc, S_acc_c0[0][7][3]);
          #pragma unroll
          for (int __off = 2; __off > 0; __off >>= 1) {
            _m_loc = fmaxf(_m_loc, __shfl_xor_sync(0xffffffffu, _m_loc, __off));
          }
          float _m_old = m_acc[1];
          float _m_new = fmaxf(_m_old, _m_loc);
          float _m_sub = ((((_m_new) > (-1e+38f))) ? (_m_new) : (0.0f));
          float _neg_m_sc = (((-(_m_sub))) * (_s_mult));
          if (((_m_new) > (_m_old))) {
            float _l_old = l_acc[1];
            if (((_l_old) > (0.0f))) {
              float _alpha = expf(((((_m_old) - (_m_sub))) * (_s_mult)));
              l_acc[1] = ((_l_old) * (_alpha));
              O_acc[0][0][2] = ((O_acc[0][0][2]) * (_alpha));
              O_acc[0][0][3] = ((O_acc[0][0][3]) * (_alpha));
              O_acc[0][1][2] = ((O_acc[0][1][2]) * (_alpha));
              O_acc[0][1][3] = ((O_acc[0][1][3]) * (_alpha));
              O_acc[0][2][2] = ((O_acc[0][2][2]) * (_alpha));
              O_acc[0][2][3] = ((O_acc[0][2][3]) * (_alpha));
              O_acc[0][3][2] = ((O_acc[0][3][2]) * (_alpha));
              O_acc[0][3][3] = ((O_acc[0][3][3]) * (_alpha));
            }
            m_acc[1] = _m_new;
          }
          float _l_blk = 0.0f;
          float _p0 = 0.0f;
          float _p1 = 0.0f;
          _p0 = expf(((((S_acc_c0[0][0][2]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][0][3]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][0][2] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][1][2]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][1][3]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][1][2] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][2][2]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][2][3]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][2][2] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][3][2]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][3][3]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][3][2] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][4][2]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][4][3]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][4][2] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][5][2]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][5][3]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][5][2] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][6][2]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][6][3]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][6][2] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          _p0 = expf(((((S_acc_c0[0][7][2]) - (_m_sub))) * (_s_mult)));
          _p1 = expf(((((S_acc_c0[0][7][3]) - (_m_sub))) * (_s_mult)));
          _l_blk = ((_l_blk) + (((_p0) + (_p1))));
          S_acc_c0[0][7][2] = __uint_as_float(bean_pack_f16x2(_p0, _p1));
          #pragma unroll
          for (int __off = 2; __off > 0; __off >>= 1) {
            _l_blk += __shfl_xor_sync(0xffffffffu, _l_blk, __off);
          }
          l_acc[1] = ((l_acc[1]) + (_l_blk));
        }
        #pragma unroll 4
        for (int __ks = 0; __ks < 64; __ks += 16) {
          int __mo = (((wid) * (16))), __no = (0);
        #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
          unsigned int __fA[1][4];
          int __kt = (__ks >> 4);
          __fA[0][0] = __float_as_uint(S_acc_c0[0][2 * __kt][0]);
          __fA[0][1] = __float_as_uint(S_acc_c0[0][2 * __kt][2]);
          __fA[0][2] = __float_as_uint(S_acc_c0[0][2 * __kt + 1][0]);
          __fA[0][3] = __float_as_uint(S_acc_c0[0][2 * __kt + 1][2]);
          unsigned int __kv[2][4];
          {
            int __rB = __ks + (lane & 15);
            int __n8B = (__no >> 3) + (0) * 2 + ((lane >> 4) & 1);
            bean_ldmatrix_x4_trans(__kv[0], &sV[__rB * 32 + ((__n8B ^ (__rB & 3)) << 3)]);
          }
          #pragma unroll
          for (int __tp = 0; __tp < 2; ++__tp) {
            if (__tp + 1 < 2) {
              {
                int __rB = __ks + (lane & 15);
                int __n8B = (__no >> 3) + (__tp + 1) * 2 + ((lane >> 4) & 1);
                bean_ldmatrix_x4_trans(__kv[(__tp + 1) & 1], &sV[__rB * 32 + ((__n8B ^ (__rB & 3)) << 3)]);
              }
            }
            int __cur = __tp & 1;
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(O_acc[0][2 * __tp][0]), "+f"(O_acc[0][2 * __tp][1]), "+f"(O_acc[0][2 * __tp][2]), "+f"(O_acc[0][2 * __tp][3])
                : "r"(__fA[0][0]), "r"(__fA[0][1]), "r"(__fA[0][2]), "r"(__fA[0][3]), "r"(__kv[__cur][0]), "r"(__kv[__cur][1]));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(O_acc[0][2 * __tp + 1][0]), "+f"(O_acc[0][2 * __tp + 1][1]), "+f"(O_acc[0][2 * __tp + 1][2]), "+f"(O_acc[0][2 * __tp + 1][3])
                : "r"(__fA[0][0]), "r"(__fA[0][1]), "r"(__fA[0][2]), "r"(__fA[0][3]), "r"(__kv[__cur][2]), "r"(__kv[__cur][3]));
          }
        #else
          #pragma unroll
          for (int __kk = 0; __kk < 16; ++__kk) {
            int __k_cur = __ks + __kk;
            float __va0[1], __va1[1], __vb0[4], __vb1[4];
            int __kt = (__ks >> 4);
            int __src_ln = (mg << 2) | ((__kk & 7) >> 1);
            unsigned int __uA0 = __shfl_sync(0xFFFFFFFFu, ((__kk < 8) ? __float_as_uint(S_acc_c0[0][2 * __kt][0]) : __float_as_uint(S_acc_c0[0][2 * __kt + 1][0])), __src_ln);
            unsigned int __uA1 = __shfl_sync(0xFFFFFFFFu, ((__kk < 8) ? __float_as_uint(S_acc_c0[0][2 * __kt][2]) : __float_as_uint(S_acc_c0[0][2 * __kt + 1][2])), __src_ln);
            __va0[0] = bean_f16_to_f32((unsigned short)((__kk & 1) ? (__uA0 >> 16) : (__uA0 & 0xFFFFu)));
            __va1[0] = bean_f16_to_f32((unsigned short)((__kk & 1) ? (__uA1 >> 16) : (__uA1 & 0xFFFFu)));
            #pragma unroll
            for (int __tn = 0; __tn < 4; ++__tn) {
              int __c0 = __no + __tn * 8 + 2 * mt, __c1 = __c0 + 1;
              __vb0[__tn] = bean_f16_to_f32(sV[(__k_cur) * 32 + ((((__c0) >> 3) ^ ((__k_cur) & 3)) << 3) + ((__c0) & 7)]);
              __vb1[__tn] = bean_f16_to_f32(sV[(__k_cur) * 32 + ((((__c1) >> 3) ^ ((__k_cur) & 3)) << 3) + ((__c1) & 7)]);
            }
            #pragma unroll
            for (int __tm = 0; __tm < 1; ++__tm) {
              #pragma unroll
              for (int __tn = 0; __tn < 4; ++__tn) {
                O_acc[__tm][__tn][0] = fmaf(__va0[__tm], __vb0[__tn], O_acc[__tm][__tn][0]);
                O_acc[__tm][__tn][1] = fmaf(__va0[__tm], __vb1[__tn], O_acc[__tm][__tn][1]);
                O_acc[__tm][__tn][2] = fmaf(__va1[__tm], __vb0[__tn], O_acc[__tm][__tn][2]);
                O_acc[__tm][__tn][3] = fmaf(__va1[__tm], __vb1[__tn], O_acc[__tm][__tn][3]);
              }
            }
          }
        #endif
        }
        __syncthreads();
      }
    }
    {
      int _gq_out = ((q_base) + (((((wid) * (16))) + (((mg) + (0))))));
      if (((_gq_out) < (N))) {
        if (((((d0) + (((0) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (0ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (0ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[0]) > (0.0f))) ? (((((O_acc[0][0][0]) / (l_acc[0]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((1) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (1ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (1ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[0]) > (0.0f))) ? (((((O_acc[0][0][1]) / (l_acc[0]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((8) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (8ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (8ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[0]) > (0.0f))) ? (((((O_acc[0][1][0]) / (l_acc[0]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((9) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (9ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (9ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[0]) > (0.0f))) ? (((((O_acc[0][1][1]) / (l_acc[0]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((16) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (16ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (16ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[0]) > (0.0f))) ? (((((O_acc[0][2][0]) / (l_acc[0]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((17) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (17ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (17ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[0]) > (0.0f))) ? (((((O_acc[0][2][1]) / (l_acc[0]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((24) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (24ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (24ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[0]) > (0.0f))) ? (((((O_acc[0][3][0]) / (l_acc[0]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((25) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (25ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (25ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[0]) > (0.0f))) ? (((((O_acc[0][3][1]) / (l_acc[0]))) * (sig))) : (0.0f)))));
        }
      }
    }
    {
      int _gq_out = ((q_base) + (((((wid) * (16))) + (((mg) + (8))))));
      if (((_gq_out) < (N))) {
        if (((((d0) + (((0) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (0ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (0ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[1]) > (0.0f))) ? (((((O_acc[0][0][2]) / (l_acc[1]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((1) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (1ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (1ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[1]) > (0.0f))) ? (((((O_acc[0][0][3]) / (l_acc[1]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((8) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (8ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (8ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[1]) > (0.0f))) ? (((((O_acc[0][1][2]) / (l_acc[1]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((9) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (9ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (9ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[1]) > (0.0f))) ? (((((O_acc[0][1][3]) / (l_acc[1]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((16) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (16ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (16ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[1]) > (0.0f))) ? (((((O_acc[0][2][2]) / (l_acc[1]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((17) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (17ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (17ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[1]) > (0.0f))) ? (((((O_acc[0][2][3]) / (l_acc[1]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((24) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (24ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (24ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[1]) > (0.0f))) ? (((((O_acc[0][3][2]) / (l_acc[1]))) * (sig))) : (0.0f)))));
        }
        if (((((d0) + (((25) + (((mt) * (2))))))) < (D))) {
          float gv = ((float)(bean_f16_to_f32(QKVg[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(FH)) + (u64)(hg)) * (u64)(D)) + ((u64)(d0) + (25ULL + ((u64)(mt) * 2ULL))))])));
          float sig = ((1.0f) / (((1.0f) + (expf((-(gv)))))));
          O[(((((((u64)(b) * (u64)(N)) + (u64)(_gq_out)) * (u64)(H)) + (u64)(h)) * (u64)(D)) + ((u64)(d0) + (25ULL + ((u64)(mt) * 2ULL))))] = bean_f32_to_f16(bean_f16_to_f32(bean_f32_to_f16(((((l_acc[1]) > (0.0f))) ? (((((O_acc[0][3][3]) / (l_acc[1]))) * (sig))) : (0.0f)))));
        }
      }
    }
  }
#else
  (void)QKVg; (void)PairBias; (void)BlkIdx; (void)eff_scale; (void)O;
  (void)B; (void)N; (void)FH; (void)D; (void)G; (void)H; (void)KB; (void)NQ_BLK; (void)NK_BLK;
#endif
}
}  // namespace bean_emitted
#pragma nv_diag_default 177

bool ready() {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, bean_emitted::pf_tri_dqkvg_cbias_rb8_bk8) != cudaSuccess || a.ptxVersion < 80) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

void launch(const half* qkvg, const half* bias, int stride, half* out,
            int n, size_t rows, float scale, void* metaBuf, half* biasSelBuf, cudaStream_t stream) {
  const int B = (int)rows;
  const int G = (int)groups(rows);
  const int nqBlk = (n + QB - 1) / QB;
  const int nkBlk = (n + BK - 1) / BK;

  const MetaLayout m = layout(n, rows);
  char* base = static_cast<char*>(metaBuf);
  float* Q_blk = reinterpret_cast<float*>(base + m.offQblk);
  float* q_rad = reinterpret_cast<float*>(base + m.offQrad);
  float* K_blk = reinterpret_cast<float*>(base + m.offKblk);
  float* k_rad = reinterpret_cast<float*>(base + m.offKrad);
  float* b_lse = reinterpret_cast<float*>(base + m.offBlse);
  float* b_mean = reinterpret_cast<float*>(base + m.offBmean);
  float* b_pm = reinterpret_cast<float*>(base + m.offBpm);
  int32_t* BlkIdx = reinterpret_cast<int32_t*>(base + m.offBidx);

#if LF_SPARSE_GRID80_SHARED_BIAS
  shared_bias_mass_k<<<dim3((unsigned)n, HEADS), (nkBlk + 31) / 32 * 32, 0, stream>>>(
      bias, b_pm, n, stride, nkBlk);
#else
  pool_direct_qkvg_k<QB, false><<<dim3((unsigned)((nqBlk + 3) / 4), (unsigned)(G * HEADS)), 128, 0, stream>>>(
      qkvg, Q_blk, q_rad, B, n, G, nqBlk, 0);
  pool_direct_qkvg_k<BK, true><<<dim3((unsigned)((nkBlk + 3) / 4), (unsigned)(G * HEADS)), 128, 0, stream>>>(
      qkvg, K_blk, k_rad, B, n, G, nkBlk, 4);
  agg_bias_evolved_k<BK><<<dim3((unsigned)nqBlk, (unsigned)HEADS), 128, 0, stream>>>(
      bias, b_lse, b_mean, b_pm, n, stride, nqBlk, nkBlk);
#endif
  evolved_topk_gather_bias_k<BK><<<dim3((unsigned)nqBlk, (unsigned)(G * HEADS)), 128, 0, stream>>>(
      Q_blk, q_rad, K_blk, k_rad, b_lse, b_mean, b_pm, bias, BlkIdx, biasSelBuf,
      n, stride, nqBlk, nkBlk, scale);

  // Bean clamps both gather indices to G - 1, so G = 1 broadcasts the same
  // table to every outer row while retaining the original B rows of QKVg.
  const dim3 beanGrid((unsigned)((n + 31) / 32), (unsigned)(HEADS * B), 1u);
  bean_emitted::pf_tri_dqkvg_cbias_rb8_bk8<<<beanGrid, 64, SMEM_BYTES, stream>>>(
      reinterpret_cast<const unsigned short*>(qkvg),
      reinterpret_cast<const unsigned short*>(biasSelBuf),
      BlkIdx,
      scale,
      reinterpret_cast<unsigned short*>(out),
      B, n, 16, D_HEAD, G, HEADS, K_KEEP, nqBlk, NK_KEEP);
}

}  // namespace sparsegrid80
#endif
