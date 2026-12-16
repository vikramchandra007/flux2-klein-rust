// Shenzhen stills engine - GPU kernels, written from scratch.
// bf16 tensor-core matrix multiply (mma.sync m16n8k16), flash attention, norms, rotary embeddings,
// implicit-GEMM 3x3 convolutions and group norm for the image decoder.
// Compiled to PTX by ptxgen (NVRTC, build time only) and embedded in stills.exe; the driver JITs it.
// No CUDA headers are used: bf16 values are handled as raw 16-bit patterns.

typedef unsigned short bf16_t;
typedef unsigned int u32;
typedef unsigned long long u64;
typedef long long i64;

#define DEV __device__ __forceinline__
#define NEG_INF __int_as_float(0xff800000)

DEV float bf2f(u32 h) { return __uint_as_float((h & 0xffffu) << 16); }
DEV bf16_t f2bf(float f) { unsigned short r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }
DEV u32 pack2(float lo, float hi) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
DEV float rbf(float f) { return bf2f(f2bf(f)); }  // round through bf16 (to mimic bf16 arithmetic)
DEV float silu_f(float x) { return x / (1.f + __expf(-x)); }

DEV u32 smem_u32(const void* p) { u64 a; asm("cvta.to.shared.u64 %0, %1;" : "=l"(a) : "l"(p)); return (u32)a; }
DEV void cp16(u32 dst, const void* src, bool pred) {
  int n = pred ? 16 : 0;  // n = 0 zero-fills the destination
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(n));
}
DEV void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> DEV void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
DEV void ldsm4(u32 a, u32& r0, u32& r1, u32& r2, u32& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
DEV void ldsm4t(u32 a, u32& r0, u32& r1, u32& r2, u32& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
DEV void mma16816(float* c, const u32* a, u32 b0, u32 b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

DEV float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
DEV float warp_max(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
// Sum over a 256-thread block; every thread gets the total.
DEV float block_sum256(float v) {
  __shared__ float sh[8];
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  v = warp_sum(v);
  __syncthreads();
  if (l == 0) sh[w] = v;
  __syncthreads();
  return warp_sum(l < 8 ? sh[l] : 0.f);
}
DEV float block_max256(float v) {
  __shared__ float sh[8];
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  v = warp_max(v);
  __syncthreads();
  if (l == 0) sh[w] = v;
  __syncthreads();
  return warp_max(l < 8 ? sh[l] : NEG_INF);
}

// ---------------------------------------------------------------------------------------------------------------
// Matrix multiply  C[M,N] = A[M,K] * B[N,K]^T  (+ epilogue). A and B are bf16 with K contiguous (B = a PyTorch
// Linear weight [out, in]). Block tile 128x128x32, 8 warps of 64x32, 3-stage cp.async pipeline, ldmatrix, fp32 accum.
// Requires K % 32 == 0, lda/ldb multiples of 8 and 16-byte aligned base pointers.
// ---------------------------------------------------------------------------------------------------------------
#define GBM 128
#define GBN 128
#define GBK 32
#define GST 3

#define EPI_F32 0       // C(f32)  = acc + bias
#define EPI_BF16 1      // C(bf16) = acc + bias
#define EPI_RESID 2     // C(f32) += gate * (acc + bias)          (residual stream update, gate optional)
#define EPI_BF16_RES 3  // C(bf16) = acc + bias + R(bf16)          (decoder residual connections)

DEV int swz(int row, int kc) { return row * GBK + ((kc ^ ((row >> 1) & 3)) << 3); }

struct ALin {  // plain row-major A
  const bf16_t* p0;
  const bf16_t* p1;
  bool ok0, ok1;
  DEV const bf16_t* src(int w, int kt, bool& ok) const {
    ok = w ? ok1 : ok0;
    return (w ? p1 : p0) + kt * GBK;
  }
};

struct AConv {  // implicit im2col of a 3x3 convolution over an NHWC image (optionally 2x nearest-upsampled first)
  const bf16_t* X;
  int Win, Cin, Hv, Wv, stride, pt, pl, up, lc;
  int oy0, ox0, oy1, ox1;
  bool ok0, ok1;
  DEV const bf16_t* src(int w, int kt, bool& ok) const {
    const int k0 = kt * GBK;
    const int tap = k0 / Cin;
    const int ci = k0 - tap * Cin + lc * 8;
    const int ky = tap / 3, kx = tap - ky * 3;
    const int iy = (w ? oy1 : oy0) * stride + ky - pt, ix = (w ? ox1 : ox0) * stride + kx - pl;
    ok = (w ? ok1 : ok0) && iy >= 0 && iy < Hv && ix >= 0 && ix < Wv;
    if (!ok) return X;
    return X + ((i64)(iy >> up) * Win + (ix >> up)) * Cin + ci;
  }
};

template <class LA>
DEV void gemm_body(const LA& la, const bf16_t* __restrict__ B, i64 ldb, char* __restrict__ C, i64 ldc,
                   const float* __restrict__ bias, const float* __restrict__ gate, const bf16_t* __restrict__ R,
                   int M, int N, int K, int mode, int bm, int bn) {
  __shared__ __align__(128) bf16_t smA[GST][GBM * GBK];
  __shared__ __align__(128) bf16_t smB[GST][GBN * GBK];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp >> 2, wn = warp & 3;
  const int lr = tid >> 2, lc = tid & 3;
  const bool bok0 = bn + lr < N, bok1 = bn + lr + 64 < N;
  const bf16_t* gB0 = B + (i64)(bok0 ? bn + lr : 0) * ldb + lc * 8;
  const bf16_t* gB1 = B + (i64)(bok1 ? bn + lr + 64 : 0) * ldb + lc * 8;
  const int s0 = swz(lr, lc), s1 = swz(lr + 64, lc);

  auto load = [&](int st, int kt) {
    bool ok;
    const bf16_t* a0 = la.src(0, kt, ok);
    cp16(smem_u32(&smA[st][s0]), a0, ok);
    const bf16_t* a1 = la.src(1, kt, ok);
    cp16(smem_u32(&smA[st][s1]), a1, ok);
    cp16(smem_u32(&smB[st][s0]), gB0 + kt * GBK, bok0);
    cp16(smem_u32(&smB[st][s1]), gB1 + kt * GBK, bok1);
  };

  float acc[4][4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;

  const int KT = K / GBK;
#pragma unroll
  for (int s = 0; s < GST - 1; ++s) {
    if (s < KT) load(s, s);
    cp_commit();
  }
  const int mi = lane >> 3, ri = lane & 7;
  for (int kt = 0; kt < KT; ++kt) {
    cp_wait<GST - 2>();
    __syncthreads();
    {
      const int nk = kt + GST - 1;
      if (nk < KT) load(nk % GST, nk);
      cp_commit();
    }
    const bf16_t* sa = smA[kt % GST];
    const bf16_t* sb = smB[kt % GST];
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      u32 af[4][4], bfr[4][2];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int row = wm * 64 + i * 16 + (mi & 1) * 8 + ri;
        ldsm4(smem_u32(sa + swz(row, kk * 2 + (mi >> 1))), af[i][0], af[i][1], af[i][2], af[i][3]);
      }
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int row = wn * 32 + p * 16 + (mi >> 1) * 8 + ri;
        ldsm4(smem_u32(sb + swz(row, kk * 2 + (mi & 1))), bfr[2 * p][0], bfr[2 * p][1], bfr[2 * p + 1][0], bfr[2 * p + 1][1]);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) mma16816(acc[i][j], af[i], bfr[j][0], bfr[j][1]);
    }
  }
  cp_wait<0>();

  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        const int row = bm + wm * 64 + i * 16 + g + hr * 8;
        const int col = bn + wn * 32 + j * 8 + t * 2;
        if (row >= M) continue;
        float v0 = acc[i][j][hr * 2], v1 = acc[i][j][hr * 2 + 1];
        const bool ok0 = col < N, ok1 = col + 1 < N;
        if (bias) {
          if (ok0) v0 += bias[col];
          if (ok1) v1 += bias[col + 1];
        }
        const i64 o = (i64)row * ldc + col;
        if (mode == EPI_F32) {
          float* c = (float*)C;
          if (ok0) c[o] = v0;
          if (ok1) c[o + 1] = v1;
        } else if (mode == EPI_BF16) {
          bf16_t* c = (bf16_t*)C;
          if (ok1 && !(o & 1)) {
            *(u32*)(c + o) = pack2(v0, v1);
          } else {
            if (ok0) c[o] = f2bf(v0);
            if (ok1) c[o + 1] = f2bf(v1);
          }
        } else if (mode == EPI_RESID) {
          float* c = (float*)C;
          if (ok0) c[o] += (gate ? gate[col] : 1.f) * v0;
          if (ok1) c[o + 1] += (gate ? gate[col + 1] : 1.f) * v1;
        } else {  // EPI_BF16_RES
          bf16_t* c = (bf16_t*)C;
          if (ok0) c[o] = f2bf(v0 + bf2f(R[o]));
          if (ok1) c[o + 1] = f2bf(v1 + bf2f(R[o + 1]));
        }
      }
}

// Batched over blockIdx.z with element strides sA, sB, sC.
extern "C" __global__ void __launch_bounds__(256, 2)
    gemm_bf16(const bf16_t* __restrict__ A, i64 lda, const bf16_t* __restrict__ B, i64 ldb, void* __restrict__ C,
              i64 ldc, const float* __restrict__ bias, const float* __restrict__ gate, const bf16_t* __restrict__ R,
              int M, int N, int K, int mode, i64 sA, i64 sB, i64 sC) {
  const int tid = threadIdx.x, lr = tid >> 2, lc = tid & 3;
  // Grouped tile order: 8 row tiles sweep across the columns together, so each weight tile is fetched from memory
  // once and reused from the L2 cache by all 8 (matters when the weight matrix is bigger than L2).
  const int nn = gridDim.x, nm = gridDim.y;
  const int bid = blockIdx.y * nn + blockIdx.x;
  const int grp = bid / (8 * nn);
  const int m0 = grp * 8;
  const int gm = min(nm - m0, 8);
  const int in_grp = bid - grp * 8 * nn;
  const int bm = (m0 + in_grp % gm) * GBM, bn = (in_grp / gm) * GBN, z = blockIdx.z;
  A += z * sA;
  B += z * sB;
  const int esz = (mode == EPI_BF16 || mode == EPI_BF16_RES) ? 2 : 4;
  char* Cz = (char*)C + z * sC * esz;
  if (R) R += z * sC;
  ALin la;
  la.ok0 = bm + lr < M;
  la.ok1 = bm + lr + 64 < M;
  la.p0 = A + (i64)(la.ok0 ? bm + lr : 0) * lda + lc * 8;
  la.p1 = A + (i64)(la.ok1 ? bm + lr + 64 : 0) * lda + lc * 8;
  gemm_body(la, B, ldb, Cz, ldc, bias, gate, R, M, N, K, mode, bm, bn);
}

// 3x3 convolution as an implicit GEMM. X: NHWC bf16 [Hin][Win][Cin] (Cin % 32 == 0); Wt: [Cout][3][3][Cin];
// Y: NHWC bf16 [Hout][Wout][Cout]. up = 1 convolves the 2x nearest-upsampled image (Upsample2D + conv in one pass).
// Padding: pt/pl top/left; bottom/right padding is implicit (out-of-range taps read zero).
extern "C" __global__ void __launch_bounds__(256, 2)
    conv3x3_bf16(const bf16_t* __restrict__ X, int Hin, int Win, int Cin, int Hout, int Wout, int stride, int pt,
                 int pl, int up, const bf16_t* __restrict__ Wt, bf16_t* __restrict__ Y, const float* __restrict__ bias,
                 const bf16_t* __restrict__ R, int Cout) {
  const int tid = threadIdx.x, lr = tid >> 2, lc = tid & 3;
  const int M = Hout * Wout, K = 9 * Cin;
  const int bm = blockIdx.y * GBM, bn = blockIdx.x * GBN;
  AConv la;
  la.X = X;
  la.Win = Win;
  la.Cin = Cin;
  la.Hv = up ? 2 * Hin : Hin;
  la.Wv = up ? 2 * Win : Win;
  la.stride = stride;
  la.pt = pt;
  la.pl = pl;
  la.up = up;
  la.lc = lc;
  const int p0 = bm + lr, p1 = bm + lr + 64;
  la.ok0 = p0 < M;
  la.ok1 = p1 < M;
  la.oy0 = p0 / Wout;
  la.ox0 = p0 - la.oy0 * Wout;
  la.oy1 = p1 / Wout;
  la.ox1 = p1 - la.oy1 * Wout;
  gemm_body(la, Wt, K, (char*)Y, Cout, bias, nullptr, R, M, Cout, K, R ? EPI_BF16_RES : EPI_BF16, bm, bn);
}

// ---------------------------------------------------------------------------------------------------------------
// Flash attention, head dim 128 (FlashAttention-2 style, online softmax, nothing of size L x L is stored).
// Q: [H][Lq][128], K/V: [Hkv][Lk][128] bf16 head-major; O: [Lq][H*128] bf16 (row stride ldo).
// Grouped-query attention: head h reads kv head h / (H / Hkv). causal: key j <= query i. Keys >= kv_valid ignored.
// Block: 4 warps, 64 queries (16 per warp); key/value tiles of 64.
// ---------------------------------------------------------------------------------------------------------------
DEV int swz128(int row, int ch) { return row * 128 + ((ch ^ (row & 7)) << 3); }

extern "C" __global__ void __launch_bounds__(128)
    flash_attn_d128(const bf16_t* __restrict__ Q, const bf16_t* __restrict__ K, const bf16_t* __restrict__ V,
                    bf16_t* __restrict__ O, int H, int Hkv, int Lq, int Lk, i64 ldo, int causal, int kv_valid,
                    float scale_log2) {
  __shared__ __align__(128) bf16_t sQ[64 * 128];
  __shared__ __align__(128) bf16_t sK[64 * 128];
  __shared__ __align__(128) bf16_t sV[64 * 128];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int h = blockIdx.y, hk = h / (H / Hkv);
  const int q0 = blockIdx.x * 64;
  const bf16_t* Qh = Q + (i64)h * Lq * 128;
  const bf16_t* Kh = K + (i64)hk * Lk * 128;
  const bf16_t* Vh = V + (i64)hk * Lk * 128;
  const int kvlim = min(kv_valid, Lk);
  int nt = (kvlim + 63) / 64;
  if (causal) nt = min(nt, (q0 + 63) / 64 + 1);

  auto load_tile = [&](bf16_t* s, const bf16_t* gsrc, int row0, int rows) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int c = tid + i * 128, r = c >> 4, ch = c & 15;
      const int gr = row0 + r;
      const bool ok = gr < rows;
      cp16(smem_u32(s + swz128(r, ch)), gsrc + (i64)(ok ? gr : 0) * 128 + ch * 8, ok);
    }
  };

  const int mi = lane >> 3, ri = lane & 7, g = lane >> 2, t = lane & 3;
  const int rlo = q0 + warp * 16 + g, rhi = rlo + 8;
  u32 qf[8][4];
  float oacc[16][4];
#pragma unroll
  for (int d = 0; d < 16; ++d)
#pragma unroll
    for (int e = 0; e < 4; ++e) oacc[d][e] = 0.f;
  float m_lo = NEG_INF, m_hi = NEG_INF, l_lo = 0.f, l_hi = 0.f;

  load_tile(sQ, Qh, q0, Lq);
  if (nt > 0) load_tile(sK, Kh, 0, Lk);
  cp_commit();

  for (int j = 0; j < nt; ++j) {
    load_tile(sV, Vh, j * 64, Lk);
    cp_commit();
    cp_wait<1>();  // Q and K_j have landed
    __syncthreads();
    if (j == 0) {
#pragma unroll
      for (int kc = 0; kc < 8; ++kc) {
        const int row = warp * 16 + (mi & 1) * 8 + ri;
        ldsm4(smem_u32(sQ + swz128(row, kc * 2 + (mi >> 1))), qf[kc][0], qf[kc][1], qf[kc][2], qf[kc][3]);
      }
    }
    // S = Q K^T  (16 x 64 per warp)
    float sacc[8][4];
#pragma unroll
    for (int n = 0; n < 8; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) sacc[n][e] = 0.f;
#pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        u32 b0, b1, b2, b3;
        const int row = p * 16 + (mi >> 1) * 8 + ri;
        ldsm4(smem_u32(sK + swz128(row, kc * 2 + (mi & 1))), b0, b1, b2, b3);
        mma16816(sacc[2 * p], qf[kc], b0, b1);
        mma16816(sacc[2 * p + 1], qf[kc], b2, b3);
      }
    }
    __syncthreads();  // everyone is done with K_j
    if (j + 1 < nt) load_tile(sK, Kh, (j + 1) * 64, Lk);
    cp_commit();

    // online softmax (scores in log2 units)
    const int kv0 = j * 64;
    float mx_lo = NEG_INF, mx_hi = NEG_INF;
#pragma unroll
    for (int n = 0; n < 8; ++n)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int kidx = kv0 + n * 8 + 2 * t + e;
        const bool okk = kidx < kvlim;
        float slo = sacc[n][e] * scale_log2, shi = sacc[n][2 + e] * scale_log2;
        if (!okk || (causal && kidx > rlo)) slo = NEG_INF;
        if (!okk || (causal && kidx > rhi)) shi = NEG_INF;
        sacc[n][e] = slo;
        sacc[n][2 + e] = shi;
        mx_lo = fmaxf(mx_lo, slo);
        mx_hi = fmaxf(mx_hi, shi);
      }
    mx_lo = fmaxf(mx_lo, __shfl_xor_sync(0xffffffffu, mx_lo, 1));
    mx_lo = fmaxf(mx_lo, __shfl_xor_sync(0xffffffffu, mx_lo, 2));
    mx_hi = fmaxf(mx_hi, __shfl_xor_sync(0xffffffffu, mx_hi, 1));
    mx_hi = fmaxf(mx_hi, __shfl_xor_sync(0xffffffffu, mx_hi, 2));
    const float mn_lo = fmaxf(m_lo, mx_lo), mn_hi = fmaxf(m_hi, mx_hi);
    const float b_lo = (mn_lo == NEG_INF) ? 0.f : mn_lo, b_hi = (mn_hi == NEG_INF) ? 0.f : mn_hi;
    const float al_lo = exp2f(m_lo - b_lo), al_hi = exp2f(m_hi - b_hi);
    float rs_lo = 0.f, rs_hi = 0.f;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      sacc[n][0] = exp2f(sacc[n][0] - b_lo);
      sacc[n][1] = exp2f(sacc[n][1] - b_lo);
      sacc[n][2] = exp2f(sacc[n][2] - b_hi);
      sacc[n][3] = exp2f(sacc[n][3] - b_hi);
      rs_lo += sacc[n][0] + sacc[n][1];
      rs_hi += sacc[n][2] + sacc[n][3];
    }
    l_lo = l_lo * al_lo + rs_lo;
    l_hi = l_hi * al_hi + rs_hi;
    m_lo = mn_lo;
    m_hi = mn_hi;
#pragma unroll
    for (int d = 0; d < 16; ++d) {
      oacc[d][0] *= al_lo;
      oacc[d][1] *= al_lo;
      oacc[d][2] *= al_hi;
      oacc[d][3] *= al_hi;
    }

    cp_wait<1>();  // V_j has landed
    __syncthreads();
    // O += P V
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
      u32 pa[4];
      pa[0] = pack2(sacc[2 * kc][0], sacc[2 * kc][1]);
      pa[1] = pack2(sacc[2 * kc][2], sacc[2 * kc][3]);
      pa[2] = pack2(sacc[2 * kc + 1][0], sacc[2 * kc + 1][1]);
      pa[3] = pack2(sacc[2 * kc + 1][2], sacc[2 * kc + 1][3]);
#pragma unroll
      for (int pd = 0; pd < 8; ++pd) {
        u32 b0, b1, b2, b3;
        const int row = kc * 16 + (mi & 1) * 8 + ri;
        ldsm4t(smem_u32(sV + swz128(row, pd * 2 + (mi >> 1))), b0, b1, b2, b3);
        mma16816(oacc[2 * pd], pa, b0, b1);
        mma16816(oacc[2 * pd + 1], pa, b2, b3);
      }
    }
    __syncthreads();  // everyone is done with V_j
  }
  cp_wait<0>();

  l_lo += __shfl_xor_sync(0xffffffffu, l_lo, 1);
  l_lo += __shfl_xor_sync(0xffffffffu, l_lo, 2);
  l_hi += __shfl_xor_sync(0xffffffffu, l_hi, 1);
  l_hi += __shfl_xor_sync(0xffffffffu, l_hi, 2);
  const float inv_lo = l_lo > 0.f ? 1.f / l_lo : 0.f, inv_hi = l_hi > 0.f ? 1.f / l_hi : 0.f;
#pragma unroll
  for (int d = 0; d < 16; ++d) {
    const int col = h * 128 + d * 8 + 2 * t;
    if (rlo < Lq) *(u32*)(O + (i64)rlo * ldo + col) = pack2(oacc[d][0] * inv_lo, oacc[d][1] * inv_lo);
    if (rhi < Lq) *(u32*)(O + (i64)rhi * ldo + col) = pack2(oacc[d][2] * inv_hi, oacc[d][3] * inv_hi);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Row-wise kernels (one 256-thread block per row)
// ---------------------------------------------------------------------------------------------------------------

// LayerNorm without affine, then modulation: y = bf16( (x - mean) * rstd * (1 + scale[c]) + shift[c] ).
// shift/scale may be null (plain LayerNorm). x is f32.
extern "C" __global__ void __launch_bounds__(256)
    ln_mod(const float* __restrict__ x, i64 ldx, bf16_t* __restrict__ y, i64 ldy, const float* __restrict__ shift,
           const float* __restrict__ scale, int C, float eps) {
  const float* xr = x + (i64)blockIdx.x * ldx;
  bf16_t* yr = y + (i64)blockIdx.x * ldy;
  float s = 0.f;
  for (int c = threadIdx.x; c < C; c += 256) s += xr[c];
  const float mean = block_sum256(s) / C;
  float q = 0.f;
  for (int c = threadIdx.x; c < C; c += 256) {
    const float d = xr[c] - mean;
    q += d * d;
  }
  const float rstd = rsqrtf(block_sum256(q) / C + eps);
  for (int c = threadIdx.x; c < C; c += 256) {
    float v = (xr[c] - mean) * rstd;
    if (scale) v = v * (1.f + scale[c]) + shift[c];
    yr[c] = f2bf(v);
  }
}

// Qwen3RMSNorm: y = bf16( w * bf16(x * rstd) ), x f32.
extern "C" __global__ void __launch_bounds__(256)
    rms_norm(const float* __restrict__ x, i64 ldx, bf16_t* __restrict__ y, i64 ldy, const bf16_t* __restrict__ w,
             int C, float eps) {
  const float* xr = x + (i64)blockIdx.x * ldx;
  bf16_t* yr = y + (i64)blockIdx.x * ldy;
  float q = 0.f;
  for (int c = threadIdx.x; c < C; c += 256) q += xr[c] * xr[c];
  const float rstd = rsqrtf(block_sum256(q) / C + eps);
  for (int c = threadIdx.x; c < C; c += 256) yr[c] = f2bf(bf2f(w[c]) * rbf(xr[c] * rstd));
}

// Row softmax: P = bf16( exp(s*scale - max) / sum ), S f32.
extern "C" __global__ void __launch_bounds__(256)
    softmax_rows(const float* __restrict__ S, i64 lds, bf16_t* __restrict__ P, i64 ldp, int n, float scale) {
  const float* sr = S + (i64)blockIdx.x * lds;
  bf16_t* pr = P + (i64)blockIdx.x * ldp;
  float m = NEG_INF;
  for (int j = threadIdx.x; j < n; j += 256) m = fmaxf(m, sr[j] * scale);
  m = block_max256(m);
  float s = 0.f;
  for (int j = threadIdx.x; j < n; j += 256) s += __expf(sr[j] * scale - m);
  const float inv = 1.f / block_sum256(s);
  for (int j = threadIdx.x; j < n; j += 256) pr[j] = f2bf(__expf(sr[j] * scale - m) * inv);
}

// ---------------------------------------------------------------------------------------------------------------
// Attention input preparation: one warp per (token, head). q and k heads get a per-head RMSNorm (with weight) and
// rotary position embedding; v heads are copied. Output is head-major [heads][S][128] for flash_attn_d128.
// in: bf16 rows [S][ld]; q head h at column qoff + 128h, k at koff + 128h, v at voff + 128h.
// cosT/sinT: f32 [S][128]. mode 0 = interleaved pairs (FLUX), 1 = rotate-half (Qwen).
// Rows r < split use (wq0, wk0), the rest (wq1, wk1)  (FLUX text vs image tokens).
// rnd bit 0: norm rounded twice like PyTorch's unfused code, w * bf16(x * rstd); otherwise once, bf16(x * rstd * w).
// rnd bit 1: rotary products rounded to bf16 like Qwen3's bf16 code; otherwise computed in f32 (FLUX).
// ---------------------------------------------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256)
    qk_prep(const bf16_t* __restrict__ in, i64 ld, int qoff, int koff, int voff, int S, int Hq, int Hkv,
            const bf16_t* __restrict__ wq0, const bf16_t* __restrict__ wk0, const bf16_t* __restrict__ wq1,
            const bf16_t* __restrict__ wk1, int split, const float* __restrict__ cosT, const float* __restrict__ sinT,
            int mode, int rnd, float eps, bf16_t* __restrict__ Qo, bf16_t* __restrict__ Ko, bf16_t* __restrict__ Vo) {
  const int slots = Hq + 2 * Hkv;
  const i64 gw = (i64)blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (gw >= (i64)S * slots) return;
  const int r = (int)(gw / slots), s = (int)(gw - (i64)r * slots);
  const bf16_t* src;
  bf16_t* dst;
  const bf16_t* w = nullptr;
  if (s < Hq) {
    src = in + (i64)r * ld + qoff + s * 128;
    dst = Qo + ((i64)s * S + r) * 128;
    w = r < split ? wq0 : wq1;
  } else if (s < Hq + Hkv) {
    const int hh = s - Hq;
    src = in + (i64)r * ld + koff + hh * 128;
    dst = Ko + ((i64)hh * S + r) * 128;
    w = r < split ? wk0 : wk1;
  } else {
    const int hh = s - Hq - Hkv;
    src = in + (i64)r * ld + voff + hh * 128;
    dst = Vo + ((i64)hh * S + r) * 128;
  }
  const uint2 raw = *(const uint2*)(src + 4 * lane);
  if (!w) {
    *(uint2*)(dst + 4 * lane) = raw;
    return;
  }
  float x[4] = {bf2f(raw.x), bf2f(raw.x >> 16), bf2f(raw.y), bf2f(raw.y >> 16)};
  const float ss = warp_sum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]);
  const float rstd = rsqrtf(ss * (1.f / 128.f) + eps);
  const bool dbl = rnd & 1, rope_bf = rnd & 2;
  float n[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float wi = bf2f(w[4 * lane + i]);
    n[i] = dbl ? rbf(wi * rbf(x[i] * rstd)) : rbf(x[i] * rstd * wi);
  }
  const float* cr = cosT + (i64)r * 128 + 4 * lane;
  const float* sr = sinT + (i64)r * 128 + 4 * lane;
  float o[4];
  if (mode == 0) {
    o[0] = n[0] * cr[0] - n[1] * sr[0];
    o[1] = n[1] * cr[1] + n[0] * sr[1];
    o[2] = n[2] * cr[2] - n[3] * sr[2];
    o[3] = n[3] * cr[3] + n[2] * sr[3];
  } else {
    const bool lo = lane < 16;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float p = __shfl_xor_sync(0xffffffffu, n[i], 16);
      const float rot = lo ? -p : p;
      o[i] = rope_bf ? rbf(rbf(n[i] * cr[i]) + rbf(rot * sr[i])) : n[i] * cr[i] + rot * sr[i];
    }
  }
  uint2 ov;
  ov.x = pack2(o[0], o[1]);
  ov.y = pack2(o[2], o[3]);
  *(uint2*)(dst + 4 * lane) = ov;
}

// SwiGLU: y[r][j] = bf16( bf16(silu(x[r][j])) * x[r][j + h] ) for j < h (h even).
extern "C" __global__ void swiglu(const bf16_t* __restrict__ x, i64 ldx, int h, bf16_t* __restrict__ y, i64 ldy, int rows) {
  const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
  const int hp = h >> 1;
  if (i >= (i64)rows * hp) return;
  const int r = (int)(i / hp), j = (int)(i - (i64)r * hp) * 2;
  const u32 a = *(const u32*)(x + (i64)r * ldx + j);
  const u32 b = *(const u32*)(x + (i64)r * ldx + h + j);
  const float a0 = rbf(silu_f(bf2f(a))), a1 = rbf(silu_f(bf2f(a >> 16)));
  *(u32*)(y + (i64)r * ldy + j) = pack2(a0 * bf2f(b), a1 * bf2f(b >> 16));
}

// Tiled transpose of a column block: out[c][p] = in[p*ldi + c], p < P, c < Cn (bf16). Block 32x8.
extern "C" __global__ void transpose_bf16(const bf16_t* __restrict__ in, i64 ldi, bf16_t* __restrict__ out, i64 ldo, int P, int Cn) {
  __shared__ bf16_t tile[32][34];
  const int p0 = blockIdx.x * 32, c0 = blockIdx.y * 32;
  for (int k = threadIdx.y; k < 32; k += 8) {
    const int p = p0 + k, c = c0 + threadIdx.x;
    tile[k][threadIdx.x] = (p < P && c < Cn) ? in[(i64)p * ldi + c] : (bf16_t)0;
  }
  __syncthreads();
  for (int k = threadIdx.y; k < 32; k += 8) {
    const int c = c0 + k, p = p0 + threadIdx.x;
    if (c < Cn && p < P) out[(i64)c * ldo + p] = tile[threadIdx.x][k];
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Group norm over NHWC bf16 images [P][C] with G groups: stats -> finalize -> apply (+ optional SiLU).
// ---------------------------------------------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256)
    gn_stats(const bf16_t* __restrict__ x, int P, int C, int G, double* __restrict__ stats, int pix_per_block) {
  const int gidx = blockIdx.y, Cg = C / G;
  const i64 p0 = (i64)blockIdx.x * pix_per_block;
  const i64 p1 = min((i64)P, p0 + pix_per_block);
  const i64 total = (p1 - p0) * Cg;
  float s = 0.f, q = 0.f;
  for (i64 i = threadIdx.x; i < total; i += 256) {
    const i64 p = p0 + i / Cg;
    const int c = (int)(i % Cg);
    const float v = bf2f(x[p * C + gidx * Cg + c]);
    s += v;
    q += v * v;
  }
  s = block_sum256(s);
  q = block_sum256(q);
  if (threadIdx.x == 0) {
    atomicAdd(&stats[2 * gidx], (double)s);
    atomicAdd(&stats[2 * gidx + 1], (double)q);
  }
}

extern "C" __global__ void gn_finalize(const double* __restrict__ stats, int G, double count, float eps, float* __restrict__ mr) {
  const int g = threadIdx.x;
  if (g >= G) return;
  const double mean = stats[2 * g] / count;
  double var = stats[2 * g + 1] / count - mean * mean;
  if (var < 0) var = 0;
  mr[2 * g] = (float)mean;
  mr[2 * g + 1] = (float)(1.0 / sqrt(var + (double)eps));
}

// 8 channels per thread (C % 8 == 0).
extern "C" __global__ void gn_apply(const bf16_t* __restrict__ x, bf16_t* __restrict__ y, int P, int C, int G,
                                    const float* __restrict__ mr, const float* __restrict__ gamma,
                                    const float* __restrict__ beta, int act) {
  const i64 i = ((i64)blockIdx.x * blockDim.x + threadIdx.x) * 8;
  if (i >= (i64)P * C) return;
  const int c0 = (int)(i % C), Cg = C / G;
  const uint4 raw = *(const uint4*)(x + i);
  const u32 in[4] = {raw.x, raw.y, raw.z, raw.w};
  u32 out[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    float v[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int c = c0 + 2 * k + e, g = c / Cg;
      float t = (bf2f(in[k] >> (16 * e)) - mr[2 * g]) * mr[2 * g + 1] * gamma[c] + beta[c];
      if (act) t = silu_f(t);
      v[e] = t;
    }
    out[k] = pack2(v[0], v[1]);
  }
  *(uint4*)(y + i) = make_uint4(out[0], out[1], out[2], out[3]);
}

// ---------------------------------------------------------------------------------------------------------------
// Elementwise helpers
// ---------------------------------------------------------------------------------------------------------------
extern "C" __global__ void f32_to_bf16(const float* __restrict__ x, bf16_t* __restrict__ y, i64 n) {
  const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = f2bf(x[i]);
}
extern "C" __global__ void bf16_to_f32(const bf16_t* __restrict__ x, float* __restrict__ y, i64 n) {
  const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = bf2f(x[i]);
}
extern "C" __global__ void silu_f32_to_bf16(const float* __restrict__ x, bf16_t* __restrict__ y, i64 n) {
  const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = f2bf(silu_f(x[i]));
}
// y += a * x  (Euler step of the sampler)
extern "C" __global__ void axpy_f32(float* __restrict__ y, const float* __restrict__ x, float a, i64 n) {
  const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] += a * x[i];
}
// Copy a column block of f32 rows into bf16 rows (e.g. residual stream -> text-encoder output).
extern "C" __global__ void rows_f32_to_bf16(const float* __restrict__ x, i64 ldx, bf16_t* __restrict__ y, i64 ldy, int rows, int cols) {
  const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (i64)rows * cols) return;
  const int r = (int)(i / cols), c = (int)(i - (i64)r * cols);
  y[(i64)r * ldy + c] = f2bf(x[(i64)r * ldx + c]);
}

// 8-bit weights (blocks of 32 values sharing one f32 scale) to save graphics memory.
extern "C" __global__ void q8_quant(const bf16_t* __restrict__ w, signed char* __restrict__ q, float* __restrict__ s, i64 nblocks) {
  const i64 b = (i64)blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= nblocks) return;
  const bf16_t* src = w + b * 32;
  float v[32], amax = 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    v[i] = bf2f(src[i]);
    amax = fmaxf(amax, fabsf(v[i]));
  }
  const float sc = amax / 127.f, inv = amax > 0.f ? 127.f / amax : 0.f;
  s[b] = sc;
#pragma unroll
  for (int i = 0; i < 32; ++i) q[b * 32 + i] = (signed char)__float2int_rn(v[i] * inv);
}
extern "C" __global__ void q8_dequant(const signed char* __restrict__ q, const float* __restrict__ s, bf16_t* __restrict__ w, i64 n8) {
  const i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x;  // one thread per 8 values
  if (i >= n8) return;
  const float sc = s[i >> 2];
  const char4 a = *(const char4*)(q + i * 8);
  const char4 b = *(const char4*)(q + i * 8 + 4);
  uint4 o;
  o.x = pack2(a.x * sc, a.y * sc);
  o.y = pack2(a.z * sc, a.w * sc);
  o.z = pack2(b.x * sc, b.y * sc);
  o.w = pack2(b.z * sc, b.w * sc);
  *(uint4*)(w + i * 8) = o;
}
