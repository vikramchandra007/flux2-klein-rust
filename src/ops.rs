//! Typed wrappers around the GPU kernels, with the shape rules each kernel relies on checked up front.

use crate::cuda::{Arg, Buf, DevPtr, Gpu};

pub const EPI_F32: i32 = 0;
pub const EPI_BF16: i32 = 1;
pub const EPI_RESID: i32 = 2;
pub const EPI_BF16_RES: i32 = 3;

pub const ROPE_PAIRS: i32 = 0; // FLUX: rotate interleaved pairs (x0, x1), (x2, x3), ...
pub const ROPE_HALVES: i32 = 1; // Qwen: rotate the first half against the second half
pub const RND_NORM_TWICE: i32 = 1; // norm output rounded before the weight multiply (PyTorch unfused RMSNorm)
pub const RND_ROPE_BF16: i32 = 2; // rotary products rounded to bf16 (Qwen3 runs RoPE in bf16)

fn cdiv(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
}

impl Gpu {
    /// C[M,N] = A[M,K] * B[N,K]^T with the given epilogue (see kernels.cu). Pointers are 0 when unused.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm(&self, a: DevPtr, lda: usize, b: DevPtr, ldb: usize, c: DevPtr, ldc: usize, m: usize, n: usize, k: usize, mode: i32, bias: DevPtr, gate: DevPtr, r: DevPtr) {
        self.gemm_batched(a, lda, 0, b, ldb, 0, c, ldc, 0, m, n, k, 1, mode, bias, gate, r)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemm_batched(&self, a: DevPtr, lda: usize, sa: usize, b: DevPtr, ldb: usize, sb: usize, c: DevPtr, ldc: usize, sc: usize, m: usize, n: usize, k: usize, batch: usize, mode: i32, bias: DevPtr, gate: DevPtr, r: DevPtr) {
        assert!(k % 32 == 0, "gemm: K={} must be a multiple of 32", k);
        assert!(lda % 8 == 0 && ldb % 8 == 0 && sa % 8 == 0 && sb % 8 == 0, "gemm: strides must be multiples of 8");
        assert!(a % 16 == 0 && b % 16 == 0, "gemm: A/B must be 16-byte aligned");
        assert!(m > 0 && n > 0 && batch > 0);
        assert!(m.div_ceil(128) <= 65535 && batch <= 65535);
        self.launch(
            "gemm_bf16",
            (cdiv(n, 128), cdiv(m, 128), batch as u32),
            (256, 1, 1),
            0,
            &[
                Arg::P(a),
                Arg::L(lda as i64),
                Arg::P(b),
                Arg::L(ldb as i64),
                Arg::P(c),
                Arg::L(ldc as i64),
                Arg::P(bias),
                Arg::P(gate),
                Arg::P(r),
                Arg::I(m as i32),
                Arg::I(n as i32),
                Arg::I(k as i32),
                Arg::I(mode),
                Arg::L(sa as i64),
                Arg::L(sb as i64),
                Arg::L(sc as i64),
            ],
        );
    }

    /// 3x3 convolution on NHWC bf16. Output size follows from stride/padding; up = 2x nearest upsample first.
    #[allow(clippy::too_many_arguments)]
    pub fn conv3x3(&self, x: DevPtr, hin: usize, win: usize, cin: usize, w: DevPtr, cout: usize, bias: DevPtr, y: DevPtr, stride: usize, pad_tl: usize, up: bool, resid: DevPtr) -> (usize, usize) {
        assert!(cin % 32 == 0, "conv3x3: Cin={} must be a multiple of 32", cin);
        assert!(x % 16 == 0 && w % 16 == 0);
        let (hv, wv) = if up { (2 * hin, 2 * win) } else { (hin, win) };
        // PyTorch: out = floor((in + pad_total - 3) / stride) + 1 ; pad_total = 2 for (1,1), 1 for (0,1)
        let pad_total = if pad_tl == 1 { 2 } else { 1 };
        let hout = (hv + pad_total - 3) / stride + 1;
        let wout = (wv + pad_total - 3) / stride + 1;
        let m = hout * wout;
        assert!(m.div_ceil(128) <= 65535, "conv3x3: image too large");
        self.launch(
            "conv3x3_bf16",
            (cdiv(cout, 128), cdiv(m, 128), 1),
            (256, 1, 1),
            0,
            &[
                Arg::P(x),
                Arg::I(hin as i32),
                Arg::I(win as i32),
                Arg::I(cin as i32),
                Arg::I(hout as i32),
                Arg::I(wout as i32),
                Arg::I(stride as i32),
                Arg::I(pad_tl as i32),
                Arg::I(pad_tl as i32),
                Arg::I(up as i32),
                Arg::P(w),
                Arg::P(y),
                Arg::P(bias),
                Arg::P(resid),
                Arg::I(cout as i32),
            ],
        );
        (hout, wout)
    }

    /// Flash attention, head dim 128. q: [h][lq][128], k/v: [hkv][lk][128]; o: [lq][h*128] (row stride ldo).
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn(&self, q: DevPtr, k: DevPtr, v: DevPtr, o: DevPtr, h: usize, hkv: usize, lq: usize, lk: usize, ldo: usize, causal: bool, kv_valid: usize) {
        assert!(h % hkv == 0 && ldo % 2 == 0);
        let scale_log2 = (1.0 / (128f64).sqrt() * std::f64::consts::LOG2_E) as f32;
        self.launch(
            "flash_attn_d128",
            (cdiv(lq, 64), h as u32, 1),
            (128, 1, 1),
            0,
            &[
                Arg::P(q),
                Arg::P(k),
                Arg::P(v),
                Arg::P(o),
                Arg::I(h as i32),
                Arg::I(hkv as i32),
                Arg::I(lq as i32),
                Arg::I(lk as i32),
                Arg::L(ldo as i64),
                Arg::I(causal as i32),
                Arg::I(kv_valid as i32),
                Arg::F(scale_log2),
            ],
        );
    }

    /// LayerNorm (no affine) + optional modulation (1 + scale) * x + shift, f32 rows in, bf16 rows out.
    #[allow(clippy::too_many_arguments)]
    pub fn ln_mod(&self, x: DevPtr, ldx: usize, y: DevPtr, ldy: usize, rows: usize, c: usize, shift: DevPtr, scale: DevPtr, eps: f32) {
        if rows == 0 {
            return;
        }
        self.launch("ln_mod", (rows as u32, 1, 1), (256, 1, 1), 0, &[Arg::P(x), Arg::L(ldx as i64), Arg::P(y), Arg::L(ldy as i64), Arg::P(shift), Arg::P(scale), Arg::I(c as i32), Arg::F(eps)]);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm(&self, x: DevPtr, ldx: usize, y: DevPtr, ldy: usize, rows: usize, c: usize, w: DevPtr, eps: f32) {
        self.launch("rms_norm", (rows as u32, 1, 1), (256, 1, 1), 0, &[Arg::P(x), Arg::L(ldx as i64), Arg::P(y), Arg::L(ldy as i64), Arg::P(w), Arg::I(c as i32), Arg::F(eps)]);
    }

    pub fn softmax_rows(&self, s: DevPtr, lds: usize, p: DevPtr, ldp: usize, rows: usize, n: usize, scale: f32) {
        self.launch("softmax_rows", (rows as u32, 1, 1), (256, 1, 1), 0, &[Arg::P(s), Arg::L(lds as i64), Arg::P(p), Arg::L(ldp as i64), Arg::I(n as i32), Arg::F(scale)]);
    }

    /// Per-head RMSNorm + rotary embedding for q/k, copy for v, into head-major buffers.
    /// mode: ROPE_PAIRS (FLUX) or ROPE_HALVES (Qwen); rnd: RND_* bits saying where the reference rounds to bf16.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_prep(&self, inp: DevPtr, ld: usize, qoff: usize, koff: usize, voff: usize, s: usize, hq: usize, hkv: usize, w: [DevPtr; 4], split: usize, cos: DevPtr, sin: DevPtr, mode: i32, rnd: i32, eps: f32, qo: DevPtr, ko: DevPtr, vo: DevPtr) {
        assert!(ld % 4 == 0 && qoff % 4 == 0 && koff % 4 == 0 && voff % 4 == 0);
        let warps = s * (hq + 2 * hkv);
        self.launch(
            "qk_prep",
            (cdiv(warps, 8), 1, 1),
            (256, 1, 1),
            0,
            &[
                Arg::P(inp),
                Arg::L(ld as i64),
                Arg::I(qoff as i32),
                Arg::I(koff as i32),
                Arg::I(voff as i32),
                Arg::I(s as i32),
                Arg::I(hq as i32),
                Arg::I(hkv as i32),
                Arg::P(w[0]),
                Arg::P(w[1]),
                Arg::P(w[2]),
                Arg::P(w[3]),
                Arg::I(split as i32),
                Arg::P(cos),
                Arg::P(sin),
                Arg::I(mode),
                Arg::I(rnd),
                Arg::F(eps),
                Arg::P(qo),
                Arg::P(ko),
                Arg::P(vo),
            ],
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn swiglu(&self, x: DevPtr, ldx: usize, h: usize, y: DevPtr, ldy: usize, rows: usize) {
        assert!(h % 2 == 0 && ldx % 2 == 0 && ldy % 2 == 0);
        let n = rows * h / 2;
        self.launch("swiglu", (cdiv(n, 256), 1, 1), (256, 1, 1), 0, &[Arg::P(x), Arg::L(ldx as i64), Arg::I(h as i32), Arg::P(y), Arg::L(ldy as i64), Arg::I(rows as i32)]);
    }

    pub fn transpose(&self, inp: DevPtr, ldi: usize, out: DevPtr, ldo: usize, p: usize, cn: usize) {
        self.launch("transpose_bf16", (cdiv(p, 32), cdiv(cn, 32), 1), (32, 8, 1), 0, &[Arg::P(inp), Arg::L(ldi as i64), Arg::P(out), Arg::L(ldo as i64), Arg::I(p as i32), Arg::I(cn as i32)]);
    }

    /// Group norm (+ SiLU when act) over NHWC bf16 [p][c]; gamma/beta f32 [c]. scratch: >= 2*g doubles + 2*g floats.
    #[allow(clippy::too_many_arguments)]
    pub fn group_norm(&self, x: DevPtr, y: DevPtr, p: usize, c: usize, g: usize, gamma: DevPtr, beta: DevPtr, eps: f32, act: bool, scratch: &Buf) {
        assert!(c % g == 0 && c % 8 == 0 && scratch.bytes >= g * 24);
        let stats = scratch.ptr;
        let mr = scratch.ptr + (g * 16) as u64;
        crate::cuda::memset0(stats, g * 16);
        let ppb = 2048usize;
        self.launch("gn_stats", (cdiv(p, ppb), g as u32, 1), (256, 1, 1), 0, &[Arg::P(x), Arg::I(p as i32), Arg::I(c as i32), Arg::I(g as i32), Arg::P(stats), Arg::I(ppb as i32)]);
        let count = (p * (c / g)) as f64;
        self.launch("gn_finalize", (1, 1, 1), (g as u32, 1, 1), 0, &[Arg::P(stats), Arg::I(g as i32), Arg::L(count.to_bits() as i64), Arg::F(eps), Arg::P(mr)]);
        let n8 = p * c / 8;
        self.launch("gn_apply", (cdiv(n8, 256), 1, 1), (256, 1, 1), 0, &[Arg::P(x), Arg::P(y), Arg::I(p as i32), Arg::I(c as i32), Arg::I(g as i32), Arg::P(mr), Arg::P(gamma), Arg::P(beta), Arg::I(act as i32)]);
    }

    fn ew(&self, name: &'static str, n: usize, args: &[Arg]) {
        if n > 0 {
            self.launch(name, (cdiv(n, 256), 1, 1), (256, 1, 1), 0, args);
        }
    }
    pub fn f32_to_bf16(&self, x: DevPtr, y: DevPtr, n: usize) {
        self.ew("f32_to_bf16", n, &[Arg::P(x), Arg::P(y), Arg::L(n as i64)]);
    }
    pub fn bf16_to_f32(&self, x: DevPtr, y: DevPtr, n: usize) {
        self.ew("bf16_to_f32", n, &[Arg::P(x), Arg::P(y), Arg::L(n as i64)]);
    }
    pub fn silu_to_bf16(&self, x: DevPtr, y: DevPtr, n: usize) {
        self.ew("silu_f32_to_bf16", n, &[Arg::P(x), Arg::P(y), Arg::L(n as i64)]);
    }
    pub fn axpy(&self, y: DevPtr, x: DevPtr, a: f32, n: usize) {
        self.ew("axpy_f32", n, &[Arg::P(y), Arg::P(x), Arg::F(a), Arg::L(n as i64)]);
    }
    #[allow(clippy::too_many_arguments)]
    pub fn rows_f32_to_bf16(&self, x: DevPtr, ldx: usize, y: DevPtr, ldy: usize, rows: usize, cols: usize) {
        self.ew("rows_f32_to_bf16", rows * cols, &[Arg::P(x), Arg::L(ldx as i64), Arg::P(y), Arg::L(ldy as i64), Arg::I(rows as i32), Arg::I(cols as i32)]);
    }
    /// bf16 [n] (n % 32 == 0) -> int8 [n] + f32 scales [n/32].
    pub fn q8_quant(&self, w: DevPtr, q: DevPtr, s: DevPtr, n: usize) {
        assert!(n % 32 == 0);
        self.ew("q8_quant", n / 32, &[Arg::P(w), Arg::P(q), Arg::P(s), Arg::L((n / 32) as i64)]);
    }
    pub fn q8_dequant(&self, q: DevPtr, s: DevPtr, w: DevPtr, n: usize) {
        assert!(n % 32 == 0 && q % 8 == 0 && w % 16 == 0);
        self.ew("q8_dequant", n / 8, &[Arg::P(q), Arg::P(s), Arg::P(w), Arg::L((n / 8) as i64)]);
    }
}
