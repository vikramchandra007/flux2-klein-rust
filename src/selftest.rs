//! Checks every GPU kernel against a slow, exact CPU version (f64 maths) on random data,
//! and measures the speed of the heavy kernels.

use crate::cuda::{Buf, Gpu};
use crate::num::*;
use crate::ops::*;

struct Tally {
    fails: Vec<String>,
}

impl Tally {
    fn check(&mut self, name: &str, err: f64, tol: f64) {
        let ok = err.is_finite() && err <= tol;
        println!("  {:<44} error {:>9.2e}  (limit {:.0e})  {}", name, err, tol, if ok { "ok" } else { "FAIL" });
        if !ok {
            self.fails.push(name.to_string());
        }
    }
}

/// max |gpu - ref| / max |ref|
fn rel(gpu: &[f32], refv: &[f64]) -> f64 {
    let mut md = 0f64;
    let mut mr = 1e-30f64;
    for (a, b) in gpu.iter().zip(refv) {
        md = md.max((*a as f64 - b).abs());
        mr = mr.max(b.abs());
    }
    if gpu.iter().any(|v| !v.is_finite()) {
        return f64::NAN;
    }
    md / mr
}

fn up16(v: &[u16]) -> Buf {
    Buf::upload(v).unwrap()
}
fn upf(v: &[f32]) -> Buf {
    Buf::upload(v).unwrap()
}
fn rd16(b: &Buf, n: usize) -> Vec<f32> {
    from_bf16(&b.read::<u16>(0, n))
}

fn gemm_case(g: &Gpu, t: &mut Tally, rng: &mut Rng, m: usize, n: usize, k: usize, lda_pad: usize, mode: i32, bias_on: bool, gate_on: bool) {
    let lda = k + lda_pad;
    let a = to_bf16(&rng.normals(m * lda, 1.0));
    let b = to_bf16(&rng.normals(n * k, 1.0 / (k as f32).sqrt()));
    let bias = rng.normals(n, 0.5);
    let gate = rng.normals(n, 1.0);
    let rr = to_bf16(&rng.normals(m * n, 1.0));
    let c0 = rng.normals(m * n, 1.0);
    let (da, db, dbias, dgate, dr) = (up16(&a), up16(&b), upf(&bias), upf(&gate), up16(&rr));
    let bf_out = mode == EPI_BF16 || mode == EPI_BF16_RES;
    let dc = if bf_out { Buf::zeros(m * n * 2).unwrap() } else { upf(&c0) };
    g.gemm(
        da.ptr,
        lda,
        db.ptr,
        k,
        dc.ptr,
        n,
        m,
        n,
        k,
        mode,
        if bias_on { dbias.ptr } else { 0 },
        if gate_on { dgate.ptr } else { 0 },
        if mode == EPI_BF16_RES { dr.ptr } else { 0 },
    );
    g.sync();
    let out: Vec<f32> = if bf_out { rd16(&dc, m * n) } else { dc.read(0, m * n) };
    // compare all entries for small problems, a random sample otherwise
    let idx: Vec<usize> = if m * n <= 300_000 { (0..m * n).collect() } else { (0..20_000).map(|_| (rng.next_u64() as usize) % (m * n)).collect() };
    let mut gv = Vec::with_capacity(idx.len());
    let mut rv = Vec::with_capacity(idx.len());
    for &e in &idx {
        let (i, j) = (e / n, e % n);
        let mut acc = 0f64;
        for kk in 0..k {
            acc += bf2f(a[i * lda + kk]) as f64 * bf2f(b[j * k + kk]) as f64;
        }
        if bias_on {
            acc += bias[j] as f64;
        }
        let expect = match mode {
            EPI_RESID => c0[e] as f64 + if gate_on { gate[j] as f64 } else { 1.0 } * acc,
            EPI_BF16_RES => acc + bf2f(rr[e]) as f64,
            _ => acc,
        };
        gv.push(out[e]);
        rv.push(expect);
    }
    let tol = if bf_out { 5e-3 } else { 2e-5 };
    t.check(&format!("gemm {}x{}x{} lda+{} mode {}{}{}", m, n, k, lda_pad, mode, if bias_on { " bias" } else { "" }, if gate_on { " gate" } else { "" }), rel(&gv, &rv), tol);
}

#[allow(clippy::too_many_arguments)]
fn conv_case(g: &Gpu, t: &mut Tally, rng: &mut Rng, hin: usize, win: usize, cin: usize, cout: usize, stride: usize, pad: usize, up: bool, res: bool) {
    let x = to_bf16(&rng.normals(hin * win * cin, 1.0));
    let w = to_bf16(&rng.normals(cout * 9 * cin, 1.0 / ((9 * cin) as f32).sqrt()));
    let bias = rng.normals(cout, 0.3);
    let (hv, wv) = if up { (2 * hin, 2 * win) } else { (hin, win) };
    let pad_total = if pad == 1 { 2 } else { 1 };
    let ho = (hv + pad_total - 3) / stride + 1;
    let wo = (wv + pad_total - 3) / stride + 1;
    let rr = to_bf16(&rng.normals(ho * wo * cout, 1.0));
    let (dx, dw, db, dr) = (up16(&x), up16(&w), upf(&bias), up16(&rr));
    let dy = Buf::zeros(ho * wo * cout * 2).unwrap();
    let (h2, w2) = g.conv3x3(dx.ptr, hin, win, cin, dw.ptr, cout, db.ptr, dy.ptr, stride, pad, up, if res { dr.ptr } else { 0 });
    assert_eq!((h2, w2), (ho, wo));
    g.sync();
    let out = rd16(&dy, ho * wo * cout);
    let mut refv = vec![0f64; ho * wo * cout];
    for oy in 0..ho {
        for ox in 0..wo {
            for co in 0..cout {
                let mut acc = bias[co] as f64;
                for ky in 0..3 {
                    for kx in 0..3 {
                        let iy = (oy * stride + ky) as isize - pad as isize;
                        let ix = (ox * stride + kx) as isize - pad as isize;
                        if iy < 0 || ix < 0 || iy >= hv as isize || ix >= wv as isize {
                            continue;
                        }
                        let (sy, sx) = if up { (iy as usize / 2, ix as usize / 2) } else { (iy as usize, ix as usize) };
                        for ci in 0..cin {
                            acc += bf2f(x[(sy * win + sx) * cin + ci]) as f64 * bf2f(w[((co * 3 + ky) * 3 + kx) * cin + ci]) as f64;
                        }
                    }
                }
                let e = (oy * wo + ox) * cout + co;
                if res {
                    acc += bf2f(rr[e]) as f64;
                }
                refv[e] = acc;
            }
        }
    }
    t.check(&format!("conv3x3 {}x{} {}->{} s{} p{}{}{}", hin, win, cin, cout, stride, pad, if up { " up2" } else { "" }, if res { " +res" } else { "" }), rel(&out, &refv), 5e-3);
}

fn attn_case(g: &Gpu, t: &mut Tally, rng: &mut Rng, h: usize, hkv: usize, l: usize, causal: bool, kv_valid: usize) {
    let d = 128;
    let q = to_bf16(&rng.normals(h * l * d, 1.0));
    let k = to_bf16(&rng.normals(hkv * l * d, 1.0));
    let v = to_bf16(&rng.normals(hkv * l * d, 1.0));
    let (dq, dk, dv) = (up16(&q), up16(&k), up16(&v));
    let ldo = h * d + 64;
    let dout = Buf::zeros(l * ldo * 2).unwrap();
    g.flash_attn(dq.ptr, dk.ptr, dv.ptr, dout.ptr, h, hkv, l, l, ldo, causal, kv_valid);
    g.sync();
    let out = rd16(&dout, l * ldo);
    let mut gv = Vec::new();
    let mut rv = Vec::new();
    let scale = 1.0 / (d as f64).sqrt();
    for hh in 0..h {
        let hk = hh / (h / hkv);
        for i in (0..l).step_by(if l > 400 { 7 } else { 1 }) {
            let allowed: Vec<usize> = (0..l).filter(|&j| j < kv_valid && (!causal || j <= i)).collect();
            let mut s: Vec<f64> = allowed
                .iter()
                .map(|&j| (0..d).map(|e| bf2f(q[(hh * l + i) * d + e]) as f64 * bf2f(k[(hk * l + j) * d + e]) as f64).sum::<f64>() * scale)
                .collect();
            let mx = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let mut sum = 0.0;
            for x in s.iter_mut() {
                *x = (*x - mx).exp();
                sum += *x;
            }
            for e in 0..d {
                let mut o = 0.0;
                for (n, &j) in allowed.iter().enumerate() {
                    o += s[n] / sum * bf2f(v[(hk * l + j) * d + e]) as f64;
                }
                gv.push(out[i * ldo + hh * d + e]);
                rv.push(o);
            }
        }
    }
    t.check(&format!("flash attention h{} kv{} L{}{} valid {}", h, hkv, l, if causal { " causal" } else { "" }, kv_valid), rel(&gv, &rv), 1.2e-2);
}

fn rows_tests(g: &Gpu, t: &mut Tally, rng: &mut Rng) {
    // LayerNorm + modulation
    let (rows, c) = (5, 3072);
    let mut x = rng.normals(rows * c, 2.0);
    for (i, v) in x.iter_mut().enumerate() {
        *v += (i / c) as f32 - 1.5;
    }
    let shift = rng.normals(c, 0.3);
    let scale = rng.normals(c, 0.3);
    let (dx, dsh, dsc) = (upf(&x), upf(&shift), upf(&scale));
    for with_mod in [true, false] {
        let dy = Buf::zeros(rows * c * 2).unwrap();
        g.ln_mod(dx.ptr, c, dy.ptr, c, rows, c, if with_mod { dsh.ptr } else { 0 }, if with_mod { dsc.ptr } else { 0 }, 1e-6);
        g.sync();
        let out = rd16(&dy, rows * c);
        let mut refv = vec![0f64; rows * c];
        for r in 0..rows {
            let xr = &x[r * c..(r + 1) * c];
            let mean = xr.iter().map(|&v| v as f64).sum::<f64>() / c as f64;
            let var = xr.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / c as f64;
            let rstd = 1.0 / (var + 1e-6).sqrt();
            for j in 0..c {
                let mut v = (xr[j] as f64 - mean) * rstd;
                if with_mod {
                    v = v * (1.0 + scale[j] as f64) + shift[j] as f64;
                }
                refv[r * c + j] = v;
            }
        }
        t.check(if with_mod { "layernorm + modulation" } else { "layernorm" }, rel(&out, &refv), 5e-3);
    }
    // RMSNorm (Qwen rounding)
    let c = 2560;
    let x = rng.normals(rows * c, 3.0);
    let w = to_bf16(&rng.normals(c, 1.0));
    let (dx, dw) = (upf(&x), up16(&w));
    let dy = Buf::zeros(rows * c * 2).unwrap();
    g.rms_norm(dx.ptr, c, dy.ptr, c, rows, c, dw.ptr, 1e-6);
    g.sync();
    let out = rd16(&dy, rows * c);
    let mut refv = vec![0f64; rows * c];
    for r in 0..rows {
        let ms = x[r * c..(r + 1) * c].iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / c as f64;
        let rstd = 1.0 / (ms + 1e-6).sqrt();
        for j in 0..c {
            refv[r * c + j] = rbf(bf2f(w[j]) * rbf((x[r * c + j] as f64 * rstd) as f32)) as f64;
        }
    }
    t.check("rmsnorm (Qwen3 rounding)", rel(&out, &refv), 8e-3);
    // softmax rows
    let (rows, n) = (7, 1000);
    let s = rng.normals(rows * n, 4.0);
    let ds = upf(&s);
    let dp = Buf::zeros(rows * n * 2).unwrap();
    g.softmax_rows(ds.ptr, n, dp.ptr, n, rows, n, 0.7);
    g.sync();
    let out = rd16(&dp, rows * n);
    let mut refv = vec![0f64; rows * n];
    for r in 0..rows {
        let row: Vec<f64> = s[r * n..(r + 1) * n].iter().map(|&v| v as f64 * 0.7).collect();
        let mx = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = row.iter().map(|v| (v - mx).exp()).sum();
        for j in 0..n {
            refv[r * n + j] = (row[j] - mx).exp() / sum;
        }
    }
    t.check("softmax rows", rel(&out, &refv), 5e-3);
}

fn qk_tests(g: &Gpu, t: &mut Tally, rng: &mut Rng) {
    let (s, hq, hkv) = (37usize, 4usize, 2usize);
    let ld = (hq + 2 * hkv) * 128 + 64;
    let (qoff, koff, voff) = (0, hq * 128, (hq + hkv) * 128);
    let inp = to_bf16(&rng.normals(s * ld, 1.5));
    let ws: Vec<Vec<u16>> = (0..4).map(|_| to_bf16(&rng.normals(128, 1.0))).collect();
    let ang: Vec<f32> = (0..s * 128).map(|_| (rng.uniform() * 6.28) as f32).collect();
    for &(mode, rnd) in &[(ROPE_PAIRS, 0), (ROPE_PAIRS, RND_NORM_TWICE), (ROPE_HALVES, RND_NORM_TWICE | RND_ROPE_BF16)] {
        let dbl = (rnd & RND_NORM_TWICE) != 0;
        let rope_bf = (rnd & RND_ROPE_BF16) != 0;
        // tables: mode 0 pairs share an angle, mode 1 the two halves share one (Qwen keeps them in bf16)
        let mut cos = vec![0f32; s * 128];
        let mut sin = vec![0f32; s * 128];
        for r in 0..s {
            for i in 0..128 {
                let a = if mode == ROPE_PAIRS { ang[r * 128 + (i & !1)] } else { ang[r * 128 + (i % 64)] };
                let (c, sn) = (a.cos(), a.sin());
                cos[r * 128 + i] = if rope_bf { rbf(c) } else { c };
                sin[r * 128 + i] = if rope_bf { rbf(sn) } else { sn };
            }
        }
        let split = 10;
        let (din, dc, dsn) = (up16(&inp), upf(&cos), upf(&sin));
        let dws: Vec<Buf> = ws.iter().map(|w| up16(w)).collect();
        let dq = Buf::zeros(hq * s * 128 * 2).unwrap();
        let dk = Buf::zeros(hkv * s * 128 * 2).unwrap();
        let dv = Buf::zeros(hkv * s * 128 * 2).unwrap();
        g.qk_prep(din.ptr, ld, qoff, koff, voff, s, hq, hkv, [dws[0].ptr, dws[1].ptr, dws[2].ptr, dws[3].ptr], split, dc.ptr, dsn.ptr, mode, rnd, 1e-6, dq.ptr, dk.ptr, dv.ptr);
        g.sync();
        let (oq, ok_, ov) = (rd16(&dq, hq * s * 128), rd16(&dk, hkv * s * 128), rd16(&dv, hkv * s * 128));
        let mut gv = Vec::new();
        let mut rv = Vec::new();
        for r in 0..s {
            for slot in 0..hq + 2 * hkv {
                let (off, w, out, base) = if slot < hq {
                    (qoff + slot * 128, Some(if r < split { &ws[0] } else { &ws[2] }), &oq, (slot * s + r) * 128)
                } else if slot < hq + hkv {
                    let hh = slot - hq;
                    (koff + hh * 128, Some(if r < split { &ws[1] } else { &ws[3] }), &ok_, (hh * s + r) * 128)
                } else {
                    let hh = slot - hq - hkv;
                    (voff + hh * 128, None, &ov, (hh * s + r) * 128)
                };
                let x: Vec<f32> = (0..128).map(|i| bf2f(inp[r * ld + off + i])).collect();
                let expect: Vec<f64> = match w {
                    None => x.iter().map(|&v| v as f64).collect(),
                    Some(w) => {
                        let ms = x.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / 128.0;
                        let rstd = (1.0 / (ms + 1e-6).sqrt()) as f32;
                        let n: Vec<f32> = (0..128)
                            .map(|i| {
                                let wi = bf2f(w[i]);
                                if dbl {
                                    rbf(wi * rbf(x[i] * rstd))
                                } else {
                                    rbf(x[i] * rstd * wi)
                                }
                            })
                            .collect();
                        (0..128)
                            .map(|i| {
                                let (c, sn) = (cos[r * 128 + i], sin[r * 128 + i]);
                                let rot = if mode == ROPE_PAIRS {
                                    if i % 2 == 0 {
                                        -n[i + 1]
                                    } else {
                                        n[i - 1]
                                    }
                                } else if i < 64 {
                                    -n[i + 64]
                                } else {
                                    n[i - 64]
                                };
                                if rope_bf {
                                    rbf(rbf(n[i] * c) + rbf(rot * sn)) as f64
                                } else {
                                    (n[i] as f64) * (c as f64) + (rot as f64) * (sn as f64)
                                }
                            })
                            .collect()
                    }
                };
                for i in 0..128 {
                    gv.push(out[base + i]);
                    rv.push(expect[i]);
                }
            }
        }
        let what = if mode == ROPE_PAIRS { "FLUX pairs" } else { "Qwen halves" };
        t.check(&format!("q/k norm + rope ({}, rounding bits {})", what, rnd), rel(&gv, &rv), 8e-3);
    }
}

fn misc_tests(g: &Gpu, t: &mut Tally, rng: &mut Rng) {
    // SwiGLU
    let (rows, h) = (5, 96);
    let ldx = 2 * h + 8;
    let x = to_bf16(&rng.normals(rows * ldx, 2.0));
    let dx = up16(&x);
    let dy = Buf::zeros(rows * h * 2).unwrap();
    g.swiglu(dx.ptr, ldx, h, dy.ptr, h, rows);
    g.sync();
    let out = rd16(&dy, rows * h);
    let mut refv = vec![0f64; rows * h];
    for r in 0..rows {
        for j in 0..h {
            let a = bf2f(x[r * ldx + j]);
            let si = rbf(a / (1.0 + (-a).exp()));
            refv[r * h + j] = (si * bf2f(x[r * ldx + h + j])) as f64;
        }
    }
    t.check("swiglu", rel(&out, &refv), 8e-3);
    // transpose (exact)
    let (p, cn, ldi) = (70, 45, 64);
    let inp = to_bf16(&rng.normals(p * ldi, 1.0));
    let di = up16(&inp);
    let dt = Buf::zeros(cn * p * 2).unwrap();
    g.transpose(di.ptr + 6 * 2, ldi, dt.ptr, p, p, cn.min(ldi - 6));
    g.sync();
    let out = dt.read::<u16>(0, cn * p);
    let cn2 = cn.min(ldi - 6);
    let bad = (0..cn2).flat_map(|c| (0..p).map(move |pp| (c, pp))).filter(|&(c, pp)| out[c * p + pp] != inp[pp * ldi + 6 + c]).count();
    t.check("transpose (exact)", bad as f64, 0.0);
    // group norm
    let (p, c, gg) = (1000, 128, 32);
    let x = to_bf16(&rng.normals(p * c, 2.0).iter().enumerate().map(|(i, v)| v + (i % c) as f32 * 0.05).collect::<Vec<_>>());
    let gamma = rng.normals(c, 1.0);
    let beta = rng.normals(c, 0.5);
    let (dx, dg, db) = (up16(&x), upf(&gamma), upf(&beta));
    let scratch = Buf::zeros(4096).unwrap();
    for act in [false, true] {
        let dy = Buf::zeros(p * c * 2).unwrap();
        g.group_norm(dx.ptr, dy.ptr, p, c, gg, dg.ptr, db.ptr, 1e-6, act, &scratch);
        g.sync();
        let out = rd16(&dy, p * c);
        let cg = c / gg;
        let mut refv = vec![0f64; p * c];
        for gi in 0..gg {
            let vals: Vec<f64> = (0..p).flat_map(|pp| (0..cg).map(move |k| (pp, gi * cg + k))).map(|(pp, ch)| bf2f(x[pp * c + ch]) as f64).collect();
            let mean = vals.iter().sum::<f64>() / vals.len() as f64;
            let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / vals.len() as f64;
            let rstd = 1.0 / (var + 1e-6).sqrt();
            for pp in 0..p {
                for k in 0..cg {
                    let ch = gi * cg + k;
                    let mut v = (bf2f(x[pp * c + ch]) as f64 - mean) * rstd * gamma[ch] as f64 + beta[ch] as f64;
                    if act {
                        v /= 1.0 + (-v).exp();
                    }
                    refv[pp * c + ch] = v;
                }
            }
        }
        t.check(if act { "group norm + silu" } else { "group norm" }, rel(&out, &refv), 6e-3);
    }
    // 8-bit weights round trip
    let n = 32 * 1024;
    let w = to_bf16(&rng.normals(n, 0.02));
    let dw = up16(&w);
    let dq = Buf::zeros(n).unwrap();
    let ds = Buf::zeros(n / 32 * 4).unwrap();
    let dd = Buf::zeros(n * 2).unwrap();
    g.q8_quant(dw.ptr, dq.ptr, ds.ptr, n);
    g.q8_dequant(dq.ptr, ds.ptr, dd.ptr, n);
    g.sync();
    let back = rd16(&dd, n);
    let mut worst = 0f64;
    for b in 0..n / 32 {
        let amax = (0..32).map(|i| bf2f(w[b * 32 + i]).abs()).fold(0f32, f32::max) as f64;
        for i in 0..32 {
            let e = (back[b * 32 + i] as f64 - bf2f(w[b * 32 + i]) as f64).abs();
            worst = worst.max(e / amax.max(1e-30));
        }
    }
    t.check("8-bit weights round trip (error / block max)", worst, 1.0 / 254.0 + 4e-3);
}

pub fn run(g: &Gpu) -> bool {
    let mut t = Tally { fails: Vec::new() };
    let mut rng = Rng::new(1234);
    println!("matrix multiply:");
    gemm_case(g, &mut t, &mut rng, 1, 3072, 3072, 0, EPI_F32, false, false);
    gemm_case(g, &mut t, &mut rng, 200, 300, 96, 8, EPI_F32, true, false);
    gemm_case(g, &mut t, &mut rng, 200, 300, 96, 0, EPI_BF16, true, false);
    gemm_case(g, &mut t, &mut rng, 333, 517, 256, 0, EPI_RESID, false, true);
    gemm_case(g, &mut t, &mut rng, 130, 130, 64, 0, EPI_BF16_RES, true, false);
    gemm_case(g, &mut t, &mut rng, 513, 1000, 4608, 0, EPI_BF16, false, false);
    gemm_case(g, &mut t, &mut rng, 3, 5, 32, 0, EPI_F32, true, false);
    println!("convolution:");
    conv_case(g, &mut t, &mut rng, 17, 13, 32, 40, 1, 1, false, false);
    conv_case(g, &mut t, &mut rng, 9, 11, 64, 130, 1, 1, false, true);
    conv_case(g, &mut t, &mut rng, 16, 14, 32, 32, 2, 0, false, false);
    conv_case(g, &mut t, &mut rng, 7, 6, 32, 48, 1, 1, true, false);
    println!("attention:");
    attn_case(g, &mut t, &mut rng, 2, 2, 64, false, 64);
    attn_case(g, &mut t, &mut rng, 4, 2, 300, false, 300);
    attn_case(g, &mut t, &mut rng, 4, 1, 300, true, 300);
    attn_case(g, &mut t, &mut rng, 4, 2, 200, true, 150);
    attn_case(g, &mut t, &mut rng, 2, 2, 1000, false, 1000);
    println!("rows:");
    rows_tests(g, &mut t, &mut rng);
    qk_tests(g, &mut t, &mut rng);
    misc_tests(g, &mut t, &mut rng);
    if t.fails.is_empty() {
        println!("all kernel checks passed");
        true
    } else {
        println!("FAILED: {}", t.fails.join(", "));
        false
    }
}

fn time_it(g: &Gpu, reps: usize, f: &dyn Fn()) -> f64 {
    f();
    f();
    g.sync();
    let t0 = std::time::Instant::now();
    for _ in 0..reps {
        f();
    }
    g.sync();
    t0.elapsed().as_secs_f64() / reps as f64
}

pub fn bench(g: &Gpu) {
    let mut rng = Rng::new(7);
    // matrix multiplies of the image model at 1920x1088 (8672 tokens incl. 512 text)
    for &(m, n, k, what) in &[(8672usize, 9216usize, 3072usize, "qkv / ff-in"), (8672, 27648, 3072, "single-block in"), (8672, 3072, 12288, "single-block out"), (512, 19456, 2560, "text encoder mlp")] {
        let a = Buf::upload(&to_bf16(&rng.normals(m * k, 1.0))).unwrap();
        let b = Buf::upload(&to_bf16(&rng.normals(n * k, 0.02))).unwrap();
        let c = Buf::zeros(m * n * 2).unwrap();
        let s = time_it(g, 10, &|| g.gemm(a.ptr, k, b.ptr, k, c.ptr, n, m, n, k, EPI_BF16, 0, 0, 0));
        println!("  gemm {:>5}x{:>5}x{:>5} {:<18} {:>7.2} ms  {:>6.1} TFLOPS", m, n, k, what, s * 1e3, 2.0 * (m * n * k) as f64 / s / 1e12);
    }
    let (h, l) = (24usize, 8672usize);
    let q = Buf::upload(&to_bf16(&rng.normals(h * l * 128, 1.0))).unwrap();
    let k = Buf::upload(&to_bf16(&rng.normals(h * l * 128, 1.0))).unwrap();
    let v = Buf::upload(&to_bf16(&rng.normals(h * l * 128, 1.0))).unwrap();
    let o = Buf::zeros(l * h * 128 * 2).unwrap();
    let s = time_it(g, 10, &|| g.flash_attn(q.ptr, k.ptr, v.ptr, o.ptr, h, h, l, l, h * 128, false, l));
    println!("  flash attention 24 heads x {} tokens   {:>7.2} ms  {:>6.1} TFLOPS", l, s * 1e3, 4.0 * (l * l * 128 * h) as f64 / s / 1e12);
    let (hh, ww, c) = (1088usize, 1920usize, 128usize);
    let x = Buf::upload(&to_bf16(&rng.normals(hh * ww * c, 1.0))).unwrap();
    let w = Buf::upload(&to_bf16(&rng.normals(c * 9 * c, 0.03))).unwrap();
    let y = Buf::zeros(hh * ww * c * 2).unwrap();
    let s = time_it(g, 5, &|| {
        g.conv3x3(x.ptr, hh, ww, c, w.ptr, c, 0, y.ptr, 1, 1, false, 0);
    });
    println!("  conv3x3 1920x1088 128->128           {:>7.2} ms  {:>6.1} TFLOPS", s * 1e3, 2.0 * (hh * ww * c * 9 * c) as f64 / s / 1e12);
}
