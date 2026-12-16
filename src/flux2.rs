//! The FLUX.2 [klein] image model (Flux2Transformer2DModel), ported from diffusers 0.42 (Apache-2.0) to this engine.
//! Text tokens and image tokens share one residual stream (text rows first). 5 double blocks keep separate weights
//! for text and image; 20 single blocks treat all tokens alike. Residual stream in f32, matrix inputs in bf16.

use crate::cuda::{Buf, DevPtr, Gpu};
use crate::json::Json;
use crate::num::*;
use crate::ops::*;
use crate::safetensors::SafeTensors;
use crate::weights::{Lin, Loader};

#[derive(Clone, Debug)]
pub struct FluxConfig {
    pub heads: usize,
    pub inner: usize,
    pub mlp: usize,
    pub n_double: usize,
    pub n_single: usize,
    pub joint: usize,
    pub in_ch: usize,
    pub t_ch: usize,
    pub theta: f64,
    pub axes: Vec<usize>,
    pub eps: f32,
}

impl FluxConfig {
    pub fn from_json(j: &Json) -> Result<FluxConfig, String> {
        if j.uint("attention_head_dim")? != 128 {
            return Err("only attention_head_dim 128 is supported".into());
        }
        if j.get("patch_size").and_then(|v| v.as_usize()).unwrap_or(1) != 1 {
            return Err("only patch_size 1 is supported".into());
        }
        if j.get("guidance_embeds").and_then(|v| v.as_bool()).unwrap_or(false) {
            return Err("guidance-embedding models are not supported (FLUX.2 [klein] has none)".into());
        }
        let heads = j.uint("num_attention_heads")?;
        let inner = heads * 128;
        let in_ch = j.uint("in_channels")?;
        if let Some(o) = j.get("out_channels").and_then(|v| v.as_usize()) {
            if o != in_ch {
                return Err("out_channels must equal in_channels".into());
            }
        }
        let axes: Vec<usize> = j
            .get("axes_dims_rope")
            .and_then(|v| v.as_arr())
            .ok_or("config: missing axes_dims_rope")?
            .iter()
            .map(|v| v.as_usize().ok_or("config: bad axes_dims_rope"))
            .collect::<Result<_, _>>()?;
        if axes.len() != 4 || axes.iter().sum::<usize>() != 128 || axes.iter().any(|a| a % 2 != 0) {
            return Err("axes_dims_rope must be 4 even sizes adding up to 128".into());
        }
        let cfg = FluxConfig {
            heads,
            inner,
            mlp: (inner as f64 * j.num("mlp_ratio")?) as usize,
            n_double: j.uint("num_layers")?,
            n_single: j.uint("num_single_layers")?,
            joint: j.uint("joint_attention_dim")?,
            in_ch,
            t_ch: j.get("timestep_guidance_channels").and_then(|v| v.as_usize()).unwrap_or(256),
            theta: j.num("rope_theta")?,
            axes,
            eps: j.get("eps").and_then(|v| v.as_f64()).unwrap_or(1e-6) as f32,
        };
        for (what, v) in [("in_channels", cfg.in_ch), ("joint_attention_dim", cfg.joint), ("inner size", cfg.inner), ("mlp size", cfg.mlp), ("timestep channels", cfg.t_ch)] {
            if v % 32 != 0 {
                return Err(format!("{} ({}) must be a multiple of 32", what, v));
            }
        }
        Ok(cfg)
    }
}

struct Double {
    img_qkv: Lin,
    txt_qkv: Lin,
    nq: Buf,
    nk: Buf,
    naq: Buf,
    nak: Buf,
    img_out: Lin,
    txt_out: Lin,
    ff_in: Lin,
    ff_out: Lin,
    ffc_in: Lin,
    ffc_out: Lin,
}

struct Single {
    qkv_mlp: Lin,
    nq: Buf,
    nk: Buf,
    out: Lin,
}

pub struct Flux2 {
    pub cfg: FluxConfig,
    t1: Lin,
    t2: Lin,
    mod_img: Lin,
    mod_txt: Lin,
    mod_single: Lin,
    mod_out: Lin,
    x_emb: Lin,
    ctx_emb: Lin,
    doubles: Vec<Double>,
    singles: Vec<Single>,
    proj_out: Lin,
    scratch: Buf,
    pub weight_bytes: usize,
    /// rounding bits for the q/k RMSNorm (see ops.rs RND_*), matching how PyTorch's RMSNorm rounds
    pub qk_rnd: i32,
}

/// Activation buffers for up to `cap` tokens (text + image).
pub struct Work {
    cap: usize,
    r: Buf,
    n: Buf,
    big: Buf,
    q: Buf,
    k: Buf,
    v: Buf,
    cat: Buf,
    cos: Buf,
    sin: Buf,
    small: Buf,
    modb: Buf,
    modv: Buf,
}

impl Work {
    pub fn new(cfg: &FluxConfig, cap: usize) -> Result<Work, String> {
        let (d, m) = (cfg.inner, cfg.mlp);
        let wide = (3 * d + 2 * m).max(2 * m);
        Ok(Work {
            cap,
            r: Buf::new(cap * d * 4)?,
            n: Buf::new(cap * d * 2)?,
            big: Buf::new(cap * wide * 2)?,
            q: Buf::new(cap * d * 2)?,
            k: Buf::new(cap * d * 2)?,
            v: Buf::new(cap * d * 2)?,
            cat: Buf::new(cap * (d + m) * 2)?,
            cos: Buf::new(cap * 128 * 4)?,
            sin: Buf::new(cap * 128 * 4)?,
            small: Buf::new((cfg.t_ch + 2 * d) * 4)?,
            modb: Buf::new(17 * d * 2)?,
            modv: Buf::new(17 * d * 4)?,
        })
    }
    pub fn bytes(&self) -> usize {
        [&self.r, &self.n, &self.big, &self.q, &self.k, &self.v, &self.cat, &self.cos, &self.sin, &self.small, &self.modb, &self.modv].iter().map(|b| b.bytes).sum()
    }

    /// Rotary position tables for the given token positions (text rows first, then image rows), as diffusers'
    /// Flux2PosEmbed: per axis, angles pos * theta^(-2j/dim) in f64, each pair of columns sharing one angle.
    pub fn set_positions(&self, cfg: &FluxConfig, ids: &[[f32; 4]]) {
        assert!(ids.len() <= self.cap);
        let (cos, sin) = rope_table(ids, cfg.theta, &cfg.axes);
        self.cos.write(0, &cos);
        self.sin.write(0, &sin);
    }
}

pub fn rope_table(ids: &[[f32; 4]], theta: f64, axes: &[usize]) -> (Vec<f32>, Vec<f32>) {
    let mut cos = vec![0f32; ids.len() * 128];
    let mut sin = vec![0f32; ids.len() * 128];
    for (r, id) in ids.iter().enumerate() {
        let mut col = 0;
        for (a, &dim) in axes.iter().enumerate() {
            let pos = id[a] as f64;
            for j in 0..dim / 2 {
                let freq = 1.0 / theta.powf((2 * j) as f64 / dim as f64);
                let (s, c) = (pos * freq).sin_cos();
                for e in 0..2 {
                    cos[r * 128 + col + 2 * j + e] = c as f32;
                    sin[r * 128 + col + 2 * j + e] = s as f32;
                }
            }
            col += dim;
        }
    }
    (cos, sin)
}

/// Sinusoidal timestep features as diffusers' get_timestep_embedding(flip_sin_to_cos=True, shift 0): [cos, sin], f32.
pub fn time_proj(t: f32, ch: usize) -> Vec<f32> {
    let half = ch / 2;
    let mut v = vec![0f32; ch];
    let l = -(10000f64.ln() as f32);
    for i in 0..half {
        let f = (l * i as f32 / half as f32).exp();
        let a = t * f;
        v[i] = a.cos();
        v[half + i] = a.sin();
    }
    v
}

fn nm(p: &str, s: &str) -> String {
    format!("{}{}", p, s)
}

impl Flux2 {
    pub fn load(st: &SafeTensors, g: &Gpu, cfg: FluxConfig, q8: bool) -> Result<Flux2, String> {
        let ld = Loader::new(st, g, q8);
        let d = cfg.inner;
        let mut doubles = Vec::new();
        for i in 0..cfg.n_double {
            let p = format!("transformer_blocks.{}.", i);
            doubles.push(Double {
                img_qkv: ld.lin(&[nm(&p, "attn.to_q.weight"), nm(&p, "attn.to_k.weight"), nm(&p, "attn.to_v.weight")], false)?,
                txt_qkv: ld.lin(&[nm(&p, "attn.add_q_proj.weight"), nm(&p, "attn.add_k_proj.weight"), nm(&p, "attn.add_v_proj.weight")], false)?,
                nq: ld.bf16v(&nm(&p, "attn.norm_q.weight"), 128)?,
                nk: ld.bf16v(&nm(&p, "attn.norm_k.weight"), 128)?,
                naq: ld.bf16v(&nm(&p, "attn.norm_added_q.weight"), 128)?,
                nak: ld.bf16v(&nm(&p, "attn.norm_added_k.weight"), 128)?,
                img_out: ld.lin1(&nm(&p, "attn.to_out.0.weight"), false)?,
                txt_out: ld.lin1(&nm(&p, "attn.to_add_out.weight"), false)?,
                ff_in: ld.lin1(&nm(&p, "ff.linear_in.weight"), false)?,
                ff_out: ld.lin1(&nm(&p, "ff.linear_out.weight"), false)?,
                ffc_in: ld.lin1(&nm(&p, "ff_context.linear_in.weight"), false)?,
                ffc_out: ld.lin1(&nm(&p, "ff_context.linear_out.weight"), false)?,
            });
        }
        let mut singles = Vec::new();
        for i in 0..cfg.n_single {
            let p = format!("single_transformer_blocks.{}.", i);
            singles.push(Single {
                qkv_mlp: ld.lin1(&nm(&p, "attn.to_qkv_mlp_proj.weight"), false)?,
                nq: ld.bf16v(&nm(&p, "attn.norm_q.weight"), 128)?,
                nk: ld.bf16v(&nm(&p, "attn.norm_k.weight"), 128)?,
                out: ld.lin1(&nm(&p, "attn.to_out.weight"), false)?,
            });
        }
        let f = Flux2 {
            t1: ld.lin1("time_guidance_embed.timestep_embedder.linear_1.weight", false)?,
            t2: ld.lin1("time_guidance_embed.timestep_embedder.linear_2.weight", false)?,
            mod_img: ld.lin1("double_stream_modulation_img.linear.weight", false)?,
            mod_txt: ld.lin1("double_stream_modulation_txt.linear.weight", false)?,
            mod_single: ld.lin1("single_stream_modulation.linear.weight", false)?,
            mod_out: ld.lin1("norm_out.linear.weight", false)?,
            x_emb: ld.lin1("x_embedder.weight", false)?,
            ctx_emb: ld.lin1("context_embedder.weight", false)?,
            proj_out: ld.lin1("proj_out.weight", false)?,
            doubles,
            singles,
            scratch: ld.scratch()?,
            weight_bytes: 0,
            qk_rnd: RND_NORM_TWICE,
            cfg,
        };
        // shape checks that would otherwise only show up as wrong pictures
        let c = &f.cfg;
        let want = [
            (f.t1.n, f.t1.k, d, c.t_ch, "timestep linear_1"),
            (f.mod_img.n, f.mod_img.k, 6 * d, d, "double_stream_modulation_img"),
            (f.mod_single.n, f.mod_single.k, 3 * d, d, "single_stream_modulation"),
            (f.mod_out.n, f.mod_out.k, 2 * d, d, "norm_out.linear"),
            (f.x_emb.n, f.x_emb.k, d, c.in_ch, "x_embedder"),
            (f.ctx_emb.n, f.ctx_emb.k, d, c.joint, "context_embedder"),
            (f.proj_out.n, f.proj_out.k, c.in_ch, d, "proj_out"),
        ];
        for (n, k, wn, wk, what) in want {
            if n != wn || k != wk {
                return Err(format!("{} is {}x{}, expected {}x{}", what, n, k, wn, wk));
            }
        }
        for b in &f.doubles {
            if b.img_qkv.n != 3 * d || b.ff_in.n != 2 * c.mlp || b.ff_out.k != c.mlp {
                return Err("double block weights do not match the config".into());
            }
        }
        for b in &f.singles {
            if b.qkv_mlp.n != 3 * d + 2 * c.mlp || b.out.k != d + c.mlp {
                return Err("single block weights do not match the config".into());
            }
        }
        let weight_bytes = ld.total_bytes.get();
        Ok(Flux2 { weight_bytes, ..f })
    }

    /// One evaluation of the model (one denoising step).
    /// x_img: bf16 [s_img][in_ch] image tokens (noisy latents, then reference-image latents); txt: bf16
    /// [s_txt][joint] text features. Positions must already be set in `w`. t: the timestep as passed to diffusers'
    /// transformer (sigma, 0..1). out: f32 [n_out][in_ch] predicted velocity for the first n_out image tokens.
    /// dbg collects intermediate results for the checks against the official code.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(&self, g: &Gpu, w: &Work, x_img: DevPtr, s_img: usize, txt: DevPtr, s_txt: usize, t: f32, n_out: usize, out: DevPtr, mut dbg: Option<&mut Vec<(String, Vec<f32>)>>) {
        let c = &self.cfg;
        let (d, m, h) = (c.inner, c.mlp, c.heads);
        let s = s_txt + s_img;
        assert!(s <= w.cap && n_out <= s_img);
        let sc = &self.scratch;
        let f32_at = |b: &Buf, row: usize, ld: usize| b.ptr + (row * ld * 4) as u64;
        let bf_at = |b: &Buf, row: usize, ld: usize| b.ptr + (row * ld * 2) as u64;

        // timestep -> embedding -> all modulation vectors. diffusers runs this in bf16: the timestep is rounded to
        // bf16, times 1000, rounded again; every linear output is bf16.
        let tin = rbf(rbf(t) * 1000.0);
        let tp = to_bf16(&time_proj(tin, c.t_ch));
        let tp_ptr = w.small.ptr; // bf16 [t_ch]
        let h1 = w.small.ptr + (c.t_ch * 2) as u64; // f32 [d]
        let tb = h1 + (d * 4) as u64; // bf16 [d]
        let tb2 = tb + (d * 2) as u64; // bf16 [d]
        w.small.write(0, &tp);
        self.t1.run(g, sc, tp_ptr, c.t_ch, 1, tb2, d, EPI_BF16, 0, 0);
        g.bf16_to_f32(tb2, h1, d);
        g.silu_to_bf16(h1, tb, d);
        self.t2.run(g, sc, tb, d, 1, tb2, d, EPI_BF16, 0, 0); // temb, bf16 like the reference
        g.bf16_to_f32(tb2, h1, d);
        if let Some(v) = dbg.as_deref_mut() {
            v.push(("temb".into(), w.small.read::<f32>(c.t_ch * 2, d)));
        }
        g.silu_to_bf16(h1, tb, d);
        let modv = |i: usize| w.modv.ptr + (i * d * 4) as u64;
        for (lin, at) in [(&self.mod_img, 0usize), (&self.mod_txt, 6), (&self.mod_single, 12), (&self.mod_out, 15)] {
            let b = w.modb.ptr + (at * d * 2) as u64;
            lin.run(g, sc, tb, d, 1, b, lin.n, EPI_BF16, 0, 0);
            g.bf16_to_f32(b, modv(at), lin.n);
        }

        // embed the tokens (outputs rounded to bf16 like the reference, then kept in the f32 stream)
        self.ctx_emb.run(g, sc, txt, c.joint, s_txt, w.n.ptr, d, EPI_BF16, 0, 0);
        self.x_emb.run(g, sc, x_img, c.in_ch, s_img, bf_at(&w.n, s_txt, d), d, EPI_BF16, 0, 0);
        g.bf16_to_f32(w.n.ptr, w.r.ptr, s * d);

        let ldc = d + m; // row stride of `cat`
        let attention = |wq: [DevPtr; 4], split: usize, ldq: usize| {
            g.qk_prep(w.big.ptr, ldq, 0, d, 2 * d, s, h, h, wq, split, w.cos.ptr, w.sin.ptr, ROPE_PAIRS, self.qk_rnd, c.eps, w.q.ptr, w.k.ptr, w.v.ptr);
            g.flash_attn(w.q.ptr, w.k.ptr, w.v.ptr, w.cat.ptr, h, h, s, s, ldc, false, s);
        };

        for (bi, b) in self.doubles.iter().enumerate() {
            let (ri, rt) = (f32_at(&w.r, s_txt, d), w.r.ptr);
            let (ni, nt) = (bf_at(&w.n, s_txt, d), w.n.ptr);
            // attention: image rows use to_q/k/v, text rows add_q/k/v; one attention over all tokens
            g.ln_mod(ri, d, ni, d, s_img, d, modv(0), modv(1), c.eps);
            g.ln_mod(rt, d, nt, d, s_txt, d, modv(6), modv(7), c.eps);
            b.img_qkv.run(g, sc, ni, d, s_img, bf_at(&w.big, s_txt, 3 * d), 3 * d, EPI_BF16, 0, 0);
            b.txt_qkv.run(g, sc, nt, d, s_txt, w.big.ptr, 3 * d, EPI_BF16, 0, 0);
            attention([b.naq.ptr, b.nak.ptr, b.nq.ptr, b.nk.ptr], s_txt, 3 * d);
            b.img_out.run(g, sc, bf_at(&w.cat, s_txt, ldc), ldc, s_img, ri, d, EPI_RESID, modv(2), 0);
            b.txt_out.run(g, sc, w.cat.ptr, ldc, s_txt, rt, d, EPI_RESID, modv(8), 0);
            // feed-forward, separately for image and text rows
            g.ln_mod(ri, d, ni, d, s_img, d, modv(3), modv(4), c.eps);
            b.ff_in.run(g, sc, ni, d, s_img, bf_at(&w.big, s_txt, 2 * m), 2 * m, EPI_BF16, 0, 0);
            g.swiglu(bf_at(&w.big, s_txt, 2 * m), 2 * m, m, bf_at(&w.cat, s_txt, ldc), ldc, s_img);
            b.ff_out.run(g, sc, bf_at(&w.cat, s_txt, ldc), ldc, s_img, ri, d, EPI_RESID, modv(5), 0);
            g.ln_mod(rt, d, nt, d, s_txt, d, modv(9), modv(10), c.eps);
            b.ffc_in.run(g, sc, nt, d, s_txt, w.big.ptr, 2 * m, EPI_BF16, 0, 0);
            g.swiglu(w.big.ptr, 2 * m, m, w.cat.ptr, ldc, s_txt);
            b.ffc_out.run(g, sc, w.cat.ptr, ldc, s_txt, rt, d, EPI_RESID, modv(11), 0);
            if let Some(v) = dbg.as_deref_mut() {
                v.push((format!("double{}_txt", bi), w.r.read::<f32>(0, s_txt * d)));
                v.push((format!("double{}_img", bi), w.r.read::<f32>(s_txt * d * 4, s_img * d)));
            }
        }

        let ldw = 3 * d + 2 * m;
        for (bi, b) in self.singles.iter().enumerate() {
            // attention and feed-forward side by side from one input projection, one output projection
            g.ln_mod(w.r.ptr, d, w.n.ptr, d, s, d, modv(12), modv(13), c.eps);
            b.qkv_mlp.run(g, sc, w.n.ptr, d, s, w.big.ptr, ldw, EPI_BF16, 0, 0);
            attention([b.nq.ptr, b.nk.ptr, b.nq.ptr, b.nk.ptr], 0, ldw);
            g.swiglu(w.big.ptr + (3 * d * 2) as u64, ldw, m, w.cat.ptr + (d * 2) as u64, ldc, s);
            b.out.run(g, sc, w.cat.ptr, ldc, s, w.r.ptr, d, EPI_RESID, modv(14), 0);
            if let Some(v) = dbg.as_deref_mut() {
                v.push((format!("single{}", bi), w.r.read::<f32>(0, s * d)));
            }
        }

        // final norm (AdaLayerNormContinuous: scale comes first, then shift) and projection to latent channels
        g.ln_mod(f32_at(&w.r, s_txt, d), d, w.n.ptr, d, n_out, d, modv(16), modv(15), c.eps);
        self.proj_out.run(g, sc, w.n.ptr, d, n_out, w.big.ptr, c.in_ch, EPI_BF16, 0, 0);
        g.bf16_to_f32(w.big.ptr, out, n_out * c.in_ch);
        if let Some(v) = dbg.as_deref_mut() {
            let o: Vec<f32> = crate::cuda::read_f32(out, n_out * c.in_ch);
            v.push(("out".into(), o));
        }
    }
}
