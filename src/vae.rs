//! FLUX.2's image decoder and encoder (diffusers AutoencoderKLFlux2, Apache-2.0). Pictures are kept pixel by pixel
//! with the channels of each pixel side by side (NHWC, bf16). 3x3 convolutions run as tiled matrix multiplies on the
//! tensor cores; 1x1 convolutions are plain matrix multiplies.

use crate::cuda::{Buf, DevPtr, Gpu};
use crate::json::Json;
use crate::num::*;
use crate::ops::*;
use crate::safetensors::SafeTensors;
use crate::weights::{Lin, Loader};

#[derive(Clone, Debug)]
pub struct VaeConfig {
    pub blocks: Vec<usize>,
    pub dec_blocks: Vec<usize>,
    pub layers: usize,
    pub latent: usize,
    pub groups: usize,
    pub bn_eps: f32,
}

impl VaeConfig {
    pub fn from_json(j: &Json) -> Result<VaeConfig, String> {
        let list = |k: &str| -> Result<Option<Vec<usize>>, String> {
            match j.get(k) {
                None | Some(Json::Null) => Ok(None),
                Some(v) => Ok(Some(v.as_arr().ok_or(format!("config: bad {}", k))?.iter().map(|x| x.as_usize().ok_or(format!("config: bad {}", k))).collect::<Result<_, _>>()?)),
            }
        };
        let blocks = list("block_out_channels")?.ok_or("config: missing block_out_channels")?;
        let dec_blocks = list("decoder_block_out_channels")?.unwrap_or_else(|| blocks.clone());
        let cfg = VaeConfig {
            blocks,
            dec_blocks,
            layers: j.uint("layers_per_block")?,
            latent: j.uint("latent_channels")?,
            groups: j.uint("norm_num_groups")?,
            bn_eps: j.get("batch_norm_eps").and_then(|v| v.as_f64()).unwrap_or(1e-4) as f32,
        };
        let ps = list("patch_size")?.unwrap_or(vec![2, 2]);
        if ps != [2, 2] {
            return Err("only patch_size [2, 2] is supported".into());
        }
        for &c in cfg.blocks.iter().chain(cfg.dec_blocks.iter()).chain(std::iter::once(&cfg.latent)) {
            if c % 32 != 0 || c % cfg.groups != 0 {
                return Err(format!("channel count {} is not supported", c));
            }
        }
        Ok(cfg)
    }
}

/// 3x3 convolution: weights reordered to [cout][3][3][cin] (cin padded to a multiple of 32), bias f32.
struct Conv3 {
    cin: usize,
    cout: usize,
    w: Buf,
    b: Buf,
}

struct Gn {
    gamma: Buf,
    beta: Buf,
}

struct Res {
    n1: Gn,
    c1: Conv3,
    n2: Gn,
    c2: Conv3,
    sc: Option<Lin>,
}

struct Attn {
    gn: Gn,
    qkv: Lin,
    out: Lin,
}

struct Mid {
    r0: Res,
    attn: Attn,
    r1: Res,
}

struct Level {
    res: Vec<Res>,
    resample: Option<Conv3>,
}

pub struct Decoder {
    pq: Lin,
    conv_in: Conv3,
    mid: Mid,
    ups: Vec<Level>,
    norm_out: Gn,
    conv_out: Conv3,
}

pub struct Encoder {
    conv_in: Conv3,
    downs: Vec<Level>,
    mid: Mid,
    norm_out: Gn,
    conv_out: Conv3,
    quant: Lin,
}

pub struct Vae {
    pub cfg: VaeConfig,
    pub dec: Decoder,
    pub enc: Option<Encoder>,
    /// batch-norm statistics of the 4x-packed latents (128 channels), as stored
    pub bn_mean: Vec<f32>,
    pub bn_var: Vec<f32>,
    scratch: Buf,
    gn_scratch: Buf,
}

struct Ld<'a> {
    l: Loader<'a>,
}

impl<'a> Ld<'a> {
    fn conv3(&self, p: &str, cin_pad: usize) -> Result<Conv3, String> {
        let st = self.l.st;
        let wn = format!("{}.weight", p);
        let t = st.get(&wn)?;
        let (cout, cin) = match t.shape.as_slice() {
            [a, b, 3, 3] => (*a, *b),
            s => return Err(format!("'{}' has shape {:?}, expected a 3x3 convolution", wn, s)),
        };
        let cp = cin_pad.max(cin).div_ceil(32) * 32;
        let src = st.bf16(&wn)?;
        let mut dst = vec![0u16; cout * 9 * cp];
        for co in 0..cout {
            for ci in 0..cin {
                for tap in 0..9 {
                    dst[(co * 9 + tap) * cp + ci] = src[(co * cin + ci) * 9 + tap];
                }
            }
        }
        Ok(Conv3 { cin: cp, cout, w: Buf::upload(&dst)?, b: self.l.f32v(&format!("{}.bias", p), cout)? })
    }
    fn gn(&self, p: &str, c: usize) -> Result<Gn, String> {
        Ok(Gn { gamma: self.l.f32v(&format!("{}.weight", p), c)?, beta: self.l.f32v(&format!("{}.bias", p), c)? })
    }
    fn res(&self, p: &str, cin: usize, cout: usize) -> Result<Res, String> {
        let sc_name = format!("{}.conv_shortcut.weight", p);
        let sc = if self.l.st.has(&sc_name) { Some(self.l.lin1(&sc_name, true)?) } else { None };
        if sc.is_none() && cin != cout {
            return Err(format!("{}: channel change without a shortcut", p));
        }
        Ok(Res {
            n1: self.gn(&format!("{}.norm1", p), cin)?,
            c1: self.conv3(&format!("{}.conv1", p), cin)?,
            n2: self.gn(&format!("{}.norm2", p), cout)?,
            c2: self.conv3(&format!("{}.conv2", p), cout)?,
            sc,
        })
    }
    fn mid(&self, p: &str, c: usize) -> Result<Mid, String> {
        let a = format!("{}.attentions.0", p);
        let n = |s: &str| format!("{}.{}", a, s);
        Ok(Mid {
            r0: self.res(&format!("{}.resnets.0", p), c, c)?,
            attn: Attn {
                gn: self.gn(&n("group_norm"), c)?,
                qkv: self.l.lin(&[n("to_q.weight"), n("to_k.weight"), n("to_v.weight")], true)?,
                out: self.l.lin1(&n("to_out.0.weight"), true)?,
            },
            r1: self.res(&format!("{}.resnets.1", p), c, c)?,
        })
    }
}

/// Three activation buffers plus the attention workspace.
pub struct VaeWork {
    bufs: [Buf; 3],
    cap: usize,
    max_p: usize,
    qkv: Buf,
    vt: Buf,
    s: Buf,
    p: Buf,
    rows: usize,
}

impl VaeWork {
    /// Use at most `r` rows per attention chunk (tests use this to exercise the chunked path on small pictures).
    pub fn limit_rows(&mut self, r: usize) {
        self.rows = self.rows.min(r).max(1);
    }

    pub fn bytes(&self) -> usize {
        3 * self.bufs[0].bytes + self.qkv.bytes + self.vt.bytes + self.s.bytes + self.p.bytes
    }
}

impl Vae {
    pub fn load(st: &SafeTensors, g: &Gpu, cfg: VaeConfig, with_encoder: bool) -> Result<Vae, String> {
        let ld = Ld { l: Loader::new(st, g, false) };
        let dc = &cfg.dec_blocks;
        let top = *dc.last().unwrap();
        let mut ups = Vec::new();
        let rev: Vec<usize> = dc.iter().rev().cloned().collect();
        let mut prev = rev[0];
        for (i, &oc) in rev.iter().enumerate() {
            let mut res = Vec::new();
            for j in 0..cfg.layers + 1 {
                res.push(ld.res(&format!("decoder.up_blocks.{}.resnets.{}", i, j), if j == 0 { prev } else { oc }, oc)?);
            }
            let resample = if i + 1 < rev.len() { Some(ld.conv3(&format!("decoder.up_blocks.{}.upsamplers.0.conv", i), oc)?) } else { None };
            ups.push(Level { res, resample });
            prev = oc;
        }
        let dec = Decoder {
            pq: ld.l.lin1("post_quant_conv.weight", true)?,
            conv_in: ld.conv3("decoder.conv_in", cfg.latent)?,
            mid: ld.mid("decoder.mid_block", top)?,
            ups,
            norm_out: ld.gn("decoder.conv_norm_out", dc[0])?,
            conv_out: ld.conv3("decoder.conv_out", dc[0])?,
        };
        let enc = if with_encoder {
            let bc = &cfg.blocks;
            let mut downs = Vec::new();
            let mut prev = bc[0];
            for (i, &oc) in bc.iter().enumerate() {
                let mut res = Vec::new();
                for j in 0..cfg.layers {
                    res.push(ld.res(&format!("encoder.down_blocks.{}.resnets.{}", i, j), if j == 0 { prev } else { oc }, oc)?);
                }
                let resample = if i + 1 < bc.len() { Some(ld.conv3(&format!("encoder.down_blocks.{}.downsamplers.0.conv", i), oc)?) } else { None };
                downs.push(Level { res, resample });
                prev = oc;
            }
            let ctop = *bc.last().unwrap();
            Some(Encoder {
                conv_in: ld.conv3("encoder.conv_in", 32)?,
                downs,
                mid: ld.mid("encoder.mid_block", ctop)?,
                norm_out: ld.gn("encoder.conv_norm_out", ctop)?,
                conv_out: ld.conv3("encoder.conv_out", ctop)?,
                quant: ld.l.lin1("quant_conv.weight", true)?,
            })
        } else {
            None
        };
        let bn_mean = st.f32("bn.running_mean")?;
        let bn_var = st.f32("bn.running_var")?;
        if bn_mean.len() != 4 * cfg.latent || bn_var.len() != 4 * cfg.latent {
            return Err("batch-norm statistics do not match the latent size".into());
        }
        Ok(Vae { scratch: ld.l.scratch()?, gn_scratch: Buf::new(cfg.groups.max(32) * 24)?, cfg, dec, enc, bn_mean, bn_var })
    }

    /// Workspace for decoding latents of up to `latent_px` pixels and (if the encoder is loaded) encoding pictures
    /// of up to `picture_px` pixels. Sized by walking every layer's real width and picture size.
    pub fn work(&self, latent_px: usize, picture_px: usize) -> Result<VaeWork, String> {
        let cfg = &self.cfg;
        let mut cap = 0usize;
        // decoder: latent size, widening to the top width, then each level upsamples before narrowing
        let rev: Vec<usize> = cfg.dec_blocks.iter().rev().cloned().collect();
        let mut px = latent_px;
        cap = cap.max(px * cfg.latent.max(rev[0]));
        let mut prev = rev[0];
        for (i, &oc) in rev.iter().enumerate() {
            cap = cap.max(px * prev.max(oc));
            if i + 1 < rev.len() {
                px *= 4;
                cap = cap.max(px * oc);
            }
            prev = oc;
        }
        cap = cap.max(px * 3);
        let mut attn_px = latent_px;
        // encoder: padded input, then each level narrows the picture by 2 per side
        if self.enc.is_some() && picture_px > 0 {
            let mut px = picture_px;
            cap = cap.max(px * 32).max(px * cfg.blocks[0]);
            let mut prev = cfg.blocks[0];
            for (i, &oc) in cfg.blocks.iter().enumerate() {
                cap = cap.max(px * prev.max(oc));
                if i + 1 < cfg.blocks.len() {
                    px = px.div_ceil(4);
                    cap = cap.max(px * oc);
                }
                prev = oc;
            }
            cap = cap.max(px * 2 * cfg.latent);
            attn_px = attn_px.max(px);
        }
        let c = *cfg.blocks.last().unwrap().max(cfg.dec_blocks.last().unwrap());
        let p = attn_px.max(1);
        let p32 = p.div_ceil(32) * 32;
        let rows = ((128usize << 20) / (p * 4)).clamp(64, p.max(64)); // score chunk of about 128 MB
        Ok(VaeWork {
            bufs: [Buf::new(cap * 2)?, Buf::new(cap * 2)?, Buf::new(cap * 2)?],
            cap,
            max_p: p,
            qkv: Buf::new(p * 3 * c * 2)?,
            vt: Buf::new(c * p32 * 2)?,
            s: Buf::new(rows * p * 4)?,
            p: Buf::new(rows * p32 * 2)?,
            rows,
        })
    }

    /// How many picture pixels one latent pixel covers per side (2^(levels-1); FLUX.2: 8).
    pub fn scale(&self) -> usize {
        1 << (self.cfg.blocks.len() - 1)
    }

    fn gn(&self, g: &Gpu, n: &Gn, x: DevPtr, y: DevPtr, p: usize, c: usize, act: bool) {
        g.group_norm(x, y, p, c, self.cfg.groups, n.gamma.ptr, n.beta.ptr, 1e-6, act, &self.gn_scratch);
    }

    fn others(a: usize) -> (usize, usize) {
        ((a + 1) % 3, (a + 2) % 3)
    }

    /// ResnetBlock2D: x + conv2(silu(gn2(conv1(silu(gn1(x)))))), with a 1x1 shortcut when the width changes.
    fn res(&self, g: &Gpu, w: &VaeWork, r: &Res, a: usize, h: usize, wd: usize, cin: usize) -> usize {
        let (b, c) = Self::others(a);
        let p = h * wd;
        let cout = r.c1.cout;
        assert!(p * cin.max(cout) <= w.cap);
        self.gn(g, &r.n1, w.bufs[a].ptr, w.bufs[b].ptr, p, cin, true);
        g.conv3x3(w.bufs[b].ptr, h, wd, cin, r.c1.w.ptr, cout, r.c1.b.ptr, w.bufs[c].ptr, 1, 1, false, 0);
        self.gn(g, &r.n2, w.bufs[c].ptr, w.bufs[c].ptr, p, cout, true);
        if let Some(sc) = &r.sc {
            sc.run(g, &self.scratch, w.bufs[a].ptr, cin, p, w.bufs[b].ptr, cout, EPI_BF16, 0, 0);
            g.conv3x3(w.bufs[c].ptr, h, wd, cout, r.c2.w.ptr, cout, r.c2.b.ptr, w.bufs[a].ptr, 1, 1, false, w.bufs[b].ptr);
            a
        } else {
            g.conv3x3(w.bufs[c].ptr, h, wd, cout, r.c2.w.ptr, cout, r.c2.b.ptr, w.bufs[b].ptr, 1, 1, false, w.bufs[a].ptr);
            b
        }
    }

    /// Single-head self-attention over all pixels (the middle block), computed in row chunks.
    fn attn(&self, g: &Gpu, w: &VaeWork, at: &Attn, a: usize, p: usize, c: usize) -> usize {
        let (b, o) = Self::others(a);
        assert!(p <= w.max_p && 3 * c * p * 2 <= w.qkv.bytes, "attention workspace too small");
        // keys beyond p (up to the next multiple of 32) must count as zero in the second multiply
        let p32 = p.div_ceil(32) * 32;
        crate::cuda::memset0(w.vt.ptr, c * p32 * 2);
        crate::cuda::memset0(w.p.ptr, w.rows * p32 * 2);
        self.gn(g, &at.gn, w.bufs[a].ptr, w.bufs[b].ptr, p, c, false);
        at.qkv.run(g, &self.scratch, w.bufs[b].ptr, c, p, w.qkv.ptr, 3 * c, EPI_BF16, 0, 0);
        g.transpose(w.qkv.ptr + (2 * c * 2) as u64, 3 * c, w.vt.ptr, p32, p, c);
        let scale = 1.0 / (c as f32).sqrt();
        let mut r0 = 0;
        while r0 < p {
            let rows = w.rows.min(p - r0);
            let qp = w.qkv.ptr + (r0 * 3 * c * 2) as u64;
            g.gemm(qp, 3 * c, w.qkv.ptr + (c * 2) as u64, 3 * c, w.s.ptr, p, rows, p, c, EPI_F32, 0, 0, 0);
            g.softmax_rows(w.s.ptr, p, w.p.ptr, p32, rows, p, scale);
            g.gemm(w.p.ptr, p32, w.vt.ptr, p32, w.bufs[o].ptr + (r0 * c * 2) as u64, c, rows, c, p32, EPI_BF16, 0, 0, 0);
            r0 += rows;
        }
        at.out.run(g, &self.scratch, w.bufs[o].ptr, c, p, w.bufs[b].ptr, c, EPI_BF16_RES, 0, w.bufs[a].ptr);
        b
    }

    fn mid(&self, g: &Gpu, w: &VaeWork, m: &Mid, a: usize, h: usize, wd: usize, c: usize) -> usize {
        let a = self.res(g, w, &m.r0, a, h, wd, c);
        let a = self.attn(g, w, &m.attn, a, h * wd, c);
        self.res(g, w, &m.r1, a, h, wd, c)
    }

    /// Latents z: bf16 NHWC [h][w][latent] -> picture bf16 NHWC [8h][8w][3] (values about -1..1).
    pub fn decode(&self, g: &Gpu, w: &VaeWork, z: &[u16], h: usize, wd: usize, mut dbg: Option<&mut Vec<(String, Vec<f32>)>>) -> (Vec<u16>, usize, usize) {
        let d = &self.dec;
        let lc = self.cfg.latent;
        assert_eq!(z.len(), h * wd * lc);
        w.bufs[0].write(0, z);
        let p = h * wd;
        d.pq.run(g, &self.scratch, w.bufs[0].ptr, lc, p, w.bufs[1].ptr, lc, EPI_BF16, 0, 0);
        let top = d.conv_in.cout;
        g.conv3x3(w.bufs[1].ptr, h, wd, lc, d.conv_in.w.ptr, top, d.conv_in.b.ptr, w.bufs[2].ptr, 1, 1, false, 0);
        let mut a = self.mid(g, w, &d.mid, 2, h, wd, top);
        let snap = |v: &mut Vec<(String, Vec<f32>)>, name: String, a: usize, n: usize| v.push((name, from_bf16(&w.bufs[a].read::<u16>(0, n))));
        if let Some(v) = dbg.as_deref_mut() {
            snap(v, "dec_mid".into(), a, p * top);
        }
        let (mut hh, mut ww, mut c) = (h, wd, top);
        for (i, lv) in d.ups.iter().enumerate() {
            for r in &lv.res {
                a = self.res(g, w, r, a, hh, ww, c);
                c = r.c1.cout;
            }
            if let Some(up) = &lv.resample {
                let (b, _) = Self::others(a);
                let (h2, w2) = g.conv3x3(w.bufs[a].ptr, hh, ww, c, up.w.ptr, c, up.b.ptr, w.bufs[b].ptr, 1, 1, true, 0);
                hh = h2;
                ww = w2;
                a = b;
            }
            if let Some(v) = dbg.as_deref_mut() {
                snap(v, format!("dec_up{}", i), a, hh * ww * c);
            }
        }
        self.gn(g, &d.norm_out, w.bufs[a].ptr, w.bufs[a].ptr, hh * ww, c, true);
        let (b, _) = Self::others(a);
        g.conv3x3(w.bufs[a].ptr, hh, ww, c, d.conv_out.w.ptr, d.conv_out.cout, d.conv_out.b.ptr, w.bufs[b].ptr, 1, 1, false, 0);
        g.sync();
        let n = hh * ww * d.conv_out.cout;
        (w.bufs[b].read::<u16>(0, n), hh, ww)
    }

    /// Picture: bf16 NHWC [h][w][3] (values -1..1) -> latent means bf16 NHWC [h/8][w/8][latent].
    pub fn encode(&self, g: &Gpu, w: &VaeWork, img: &[u16], h: usize, wd: usize, mut dbg: Option<&mut Vec<(String, Vec<f32>)>>) -> Result<(Vec<u16>, usize, usize), String> {
        let e = self.enc.as_ref().ok_or("the encoder was not loaded")?;
        assert_eq!(img.len(), h * wd * 3);
        let cp = e.conv_in.cin;
        let mut padded = vec![0u16; h * wd * cp];
        for i in 0..h * wd {
            padded[i * cp..i * cp + 3].copy_from_slice(&img[i * 3..i * 3 + 3]);
        }
        w.bufs[0].write(0, &padded);
        let c0 = e.conv_in.cout;
        g.conv3x3(w.bufs[0].ptr, h, wd, cp, e.conv_in.w.ptr, c0, e.conv_in.b.ptr, w.bufs[1].ptr, 1, 1, false, 0);
        let (mut a, mut hh, mut ww, mut c) = (1usize, h, wd, c0);
        let snap = |v: &mut Vec<(String, Vec<f32>)>, name: String, a: usize, n: usize| v.push((name, from_bf16(&w.bufs[a].read::<u16>(0, n))));
        for (i, lv) in e.downs.iter().enumerate() {
            for r in &lv.res {
                a = self.res(g, w, r, a, hh, ww, c);
                c = r.c1.cout;
            }
            if let Some(dn) = &lv.resample {
                let (b, _) = Self::others(a);
                let (h2, w2) = g.conv3x3(w.bufs[a].ptr, hh, ww, c, dn.w.ptr, c, dn.b.ptr, w.bufs[b].ptr, 2, 0, false, 0);
                hh = h2;
                ww = w2;
                a = b;
            }
            if let Some(v) = dbg.as_deref_mut() {
                snap(v, format!("enc_down{}", i), a, hh * ww * c);
            }
        }
        a = self.mid(g, w, &e.mid, a, hh, ww, c);
        if let Some(v) = dbg.as_deref_mut() {
            snap(v, "enc_mid".into(), a, hh * ww * c);
        }
        self.gn(g, &e.norm_out, w.bufs[a].ptr, w.bufs[a].ptr, hh * ww, c, true);
        let (b, o) = Self::others(a);
        let c2 = e.conv_out.cout;
        g.conv3x3(w.bufs[a].ptr, hh, ww, c, e.conv_out.w.ptr, c2, e.conv_out.b.ptr, w.bufs[b].ptr, 1, 1, false, 0);
        e.quant.run(g, &self.scratch, w.bufs[b].ptr, c2, hh * ww, w.bufs[o].ptr, c2, EPI_BF16, 0, 0);
        g.sync();
        let all = w.bufs[o].read::<u16>(0, hh * ww * c2);
        let lc = self.cfg.latent;
        let mut mean = vec![0u16; hh * ww * lc];
        for i in 0..hh * ww {
            mean[i * lc..(i + 1) * lc].copy_from_slice(&all[i * c2..i * c2 + lc]);
        }
        Ok((mean, hh, ww))
    }
}
