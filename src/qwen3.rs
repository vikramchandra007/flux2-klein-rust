//! The Qwen3 text encoder (transformers' Qwen3ForCausalLM, Apache-2.0), as FLUX.2 [klein] uses it: the hidden states
//! after layers 9, 18 and 27 of 36 are stacked side by side as the image model's text features. Only the layers up
//! to the last one needed are loaded and run.

use crate::cuda::{Buf, Gpu};
use crate::json::Json;
use crate::num::*;
use crate::ops::*;
use crate::safetensors::SafeTensors;
use crate::weights::{Lin, Loader};

#[derive(Clone, Debug)]
pub struct QwenConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub inter: usize,
    pub eps: f32,
    pub theta: f64,
    pub vocab: usize,
}

impl QwenConfig {
    pub fn from_json(j: &Json) -> Result<QwenConfig, String> {
        let hidden = j.uint("hidden_size")?;
        let heads = j.uint("num_attention_heads")?;
        let head_dim = j.get("head_dim").and_then(|v| v.as_usize()).unwrap_or(hidden / heads);
        if head_dim != 128 {
            return Err("only head_dim 128 is supported".into());
        }
        let theta = j
            .get("rope_theta")
            .and_then(|v| v.as_f64())
            .or_else(|| j.get("rope_parameters").and_then(|r| r.get("rope_theta")).and_then(|v| v.as_f64()))
            .ok_or("config: missing rope_theta")?;
        if let Some(rt) = j.get("rope_scaling").and_then(|r| r.get("rope_type").or_else(|| r.get("type"))).and_then(|v| v.as_str()) {
            if rt != "default" {
                return Err(format!("rope scaling '{}' is not supported", rt));
            }
        }
        let cfg = QwenConfig {
            hidden,
            layers: j.uint("num_hidden_layers")?,
            heads,
            kv_heads: j.get("num_key_value_heads").and_then(|v| v.as_usize()).unwrap_or(heads),
            inter: j.uint("intermediate_size")?,
            eps: j.get("rms_norm_eps").and_then(|v| v.as_f64()).unwrap_or(1e-6) as f32,
            theta,
            vocab: j.uint("vocab_size")?,
        };
        if cfg.hidden % 32 != 0 || cfg.inter % 32 != 0 || cfg.heads % cfg.kv_heads != 0 {
            return Err("unsupported text-encoder sizes".into());
        }
        Ok(cfg)
    }
}

struct Layer {
    ln1: Buf,
    qkv: Lin,
    qn: Buf,
    kn: Buf,
    o: Lin,
    ln2: Buf,
    gate_up: Lin,
    down: Lin,
}

pub struct Qwen3 {
    pub cfg: QwenConfig,
    layers: Vec<Layer>,
    scratch: Buf,
    pub weight_bytes: usize,
}

/// Rotary tables as transformers computes them for Qwen3: f32 angles, cos/sin rounded to bf16, halves repeated.
pub fn rope_table(len: usize, theta: f64) -> (Vec<f32>, Vec<f32>) {
    let mut cos = vec![0f32; len * 128];
    let mut sin = vec![0f32; len * 128];
    for p in 0..len {
        for i in 0..64 {
            let inv = 1.0f32 / (theta as f32).powf((2 * i) as f32 / 128.0);
            let a = p as f32 * inv;
            let (c, s) = (rbf(a.cos()), rbf(a.sin()));
            cos[p * 128 + i] = c;
            cos[p * 128 + i + 64] = c;
            sin[p * 128 + i] = s;
            sin[p * 128 + i + 64] = s;
        }
    }
    (cos, sin)
}

impl Qwen3 {
    /// Loads the first `n_layers` layers (FLUX.2 [klein] needs 27 of 36).
    pub fn load(st: &SafeTensors, g: &Gpu, cfg: QwenConfig, n_layers: usize, q8: bool) -> Result<Qwen3, String> {
        if n_layers > cfg.layers {
            return Err(format!("the text encoder has only {} layers", cfg.layers));
        }
        let ld = Loader::new(st, g, q8);
        let h = cfg.hidden;
        let mut layers = Vec::new();
        for i in 0..n_layers {
            let p = format!("model.layers.{}.", i);
            let n = |s: &str| format!("{}{}", p, s);
            let l = Layer {
                ln1: ld.bf16v(&n("input_layernorm.weight"), h)?,
                qkv: ld.lin(&[n("self_attn.q_proj.weight"), n("self_attn.k_proj.weight"), n("self_attn.v_proj.weight")], false)?,
                qn: ld.bf16v(&n("self_attn.q_norm.weight"), 128)?,
                kn: ld.bf16v(&n("self_attn.k_norm.weight"), 128)?,
                o: ld.lin1(&n("self_attn.o_proj.weight"), false)?,
                ln2: ld.bf16v(&n("post_attention_layernorm.weight"), h)?,
                gate_up: ld.lin(&[n("mlp.gate_proj.weight"), n("mlp.up_proj.weight")], false)?,
                down: ld.lin1(&n("mlp.down_proj.weight"), false)?,
            };
            if l.qkv.n != (cfg.heads + 2 * cfg.kv_heads) * 128 || l.qkv.k != h || l.gate_up.n != 2 * cfg.inter || l.down.k != cfg.inter {
                return Err(format!("text-encoder layer {} does not match the config", i));
            }
            layers.push(l);
        }
        let t = st.get("model.embed_tokens.weight")?;
        if t.shape != [cfg.vocab, h] {
            return Err("token embedding table does not match the config".into());
        }
        Ok(Qwen3 { scratch: ld.scratch()?, weight_bytes: ld.total_bytes.get(), cfg, layers })
    }

    /// Runs the prompt tokens (`ids`, right-padded; the first `n_real` are the prompt) and returns the hidden states
    /// after each layer in `out_layers`, side by side: bf16 [len][out_layers.len() * hidden].
    pub fn encode(&self, g: &Gpu, st: &SafeTensors, ids: &[u32], n_real: usize, out_layers: &[usize]) -> Result<Vec<u16>, String> {
        let c = &self.cfg;
        let (len, h) = (ids.len(), c.hidden);
        let last = *out_layers.iter().max().ok_or("no output layers")?;
        if last > self.layers.len() || out_layers.contains(&0) {
            return Err(format!("layer {} is not loaded", last));
        }
        let rows: Vec<usize> = ids.iter().map(|&i| i as usize).collect();
        let emb = st.bf16_rows("model.embed_tokens.weight", &rows)?;
        let (nq, nkv) = (c.heads, c.kv_heads);
        let wq = (nq + 2 * nkv) * 128;
        let r = Buf::upload(&from_bf16(&emb))?; // f32 residual stream
        let xn = Buf::new(len * h * 2)?;
        let big = Buf::new(len * wq.max(2 * c.inter) * 2)?;
        let q = Buf::new(nq * len * 128 * 2)?;
        let k = Buf::new(nkv * len * 128 * 2)?;
        let v = Buf::new(nkv * len * 128 * 2)?;
        let att = Buf::new(len * nq.max(1) * 128 * 2)?;
        let act = Buf::new(len * c.inter * 2)?;
        let (cs, sn) = rope_table(len, c.theta);
        let (cosb, sinb) = (Buf::upload(&cs)?, Buf::upload(&sn)?);
        let width = out_layers.len() * h;
        let outb = Buf::new(len * width * 2)?;
        let sc = &self.scratch;
        for (li, l) in self.layers.iter().take(last).enumerate() {
            g.rms_norm(r.ptr, h, xn.ptr, h, len, h, l.ln1.ptr, c.eps);
            l.qkv.run(g, sc, xn.ptr, h, len, big.ptr, wq, EPI_BF16, 0, 0);
            g.qk_prep(big.ptr, wq, 0, nq * 128, (nq + nkv) * 128, len, nq, nkv, [l.qn.ptr, l.kn.ptr, l.qn.ptr, l.kn.ptr], 0, cosb.ptr, sinb.ptr, ROPE_HALVES, RND_NORM_TWICE | RND_ROPE_BF16, c.eps, q.ptr, k.ptr, v.ptr);
            g.flash_attn(q.ptr, k.ptr, v.ptr, att.ptr, nq, nkv, len, len, nq * 128, true, n_real);
            l.o.run(g, sc, att.ptr, nq * 128, len, r.ptr, h, EPI_RESID, 0, 0);
            g.rms_norm(r.ptr, h, xn.ptr, h, len, h, l.ln2.ptr, c.eps);
            l.gate_up.run(g, sc, xn.ptr, h, len, big.ptr, 2 * c.inter, EPI_BF16, 0, 0);
            g.swiglu(big.ptr, 2 * c.inter, c.inter, act.ptr, c.inter, len);
            l.down.run(g, sc, act.ptr, c.inter, len, r.ptr, h, EPI_RESID, 0, 0);
            if let Some(slot) = out_layers.iter().position(|&o| o == li + 1) {
                g.rows_f32_to_bf16(r.ptr, h, outb.ptr + (slot * h * 2) as u64, width, len, h);
            }
        }
        g.sync();
        Ok(outb.read::<u16>(0, len * width))
    }
}
