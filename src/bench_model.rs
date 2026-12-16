//! Full-size speed and memory test with stand-in weights: the real FLUX.2 [klein] 4B, Qwen3-4B and decoder layer
//! sizes filled with pseudo-random numbers, so the graphics card does exactly the work of a real still without the
//! model files. (The pictures are meaningless; the timings and memory use are real.)

use crate::cuda::{Buf, Gpu};
use crate::flux2::{Flux2, FluxConfig, Work};
use crate::json::Json;
use crate::num::*;
use crate::pipeline::positions;
use crate::qwen3::{Qwen3, QwenConfig};
use crate::safetensors::SafeTensors;
use crate::vae::{Vae, VaeConfig};
use std::time::Instant;

const FLUX_CFG: &str = r#"{"patch_size":1,"in_channels":128,"num_layers":5,"num_single_layers":20,"attention_head_dim":128,
"num_attention_heads":24,"joint_attention_dim":7680,"timestep_guidance_channels":256,"mlp_ratio":3.0,
"axes_dims_rope":[32,32,32,32],"rope_theta":2000,"eps":1e-6,"guidance_embeds":false}"#;
const VAE_CFG: &str = r#"{"block_out_channels":[128,256,512,512],"layers_per_block":2,"latent_channels":32,
"norm_num_groups":32,"batch_norm_eps":0.0001,"patch_size":[2,2]}"#;
const QWEN_CFG: &str = r#"{"hidden_size":2560,"num_hidden_layers":36,"num_attention_heads":32,"num_key_value_heads":8,
"head_dim":128,"intermediate_size":9728,"rms_norm_eps":1e-6,"rope_theta":1000000,"vocab_size":151936}"#;

type Entries = Vec<(String, Vec<usize>)>;

fn push(v: &mut Entries, name: String, shape: Vec<usize>) {
    v.push((name, shape));
}

pub fn flux_entries(c: &FluxConfig) -> Entries {
    let (d, m) = (c.inner, c.mlp);
    let mut v = Entries::new();
    push(&mut v, "time_guidance_embed.timestep_embedder.linear_1.weight".into(), vec![d, c.t_ch]);
    push(&mut v, "time_guidance_embed.timestep_embedder.linear_2.weight".into(), vec![d, d]);
    push(&mut v, "double_stream_modulation_img.linear.weight".into(), vec![6 * d, d]);
    push(&mut v, "double_stream_modulation_txt.linear.weight".into(), vec![6 * d, d]);
    push(&mut v, "single_stream_modulation.linear.weight".into(), vec![3 * d, d]);
    push(&mut v, "norm_out.linear.weight".into(), vec![2 * d, d]);
    push(&mut v, "x_embedder.weight".into(), vec![d, c.in_ch]);
    push(&mut v, "context_embedder.weight".into(), vec![d, c.joint]);
    push(&mut v, "proj_out.weight".into(), vec![c.in_ch, d]);
    for i in 0..c.n_double {
        let p = format!("transformer_blocks.{}.", i);
        for n in ["attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj", "attn.to_add_out"] {
            push(&mut v, format!("{}{}.weight", p, n), vec![d, d]);
        }
        for n in ["attn.norm_q", "attn.norm_k", "attn.norm_added_q", "attn.norm_added_k"] {
            push(&mut v, format!("{}{}.weight", p, n), vec![128]);
        }
        for f in ["ff", "ff_context"] {
            push(&mut v, format!("{}{}.linear_in.weight", p, f), vec![2 * m, d]);
            push(&mut v, format!("{}{}.linear_out.weight", p, f), vec![d, m]);
        }
    }
    for i in 0..c.n_single {
        let p = format!("single_transformer_blocks.{}.attn.", i);
        push(&mut v, format!("{}to_qkv_mlp_proj.weight", p), vec![3 * d + 2 * m, d]);
        push(&mut v, format!("{}to_out.weight", p), vec![d, d + m]);
        push(&mut v, format!("{}norm_q.weight", p), vec![128]);
        push(&mut v, format!("{}norm_k.weight", p), vec![128]);
    }
    v
}

pub fn vae_entries(c: &VaeConfig) -> Entries {
    fn conv(v: &mut Entries, p: &str, cout: usize, cin: usize, k: usize) {
        push(v, format!("{}.weight", p), vec![cout, cin, k, k]);
        push(v, format!("{}.bias", p), vec![cout]);
    }
    fn norm(v: &mut Entries, p: &str, ch: usize) {
        push(v, format!("{}.weight", p), vec![ch]);
        push(v, format!("{}.bias", p), vec![ch]);
    }
    fn res(v: &mut Entries, p: &str, cin: usize, cout: usize) {
        norm(v, &format!("{}.norm1", p), cin);
        conv(v, &format!("{}.conv1", p), cout, cin, 3);
        norm(v, &format!("{}.norm2", p), cout);
        conv(v, &format!("{}.conv2", p), cout, cout, 3);
        if cin != cout {
            conv(v, &format!("{}.conv_shortcut", p), cout, cin, 1);
        }
    }
    fn mid(v: &mut Entries, p: &str, ch: usize) {
        res(v, &format!("{}.resnets.0", p), ch, ch);
        norm(v, &format!("{}.attentions.0.group_norm", p), ch);
        for n in ["to_q", "to_k", "to_v", "to_out.0"] {
            push(v, format!("{}.attentions.0.{}.weight", p, n), vec![ch, ch]);
            push(v, format!("{}.attentions.0.{}.bias", p, n), vec![ch]);
        }
        res(v, &format!("{}.resnets.1", p), ch, ch);
    }
    let mut v = Entries::new();
    let (b, lc) = (&c.blocks, c.latent);
    conv(&mut v, "encoder.conv_in", b[0], 3, 3);
    let mut prev = b[0];
    for (i, &oc) in b.iter().enumerate() {
        for j in 0..c.layers {
            res(&mut v, &format!("encoder.down_blocks.{}.resnets.{}", i, j), if j == 0 { prev } else { oc }, oc);
        }
        if i + 1 < b.len() {
            conv(&mut v, &format!("encoder.down_blocks.{}.downsamplers.0.conv", i), oc, oc, 3);
        }
        prev = oc;
    }
    let top = *b.last().unwrap();
    mid(&mut v, "encoder.mid_block", top);
    norm(&mut v, "encoder.conv_norm_out", top);
    conv(&mut v, "encoder.conv_out", 2 * lc, top, 3);
    conv(&mut v, "quant_conv", 2 * lc, 2 * lc, 1);
    conv(&mut v, "post_quant_conv", lc, lc, 1);
    let rev: Vec<usize> = c.dec_blocks.iter().rev().cloned().collect();
    conv(&mut v, "decoder.conv_in", rev[0], lc, 3);
    mid(&mut v, "decoder.mid_block", rev[0]);
    let mut prev = rev[0];
    for (i, &oc) in rev.iter().enumerate() {
        for j in 0..c.layers + 1 {
            res(&mut v, &format!("decoder.up_blocks.{}.resnets.{}", i, j), if j == 0 { prev } else { oc }, oc);
        }
        if i + 1 < rev.len() {
            conv(&mut v, &format!("decoder.up_blocks.{}.upsamplers.0.conv", i), oc, oc, 3);
        }
        prev = oc;
    }
    norm(&mut v, "decoder.conv_norm_out", c.dec_blocks[0]);
    conv(&mut v, "decoder.conv_out", 3, c.dec_blocks[0], 3);
    push(&mut v, "bn.running_mean".into(), vec![4 * lc]);
    push(&mut v, "bn.running_var".into(), vec![4 * lc]);
    v
}

pub fn qwen_entries(c: &QwenConfig, layers: usize) -> Entries {
    let (h, q, kv) = (c.hidden, c.heads * 128, c.kv_heads * 128);
    let mut v = Entries::new();
    push(&mut v, "model.embed_tokens.weight".into(), vec![c.vocab, h]);
    for i in 0..layers {
        let p = format!("model.layers.{}.", i);
        push(&mut v, format!("{}input_layernorm.weight", p), vec![h]);
        push(&mut v, format!("{}post_attention_layernorm.weight", p), vec![h]);
        push(&mut v, format!("{}self_attn.q_proj.weight", p), vec![q, h]);
        push(&mut v, format!("{}self_attn.k_proj.weight", p), vec![kv, h]);
        push(&mut v, format!("{}self_attn.v_proj.weight", p), vec![kv, h]);
        push(&mut v, format!("{}self_attn.o_proj.weight", p), vec![h, q]);
        push(&mut v, format!("{}self_attn.q_norm.weight", p), vec![128]);
        push(&mut v, format!("{}self_attn.k_norm.weight", p), vec![128]);
        push(&mut v, format!("{}mlp.gate_proj.weight", p), vec![c.inter, h]);
        push(&mut v, format!("{}mlp.up_proj.weight", p), vec![c.inter, h]);
        push(&mut v, format!("{}mlp.down_proj.weight", p), vec![h, c.inter]);
    }
    v
}

fn gb(b: usize) -> f64 {
    b as f64 / 1e9
}

fn arg_size(args: &[String], key: &str, default: (usize, usize)) -> (usize, usize) {
    if let Some(i) = args.iter().position(|a| a == key) {
        if let Some((w, h)) = args.get(i + 1).and_then(|s| s.split_once('x')) {
            if let (Ok(w), Ok(h)) = (w.parse(), h.parse()) {
                return (w, h);
            }
        }
    }
    default
}

/// Times `n` runs of `f` after one warm-up; returns (fastest, average) in milliseconds.
fn time_ms(g: &Gpu, n: usize, mut f: impl FnMut()) -> (f64, f64) {
    f();
    g.sync();
    let mut v = Vec::new();
    for _ in 0..n {
        let t = Instant::now();
        f();
        g.sync();
        v.push(t.elapsed().as_secs_f64() * 1e3);
    }
    (v.iter().cloned().fold(f64::INFINITY, f64::min), v.iter().sum::<f64>() / n as f64)
}

pub fn run(g: &Gpu, args: &[String]) -> Result<(), String> {
    let q8 = args.iter().any(|a| a == "--q8");
    let (w, h) = arg_size(args, "--size", (1920, 1088));
    let (rw, rh) = if args.iter().any(|a| a == "--noref") { (0, 0) } else { arg_size(args, "--ref", (1360, 768)) };
    if w % 16 != 0 || h % 16 != 0 || rw % 16 != 0 || rh % 16 != 0 {
        return Err("sizes must be multiples of 16".into());
    }
    let fcfg = FluxConfig::from_json(&Json::parse(FLUX_CFG)?)?;
    let vcfg = VaeConfig::from_json(&Json::parse(VAE_CFG)?)?;
    let qcfg = QwenConfig::from_json(&Json::parse(QWEN_CFG)?)?;
    let (free0, _) = g.mem_info();
    let mut low = free0;
    let mut note = |g: &Gpu| low = low.min(g.mem_info().0);
    println!("stand-in weights ({}), picture {}x{}, {}", if q8 { "8-bit" } else { "16-bit" }, w, h, if rw > 0 { format!("reference picture {}x{}", rw, rh) } else { "no reference picture".into() });

    // 1. text encoder (27 of 36 layers), as in real use: encode the prompt, then free it
    let te_ms;
    {
        let st = SafeTensors::random(&qwen_entries(&qcfg, 27), 1);
        let q = Qwen3::load(&st, g, qcfg.clone(), 27, q8)?;
        note(g);
        let ids: Vec<u32> = (0..512u32).map(|i| (i * 7919) % 151936).collect();
        let mut err = None;
        let (best, _) = time_ms(g, 3, || {
            if let Err(e) = q.encode(g, &st, &ids, 60, &[9, 18, 27]) {
                err = Some(e);
            }
        });
        if let Some(e) = err {
            return Err(e);
        }
        note(g);
        te_ms = best;
        println!("  text encoder: {:.2} GB of weights, 512-token prompt in {:.0} ms", gb(q.weight_bytes), best);
    }

    // 2. image model
    let st = SafeTensors::random(&flux_entries(&fcfg), 2);
    let t0 = Instant::now();
    let f = Flux2::load(&st, g, fcfg.clone(), q8)?;
    g.sync();
    let load_s = t0.elapsed().as_secs_f64();
    let (h2, w2, rh2, rw2) = (h / 16, w / 16, rh / 16, rw / 16);
    let (n_img, n_ref, s_txt) = (h2 * w2, rh2 * rw2, 512);
    let work = Work::new(&fcfg, s_txt + n_img + n_ref)?;
    let refs: Vec<(usize, usize)> = if n_ref > 0 { vec![(rh2, rw2)] } else { vec![] };
    work.set_positions(&fcfg, &positions(s_txt, h2, w2, &refs));
    let mut rng = Rng::new(5);
    let txt = Buf::upload(&to_bf16(&rng.normals(s_txt * fcfg.joint, 1.0)))?;
    let x = Buf::upload(&to_bf16(&rng.normals((n_img + n_ref) * fcfg.in_ch, 1.0)))?;
    let out = Buf::new(n_img * fcfg.in_ch * 4)?;
    note(g);
    let (step_best, step_avg) = time_ms(g, 3, || f.forward(g, &work, x.ptr, n_img + n_ref, txt.ptr, s_txt, 0.9, n_img, out.ptr, None));
    note(g);
    let v = out.read::<f32>(0, n_img * fcfg.in_ch);
    let finite = v.iter().all(|x| x.is_finite());
    println!(
        "  image model: {:.2} GB of weights + {:.2} GB working memory, {} tokens; one step {:.0} ms (average {:.0}){}",
        gb(f.weight_bytes),
        gb(work.bytes()),
        s_txt + n_img + n_ref,
        step_best,
        step_avg,
        if finite { "" } else { "  [output not finite]" }
    );
    let _ = load_s;

    // 3. decoder (and encoder for the reference picture)
    let vst = SafeTensors::random(&vae_entries(&vcfg), 3);
    let vae = Vae::load(&vst, g, vcfg.clone(), rw > 0)?;
    let vw = vae.work((h / 8) * (w / 8), rh * rw)?;
    note(g);
    let z = to_bf16(&rng.normals((h / 8) * (w / 8) * vcfg.latent, 1.0));
    let (dec_best, _) = time_ms(g, 2, || {
        vae.decode(g, &vw, &z, h / 8, w / 8, None);
    });
    note(g);
    let mut enc_best = 0.0;
    if rw > 0 {
        let pic = to_bf16(&rng.normals(rh * rw * 3, 0.5));
        let mut err = None;
        enc_best = time_ms(g, 2, || {
            if let Err(e) = vae.encode(g, &vw, &pic, rh, rw, None) {
                err = Some(e);
            }
        })
        .0;
        if let Some(e) = err {
            return Err(e);
        }
        note(g);
    }
    println!("  decoder: {:.2} GB working memory; decode {}x{} in {:.0} ms{}", gb(vw.bytes()), w, h, dec_best, if rw > 0 { format!(", encode the reference picture in {:.0} ms", enc_best) } else { String::new() });
    let total = 4.0 * step_best + dec_best + enc_best;
    println!("  => one 4-step still: about {:.1} s on the graphics card (+ {:.1} s once per new prompt for the text encoder)", total / 1e3, te_ms / 1e3);
    println!("  => most graphics memory in use at once: {:.1} GB (of {:.1} GB that was free)", gb(free0 - low), gb(free0));
    Ok(())
}
