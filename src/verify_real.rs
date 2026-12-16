//! Checks against the REAL FLUX.2 [klein] 4B: the downloaded model files, compared with references that
//! tools/make_real_refs.py made with the official diffusers / transformers code on the GPU.
//!
//! Every part has an exact reference (the same bf16 weights run with f32 arithmetic, from the same inputs). A part
//! passes when this engine is at most about as far from it as PyTorch's own bf16 run is, as in verify.rs. For the
//! whole pipeline this is checked for the reference picture's tokens, after each of the steps, and for the picture.

use crate::cuda::{read_f32, Buf, Gpu};
use crate::flux2::{Flux2, FluxConfig, Work};
use crate::image::{self, Rgb};
use crate::json::Json;
use crate::latent;
use crate::num::*;
use crate::pipeline::{pixels_in, pixels_out, positions, sigmas, to_u8, Klein, RefImage};
use crate::qwen3::{Qwen3, QwenConfig};
use crate::safetensors::SafeTensors;
use crate::tokenizer::Tokenizer;
use crate::vae::{Vae, VaeConfig};
use crate::verify::{check, header, rel};
use std::path::Path;
use std::time::Instant;

/// Compares with an exact reference: ok when ours~exact <= max(2 * torch~exact, 2e-3).
fn check3(name: &str, ours: &[f32], torch: &[f32], exact: &[f32]) -> bool {
    if ours.len() != exact.len() || torch.len() != exact.len() {
        println!("    {:<16} has {} values, the reference {}  FAIL", name, ours.len(), exact.len());
        return false;
    }
    let finite = ours.iter().all(|x| x.is_finite());
    let (e_f, e_t, e_b) = (rel(ours, exact), rel(torch, exact), rel(ours, torch));
    let ok = finite && e_f <= (2.0 * e_t).max(2e-3);
    println!("    {:<16} {:>12.2e} {:>12.2e} {:>12.2e}  {}", name, e_f, e_t, e_b, if ok { "ok" } else { "FAIL" });
    ok
}

/// Mean and largest difference of two 0..1 pictures in 8-bit steps (of 255).
fn px_diff(a: &[f32], b: &[f32]) -> (f64, i32) {
    let (a8, b8) = (to_u8(a), to_u8(b));
    let d: Vec<i32> = a8.iter().zip(&b8).map(|(x, y)| (*x as i32 - *y as i32).abs()).collect();
    (d.iter().map(|&v| v as f64).sum::<f64>() / d.len().max(1) as f64, d.iter().cloned().max().unwrap_or(0))
}

fn save_png(path: &str, img01: &[f32], w: usize, h: usize) -> Result<(), String> {
    image::write_png(path, &Rgb { w, h, px: to_u8(img01) })
}

fn vae_part(g: &Gpu, model: &str, refs: &str) -> Result<bool, String> {
    let t0 = Instant::now();
    let cfg = VaeConfig::from_json(&Json::parse_file(&format!("{}/vae/config.json", model))?)?;
    let st = SafeTensors::open_dir(&format!("{}/vae", model))?;
    let v = Vae::load(&st, g, cfg, true)?;
    let io = SafeTensors::open(&[format!("{}/real_vae.safetensors", refs)])?;
    let zs = io.get("in.z")?.shape.clone();
    let is = io.get("in.img")?.shape.clone();
    let w = v.work(zs[0] * zs[1], is[0] * is[1])?;
    println!("  image decoder (real weights, loaded in {:.1} s): picture {}x{} -> latents -> picture", t0.elapsed().as_secs_f64(), is[1], is[0]);
    header();
    let (mean, _, _) = v.encode(g, &w, &to_bf16(&io.f32("in.img")?), is[0], is[1], None)?;
    let mut pass = check(&io, "enc_mean", &from_bf16(&mean), true, false)?;
    let (pic, _, _) = v.decode(g, &w, &to_bf16(&io.f32("in.z")?), zs[0], zs[1], None);
    pass &= check(&io, "dec_out", &from_bf16(&pic), true, false)?;
    Ok(pass)
}

fn text_part(g: &Gpu, model: &str, refs: &str) -> Result<bool, String> {
    let io = SafeTensors::open(&[format!("{}/real_text.safetensors", refs)])?;
    let tdir = format!("{}/text_encoder", model);
    let qcfg = QwenConfig::from_json(&Json::parse_file(&format!("{}/config.json", tdir))?)?;
    let layers = [qcfg.layers / 4, qcfg.layers / 2, 3 * qcfg.layers / 4];
    let mut pass = true;
    // the prompts through my tokenizer give exactly the token ids the official code used
    let pj = format!("{}/real_prompts.json", refs);
    let prompts: Vec<String> = if Path::new(&pj).exists() {
        Json::parse_file(&pj)?.get("prompts").and_then(|p| p.as_arr()).ok_or("real_prompts.json: no prompts")?.iter().filter_map(|p| p.as_str().map(|s| s.to_string())).collect()
    } else {
        Vec::new()
    };
    let tok = Tokenizer::load(&format!("{}/tokenizer/tokenizer.json", model), Some(&format!("{}/tokenizer/tokenizer_config.json", model)))?;
    for (i, p) in prompts.iter().enumerate() {
        let want: Vec<u32> = io.f32(&format!("text{}.ids", i))?.iter().map(|&x| x as u32).collect();
        let n_real = io.f32(&format!("text{}.n_real", i))?[0] as usize;
        let (ids, n) = tok.klein_prompt(p, want.len())?;
        let same = ids == want && n == n_real;
        println!("    prompt {} tokens   {} ({} prompt tokens)  {}", i, if same { "identical" } else { "DIFFERENT" }, n, if same { "ok" } else { "FAIL" });
        pass &= same;
    }
    let t0 = Instant::now();
    let st = SafeTensors::open_dir(&tdir)?;
    let q = Qwen3::load(&st, g, qcfg, layers[2], false)?;
    g.sync();
    println!("  text encoder (real weights: {} of {} layers, {:.2} GB, loaded in {:.1} s), outputs after layers {:?}", layers[2], q.cfg.layers, q.weight_bytes as f64 / 1e9, t0.elapsed().as_secs_f64(), layers);
    header();
    let mut i = 0;
    while io.has(&format!("text{}.ids", i)) {
        let ids: Vec<u32> = io.f32(&format!("text{}.ids", i))?.iter().map(|&x| x as u32).collect();
        let n_real = io.f32(&format!("text{}.n_real", i))?[0] as usize;
        let t1 = Instant::now();
        let e = from_bf16(&q.encode(g, &st, &ids, n_real, &layers)?);
        let ms = t1.elapsed().as_secs_f64() * 1e3;
        pass &= check(&io, &format!("text{}.embeds", i), &e, true, false)?;
        println!("    (prompt {}: {} tokens through {} layers in {:.0} ms)", i, ids.len(), layers[2], ms);
        i += 1;
    }
    Ok(pass)
}

fn pipe_part(g: &Gpu, model: &str, refs: &str) -> Result<bool, String> {
    let meta = Json::parse_file(&format!("{}/real_config.json", refs))?;
    let io = SafeTensors::open(&[format!("{}/real_pipe.safetensors", refs)])?;
    let steps = meta.uint("steps")?;
    let vcfg = VaeConfig::from_json(&Json::parse_file(&format!("{}/vae/config.json", model))?)?;
    let vst = SafeTensors::open_dir(&format!("{}/vae", model))?;
    let vae = Vae::load(&vst, g, vcfg, true)?;
    let tp = 2 * vae.scale();
    let mut pass = true;

    // the reference picture: preparation, pixels, tokens, positions
    let ref_png = format!("{}/{}", refs, meta.get("ref_png").and_then(|v| v.as_str()).ok_or("real_config.json: no ref_png")?);
    let pic = image::prepare_reference(&image::read_png(&ref_png)?, tp);
    let pin = from_bf16(&pixels_in(&pic.px));
    let same = pin.iter().zip(io.f32("edit.ref_pixels_in")?.iter()).all(|(a, b)| a.to_bits() == b.to_bits()) && pin.len() == io.get("edit.ref_pixels_in")?.shape.iter().product::<usize>();
    println!("  whole pipeline (real weights)\n    reference picture {}x{}: pixels {}  {}", pic.w, pic.h, if same { "identical" } else { "DIFFERENT" }, if same { "ok" } else { "FAIL" });
    pass &= same;
    let reference: RefImage = {
        let vw = vae.work(0, pic.w * pic.h)?;
        let c = &vae.cfg;
        let t0 = Instant::now();
        let (mean, mh, mw) = vae.encode(g, &vw, &pixels_in(&pic.px), pic.h, pic.w, None)?;
        let t = latent::pack(&from_bf16(&mean), mh, mw, c.latent, &vae.bn_mean, &vae.bn_var, c.bn_eps);
        println!("    (reference picture encoded in {:.0} ms)", t0.elapsed().as_secs_f64() * 1e3);
        RefImage { tokens: to_bf16(&t), h2: mh / 2, w2: mw / 2 }
    };
    header();
    pass &= check(&io, "edit.ref_tokens", &from_bf16(&reference.tokens), true, false)?;

    // image model: the first call of each run (exact reference), then the whole run (PyTorch reference)
    let t0 = Instant::now();
    let fcfg = FluxConfig::from_json(&Json::parse_file(&format!("{}/transformer/config.json", model))?)?;
    let fst = SafeTensors::open_dir(&format!("{}/transformer", model))?;
    let flux = Flux2::load(&fst, g, fcfg.clone(), false)?;
    g.sync();
    println!("    (image model: {:.2} GB loaded in {:.1} s)", flux.weight_bytes as f64 / 1e9, t0.elapsed().as_secs_f64());
    let mut finals: Vec<(String, Vec<f32>, usize, usize)> = Vec::new();
    for case in ["t2i", "edit"] {
        let cm = meta.get(case).ok_or("real_config.json: missing case")?;
        let (h, w) = (cm.uint("height")?, cm.uint("width")?);
        let (h2, w2) = (h / tp, w / tp);
        let ehs = io.f32(&format!("fwd.{}.encoder_hidden_states", case))?;
        let s_txt = ehs.len() / fcfg.joint;
        let txt = Buf::upload(&to_bf16(&ehs))?;
        let refs_here: Vec<RefImage> = if case == "edit" { vec![RefImage { tokens: reference.tokens.clone(), h2: reference.h2, w2: reference.w2 }] } else { Vec::new() };
        let n_ref: usize = refs_here.iter().map(|r| r.h2 * r.w2).sum();
        let work = Work::new(&fcfg, s_txt + h2 * w2 + n_ref)?;
        // positions as the pipeline made them
        let rd: Vec<(usize, usize)> = refs_here.iter().map(|r| (r.h2, r.w2)).collect();
        let ids = positions(s_txt, h2, w2, &rd);
        let (img_ids, txt_ids) = (io.f32(&format!("fwd.{}.img_ids", case))?, io.f32(&format!("fwd.{}.txt_ids", case))?);
        let theirs: Vec<f32> = txt_ids.iter().chain(img_ids.iter()).cloned().collect();
        let ours: Vec<f32> = ids.iter().flatten().cloned().collect();
        let same = ours == theirs;
        println!("    {:<16} {}  {}", format!("{} positions", case), if same { "identical" } else { "DIFFERENT" }, if same { "ok" } else { "FAIL" });
        pass &= same;
        // first call: the captured inputs through our forward
        let hs = io.f32(&format!("fwd.{}.hidden_states", case))?;
        let s_img = hs.len() / fcfg.in_ch;
        let t = io.f32(&format!("fwd.{}.timestep", case))?[0];
        let xb = Buf::upload(&to_bf16(&hs))?;
        let out = Buf::new(s_img * fcfg.in_ch * 4)?;
        work.set_positions(&fcfg, &ids);
        let t1 = Instant::now();
        flux.forward(g, &work, xb.ptr, s_img, txt.ptr, s_txt, t, s_img, out.ptr, None);
        g.sync();
        let ms = t1.elapsed().as_secs_f64() * 1e3;
        let y = read_f32(out.ptr, s_img * fcfg.in_ch);
        pass &= check3(&format!("{} 1st call", case), &y, &io.f32(&format!("fwd.{}.bf16_out", case))?, &io.f32(&format!("fwd.{}.f32_out", case))?);
        println!("    ({} 1st call: {} text + {} image tokens in {:.0} ms)", case, s_txt, s_img, ms);
        drop(xb);
        drop(out);
        // the schedule, then all steps from the same noise
        let sig = sigmas(steps, h2 * w2);
        let rs = io.f32(&format!("{}.sigmas", case))?;
        let ds = sig.iter().zip(&rs).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let ok = sig.len() == rs.len() && ds <= 1e-6;
        println!("    {:<16} {:?} largest difference {:.1e}  {}", format!("{} schedule", case), sig.iter().map(|s| (s * 1e4).round() / 1e4).collect::<Vec<_>>(), ds, if ok { "ok" } else { "FAIL" });
        pass &= ok;
        let mut x = io.f32(&format!("{}.noise", case))?;
        let k = Klein { g, flux: &flux, vae: &vae };
        let mut snaps = Vec::new();
        let t2 = Instant::now();
        k.denoise(&work, &txt, s_txt, &mut x, h2, w2, &refs_here, &sig, 0, |_, x| snaps.push(x.to_vec()))?;
        g.sync();
        let den = t2.elapsed().as_secs_f64();
        for (i, sn) in snaps.iter().enumerate() {
            pass &= check(&io, &format!("{}.step{}", case, i), sn, true, false)?;
        }
        println!("    ({} {} steps in {:.2} s, {:.0} ms a step)", case, steps, den, den * 1e3 / steps as f64);
        finals.push((case.to_string(), x, h2, w2));
    }
    drop(flux);
    // decode with the image model freed, as `generate` does
    for (case, x, h2, w2) in &finals {
        let vw = vae.work(4 * h2 * w2, 0)?;
        let c = &vae.cfg;
        let t0 = Instant::now();
        let z = latent::unpack(x, *h2, *w2, c.latent, &vae.bn_mean, &vae.bn_var, c.bn_eps);
        let (picb, ph, pw) = vae.decode(g, &vw, &to_bf16(&z), 2 * h2, 2 * w2, None);
        let img = pixels_out(&picb);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        pass &= check(&io, &format!("{}.image", case), &img, true, false)?;
        let (theirs, exact) = (io.f32(&format!("bf16.{}.image", case))?, io.f32(&format!("f32.{}.image", case))?);
        let ((mo, xo), (mt, xt), (mb, xb)) = (px_diff(&img, &exact), px_diff(&theirs, &exact), px_diff(&img, &theirs));
        println!("    ({} {}x{} decoded in {:.0} ms. In 8-bit pixel steps: ours differs from the exact picture by {:.2} on average, at most {}; PyTorch's by {:.2}, at most {}; ours from PyTorch's by {:.2}, at most {})", case, pw, ph, ms, mo, xo, mt, xt, mb, xb);
        save_png(&format!("{}/ours_{}.png", refs, case), &img, pw, ph)?;
        save_png(&format!("{}/torch_{}.png", refs, case), &theirs, pw, ph)?;
        save_png(&format!("{}/exact_{}.png", refs, case), &exact, pw, ph)?;
    }
    Ok(pass)
}

/// Runs every check whose reference file exists in `refs`; returns true when all passed.
pub fn run(g: &Gpu, model: &str, refs: &str) -> bool {
    let mut all = true;
    let mut ran = 0;
    let parts: [(&str, &str, fn(&Gpu, &str, &str) -> Result<bool, String>); 3] =
        [("image decoder", "real_vae.safetensors", vae_part), ("text encoder", "real_text.safetensors", text_part), ("whole pipeline", "real_pipe.safetensors", pipe_part)];
    for (name, file, f) in parts {
        if !Path::new(&format!("{}/{}", refs, file)).exists() {
            continue;
        }
        ran += 1;
        match f(g, model, refs) {
            Ok(p) => {
                println!("  => {} {}", name, if p { "matches the official code" } else { "DOES NOT MATCH" });
                all &= p;
            }
            Err(e) => {
                println!("  => {}: error: {}", name, e);
                all = false;
            }
        }
        println!();
    }
    let tt = format!("{}/real_tok_tests.json", refs);
    if Path::new(&tt).exists() {
        ran += 1;
        match crate::verify::real_tokenizer(&format!("{}/tokenizer", model), &tt) {
            Ok(p) => {
                println!("  => tokenizer {}", if p { "matches the official one on the real word list" } else { "DOES NOT MATCH" });
                all &= p;
            }
            Err(e) => {
                println!("  => tokenizer: error: {}", e);
                all = false;
            }
        }
    }
    if ran == 0 {
        println!("  no reference files found in {}", refs);
        return false;
    }
    all
}
