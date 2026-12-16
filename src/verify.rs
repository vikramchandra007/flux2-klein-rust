//! Checks the Rust models against tiny random-weight copies of the official models (testdata/tiny, made by
//! tools/make_tiny_refs.py with the official diffusers / transformers classes on the CPU).
//!
//! Each reference was computed twice from the same weights: in bf16 (what the real pipeline does) and in f32 (the
//! exact answer for those weights). A part passes when this engine is at most about as far from the exact answer
//! as PyTorch's own bf16 run is: rounding noise is ~1e-3..1e-2, a real mistake shows up as 1e-1 or more.

use crate::cuda::{Buf, Gpu};
use crate::flux2::{Flux2, FluxConfig, Work};
use crate::json::Json;
use crate::latent;
use crate::num::*;
use crate::ops::*;
use crate::pipeline::{pixels_in, positions, sigmas, to_u8, Klein};
use crate::qwen3::{Qwen3, QwenConfig};
use crate::safetensors::SafeTensors;
use crate::vae::{Vae, VaeConfig};

pub(crate) fn rel(a: &[f32], b: &[f32]) -> f64 {
    let (mut num, mut den) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let d = (*x - *y) as f64;
        num += d * d;
        den += (*y as f64) * (*y as f64);
    }
    (num / den.max(1e-30)).sqrt()
}

pub(crate) fn header() {
    println!("    {:<16} {:>12} {:>12} {:>12}", "part", "ours~exact", "torch~exact", "ours~torch");
}

/// Compares one result with the bf16 and f32 references and prints a line. verdict = false prints "info" instead
/// of ok/FAIL (for optional variants such as 8-bit weights); quiet = true prints only failures.
pub(crate) fn check(io: &SafeTensors, name: &str, ours: &[f32], verdict: bool, quiet: bool) -> Result<bool, String> {
    let b = io.f32(&format!("bf16.{}", name))?;
    let f = io.f32(&format!("f32.{}", name))?;
    if ours.len() != f.len() {
        println!("    {:<16} has {} values, the reference {}  FAIL", name, ours.len(), f.len());
        return Ok(false);
    }
    let finite = ours.iter().all(|x| x.is_finite());
    let (e_f, e_t, e_b) = (rel(ours, &f), rel(&b, &f), rel(ours, &b));
    let ok = finite && e_f <= (2.0 * e_t).max(2e-3);
    let word = if !verdict { "info" } else if ok { "ok" } else if finite { "FAIL" } else { "FAIL (not finite)" };
    if !quiet || (verdict && !ok) {
        println!("    {:<16} {:>12.2e} {:>12.2e} {:>12.2e}  {}", name, e_f, e_t, e_b, word);
    }
    Ok(ok || !verdict)
}

fn flux(g: &Gpu, dir: &str) -> Result<bool, String> {
    let meta = Json::parse_file(&format!("{}/flux_config.json", dir))?;
    let cfg = FluxConfig::from_json(meta.get("config").ok_or("flux_config.json: no config")?)?;
    let st = SafeTensors::open(&[format!("{}/flux_weights.safetensors", dir)])?;
    let io = SafeTensors::open(&[format!("{}/flux_io.safetensors", dir)])?;
    let (hs, ehs) = (io.f32("in.hs")?, io.f32("in.ehs")?);
    let (img_ids, txt_ids) = (io.f32("in.img_ids")?, io.f32("in.txt_ids")?);
    let (s_img, s_txt) = (hs.len() / cfg.in_ch, ehs.len() / cfg.joint);
    let row = |v: &[f32], r: usize| [v[r * 4], v[r * 4 + 1], v[r * 4 + 2], v[r * 4 + 3]];
    let ids: Vec<[f32; 4]> = (0..s_txt).map(|r| row(&txt_ids, r)).chain((0..s_img).map(|r| row(&img_ids, r))).collect();
    let t = meta.num("timestep")? as f32;
    let xb = Buf::upload(&to_bf16(&hs))?;
    let tb = Buf::upload(&to_bf16(&ehs))?;
    let out = Buf::new(s_img * cfg.in_ch * 4)?;
    let w = Work::new(&cfg, s_txt + s_img)?;
    w.set_positions(&cfg, &ids);
    println!("  image model: {} double + {} single blocks, {} text + {} image tokens", cfg.n_double, cfg.n_single, s_txt, s_img);
    let mut pass = true;
    for (label, q8, rnd, main) in [
        ("16-bit weights", false, RND_NORM_TWICE, true),
        ("16-bit weights, q/k norm rounded once", false, 0, false),
        ("8-bit weights", true, RND_NORM_TWICE, false),
    ] {
        let mut m = Flux2::load(&st, g, cfg.clone(), q8)?;
        m.qk_rnd = rnd;
        let mut dbg = Vec::new();
        m.forward(g, &w, xb.ptr, s_img, tb.ptr, s_txt, t, s_img, out.ptr, Some(&mut dbg));
        g.sync();
        println!("   {}:", label);
        if main {
            header();
        }
        let mut ok = true;
        for (name, v) in &dbg {
            ok &= check(&io, name, v, main, !main && name != "out")?;
        }
        if main {
            pass &= ok;
        }
    }
    Ok(pass)
}

fn qwen(g: &Gpu, dir: &str) -> Result<bool, String> {
    let meta = Json::parse_file(&format!("{}/qwen_config.json", dir))?;
    let cfg = QwenConfig::from_json(&meta)?;
    let layers: Vec<usize> = meta.get("layers").and_then(|v| v.as_arr()).ok_or("qwen_config.json: no layers")?.iter().filter_map(|v| v.as_usize()).collect();
    let n_real = meta.uint("n_real")?;
    let st = SafeTensors::open(&[format!("{}/qwen_weights.safetensors", dir)])?;
    let io = SafeTensors::open(&[format!("{}/qwen_io.safetensors", dir)])?;
    let ids: Vec<u32> = io.f32("in.ids")?.iter().map(|&x| x as u32).collect();
    let last = *layers.iter().max().unwrap();
    println!("  text encoder: {} tokens ({} prompt + {} padding), outputs after layers {:?}", ids.len(), n_real, ids.len() - n_real, layers);
    let mut pass = true;
    for (label, q8, main) in [("16-bit weights", false, true), ("8-bit weights", true, false)] {
        let m = Qwen3::load(&st, g, cfg.clone(), last, q8)?;
        let e = from_bf16(&m.encode(g, &st, &ids, n_real, &layers)?);
        if main {
            // debugging aid: STILLS_DUMP=<file> writes our output (f32, [tokens][3 * hidden]) for row-by-row study
            if let Ok(p) = std::env::var("STILLS_DUMP") {
                let b: Vec<u8> = e.iter().flat_map(|x| x.to_le_bytes()).collect();
                std::fs::write(&p, b).map_err(|er| format!("{}: {}", p, er))?;
            }
        }
        println!("   {}:", label);
        if main {
            header();
        }
        let (h, width) = (cfg.hidden, layers.len() * cfg.hidden);
        let mut ok = true;
        for (slot, &l) in layers.iter().enumerate() {
            let part: Vec<f32> = (0..ids.len()).flat_map(|r| e[r * width + slot * h..r * width + (slot + 1) * h].iter().cloned()).collect();
            ok &= check(&io, &format!("h{}", l), &part, main, !main)?;
        }
        ok &= check(&io, "embeds", &e, main, false)?;
        if main {
            pass &= ok;
        }
    }
    Ok(pass)
}

fn vae(g: &Gpu, dir: &str) -> Result<bool, String> {
    let cfg = VaeConfig::from_json(&Json::parse_file(&format!("{}/vae_config.json", dir))?)?;
    let st = SafeTensors::open(&[format!("{}/vae_weights.safetensors", dir)])?;
    let io = SafeTensors::open(&[format!("{}/vae_io.safetensors", dir)])?;
    let v = Vae::load(&st, g, cfg.clone(), true)?;
    let zs = io.get("in.z")?.shape.clone();
    let is = io.get("in.img")?.shape.clone();
    let mut w = v.work(zs[0] * zs[1], is[0] * is[1])?;
    // full-size pictures run the middle attention in chunks of rows; force small chunks so that path is checked
    w.limit_rows(50);
    println!("  image decoder: latents {}x{}x{} -> picture; encoder: picture {}x{} -> latents", zs[0], zs[1], zs[2], is[1], is[0]);
    header();
    let mut dbg = Vec::new();
    let (pic, _, _) = v.decode(g, &w, &to_bf16(&io.f32("in.z")?), zs[0], zs[1], Some(&mut dbg));
    dbg.push(("dec_out".into(), from_bf16(&pic)));
    let (mean, mh, mw) = v.encode(g, &w, &to_bf16(&io.f32("in.img")?), is[0], is[1], Some(&mut dbg))?;
    dbg.push(("enc_mean".into(), from_bf16(&mean)));
    let mut pass = true;
    for (name, x) in &dbg {
        pass &= check(&io, name, x, true, false)?;
    }
    // latent packing: exact bf16 arithmetic, so it should match the pipeline value for value
    let pm = io.f32("pack.mean")?;
    let lc = cfg.latent;
    let packed = latent::pack(&pm, mh, mw, lc, &v.bn_mean, &v.bn_var, cfg.bn_eps);
    let ref_packed = io.f32("pack.packed")?;
    let unpacked = latent::unpack(&ref_packed, mh / 2, mw / 2, lc, &v.bn_mean, &v.bn_var, cfg.bn_eps);
    let ref_un = io.f32("pack.unpacked")?;
    for (name, ours, theirs) in [("pack", &packed, &ref_packed), ("unpack", &unpacked, &ref_un)] {
        let diff = ours.len() != theirs.len() || ours.iter().zip(theirs.iter()).any(|(a, b)| a.to_bits() != b.to_bits());
        let n_diff = ours.iter().zip(theirs.iter()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        println!("    {:<16} {} of {} values differ from the pipeline  {}", name, n_diff, theirs.len(), if diff { "FAIL" } else { "ok (identical)" });
        pass &= !diff;
    }
    Ok(pass)
}

fn pipeline(g: &Gpu, dir: &str) -> Result<bool, String> {
    let meta = Json::parse_file(&format!("{}/pipe_config.json", dir))?;
    let (h, w, steps) = (meta.uint("height")?, meta.uint("width")?, meta.uint("steps")?);
    let (rh, rw) = (meta.uint("ref_height")?, meta.uint("ref_width")?);
    let fmeta = Json::parse_file(&format!("{}/flux_config.json", dir))?;
    let cfg = FluxConfig::from_json(fmeta.get("config").ok_or("flux_config.json: no config")?)?;
    let fst = SafeTensors::open(&[format!("{}/flux_weights.safetensors", dir)])?;
    let flux = Flux2::load(&fst, g, cfg.clone(), false)?;
    let vcfg = VaeConfig::from_json(&Json::parse_file(&format!("{}/vae_config.json", dir))?)?;
    let vst = SafeTensors::open(&[format!("{}/vae_weights.safetensors", dir)])?;
    let vae = Vae::load(&vst, g, vcfg, true)?;
    let io = SafeTensors::open(&[format!("{}/pipe_io.safetensors", dir)])?;
    let k = Klein { g, flux: &flux, vae: &vae };
    let tp = k.token_px();
    let (h2, w2, rh2, rw2) = (h / tp, w / tp, rh / tp, rw / tp);
    let embeds = io.f32("in.embeds")?;
    let s_txt = embeds.len() / cfg.joint;
    let txt = Buf::upload(&to_bf16(&embeds))?;
    let noise = io.f32("in.noise")?;
    let fw = Work::new(&cfg, s_txt + h2 * w2 + rh2 * rw2)?;
    let vw = vae.work(4 * h2 * w2, (h * w).max(rh * rw))?;
    println!("  whole pipeline: {} steps, picture {}x{} ({} tokens), reference picture {}x{} ({} tokens)", steps, w, h, h2 * w2, rw, rh, rh2 * rw2);
    let mut pass = true;
    // noise schedule: plain f32 arithmetic, should agree to the last bit or two
    let sig = sigmas(steps, h2 * w2);
    let (rs, rt) = (io.f32("t2i.sigmas")?, io.f32("t2i.timesteps")?);
    let ts: Vec<f32> = sig[..steps].iter().map(|s| s * 1000.0).collect();
    let ds = sig.iter().zip(&rs).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let dt = ts.iter().zip(&rt).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let ok = sig.len() == rs.len() && ds <= 1e-6 && dt <= 1e-3;
    println!("    schedule         {:?}  largest difference {:.1e} (timesteps {:.1e})  {}", sig.iter().map(|s| (s * 1e4).round() / 1e4).collect::<Vec<_>>(), ds, dt, if ok { "ok" } else { "FAIL" });
    pass &= ok;
    header();
    for case in ["t2i", "edit"] {
        let mut refs = Vec::new();
        if case == "edit" {
            let rgb: Vec<u8> = io.f32("in.ref")?.iter().map(|&v| v as u8).collect();
            let pin = from_bf16(&pixels_in(&rgb));
            let same = pin.iter().zip(io.f32("bf16.edit.ref_pixels_in")?.iter()).all(|(a, b)| a.to_bits() == b.to_bits());
            println!("    {:<16} {}", "ref pixels in", if same { "identical  ok" } else { "DIFFERENT  FAIL" });
            pass &= same;
            let r = k.encode_ref(&vw, &rgb, rh, rw)?;
            pass &= check(&io, "edit.ref_tokens", &from_bf16(&r.tokens), true, false)?;
            let ids = positions(s_txt, h2, w2, &[(r.h2, r.w2)]);
            let ref_ids: Vec<f32> = ids[s_txt + h2 * w2..].iter().flatten().cloned().collect();
            let same = ref_ids == io.f32("edit.ref_ids")?;
            println!("    {:<16} {}", "ref positions", if same { "identical  ok" } else { "DIFFERENT  FAIL" });
            pass &= same;
            refs.push(r);
        }
        let mut x = noise.clone();
        let mut snaps = Vec::new();
        k.denoise(&fw, &txt, s_txt, &mut x, h2, w2, &refs, &sig, 0, |_, x| snaps.push(x.to_vec()))?;
        for (i, sn) in snaps.iter().enumerate() {
            pass &= check(&io, &format!("{}.step{}", case, i), sn, true, false)?;
        }
        let (img, _, _) = k.decode(&vw, &x, h2, w2);
        pass &= check(&io, &format!("{}.image", case), &img, true, false)?;
        let (ours8, theirs8) = (to_u8(&img), to_u8(&io.f32(&format!("bf16.{}.image", case))?));
        let maxd = ours8.iter().zip(&theirs8).map(|(a, b)| (*a as i32 - *b as i32).abs()).max().unwrap_or(0);
        let mean = ours8.iter().zip(&theirs8).map(|(a, b)| (*a as i32 - *b as i32).abs() as f64).sum::<f64>() / ours8.len() as f64;
        println!("    {:<16} pixels differ from PyTorch's by {:.2} on average, at most {} (of 255)", format!("{} 8-bit", case), mean, maxd);
    }
    Ok(pass)
}

/// Tokenizer: pre-tokenizer pieces and token ids against Hugging Face `tokenizers` (testdata/tok).
pub fn tokenizer(dir: &str) -> Result<bool, String> {
    let tok = crate::tokenizer::Tokenizer::load(&format!("{}/tokenizer.json", dir), None)?;
    let t = Json::parse_file(&format!("{}/tok_tests.json", dir))?;
    let cases = t.get("cases").and_then(|c| c.as_arr()).ok_or("tok_tests.json: no cases")?;
    let (mut ok_p, mut ok_i) = (0, 0);
    for c in cases {
        let text = c.get("text").and_then(|x| x.as_str()).ok_or("bad case")?;
        let plain = c.get("plain").and_then(|x| x.as_str()).ok_or("bad case")?;
        let want_ids: Vec<u32> = c.get("ids").and_then(|x| x.as_arr()).ok_or("bad case")?.iter().map(|v| v.as_usize().unwrap_or(usize::MAX) as u32).collect();
        let want_pieces: Vec<(usize, usize)> = c
            .get("pieces")
            .and_then(|x| x.as_arr())
            .ok_or("bad case")?
            .iter()
            .map(|p| p.as_arr().map(|a| (a[0].as_usize().unwrap_or(0), a[1].as_usize().unwrap_or(0))).unwrap_or((0, 0)))
            .collect();
        let pb = plain.as_bytes();
        let mut got_pieces = Vec::new();
        let mut at = 0;
        for p in crate::tokenizer::pieces(pb) {
            got_pieces.push((at, at + p.len()));
            at += p.len();
        }
        let ids = tok.encode(text)?;
        let (pp, ii) = (got_pieces == want_pieces, ids == want_ids);
        ok_p += pp as usize;
        ok_i += ii as usize;
        if !pp || !ii {
            println!("    MISMATCH for {:?}", text);
            if !pp {
                println!("      pieces ours {:?}\n      theirs      {:?}", got_pieces, want_pieces);
            }
            if !ii {
                println!("      ids ours {:?}\n      theirs   {:?}", ids, want_ids);
            }
        }
    }
    println!("  tokenizer: {} test texts; pieces identical for {}, token ids identical for {}", cases.len(), ok_p, ok_i);
    Ok(ok_p == cases.len() && ok_i == cases.len())
}

/// The REAL tokenizer (Qwen3's, 151k tokens) against cases made with transformers the way the official pipeline uses
/// it: chat template, then padding/truncation to 512. Also plain encodes of tricky texts.
pub fn real_tokenizer(tok_dir: &str, tests: &str) -> Result<bool, String> {
    let t0 = std::time::Instant::now();
    let tok = crate::tokenizer::Tokenizer::load(&format!("{}/tokenizer.json", tok_dir), Some(&format!("{}/tokenizer_config.json", tok_dir)))?;
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;
    let t = Json::parse_file(tests)?;
    let side = |k: &str| t.get(k).and_then(|x| x.as_str()).unwrap_or("?").to_string();
    if side("padding_side") != "right" || side("truncation_side") != "right" {
        println!("  real tokenizer: the official tokenizer pads on the {} and cuts on the {}; mine does both on the right", side("padding_side"), side("truncation_side"));
        return Ok(false);
    }
    let ids_of = |c: &Json| -> Result<Vec<u32>, String> {
        Ok(c.get("ids").and_then(|x| x.as_arr()).ok_or("bad case")?.iter().map(|v| v.as_usize().unwrap_or(usize::MAX) as u32).collect())
    };
    let show = |what: &str, ours: &[u32], theirs: &[u32]| {
        let at = ours.iter().zip(theirs).position(|(a, b)| a != b).unwrap_or(ours.len().min(theirs.len()));
        let lo = at.saturating_sub(3);
        println!("      {}: first difference at token {} (lengths {} / {})", what, at, ours.len(), theirs.len());
        println!("        ours   {:?}", &ours[lo..(at + 4).min(ours.len())]);
        println!("        theirs {:?}", &theirs[lo..(at + 4).min(theirs.len())]);
    };
    let pc = t.get("prompt_cases").and_then(|x| x.as_arr()).ok_or("no prompt_cases")?;
    let mut ok_p = 0;
    for c in pc {
        let prompt = c.get("prompt").and_then(|x| x.as_str()).ok_or("bad case")?;
        let want = ids_of(c)?;
        let n_real = c.uint("n_real")?;
        match tok.klein_prompt(prompt, want.len()) {
            Ok((ids, n)) if ids == want && n == n_real => ok_p += 1,
            Ok((ids, n)) => {
                println!("    MISMATCH for prompt {:?} (prompt tokens ours {}, theirs {})", &prompt[..prompt.len().min(60)], n, n_real);
                show("ids", &ids, &want);
            }
            Err(e) => println!("    ERROR for prompt {:?}: {}", &prompt[..prompt.len().min(60)], e),
        }
    }
    let qc = t.get("plain_cases").and_then(|x| x.as_arr()).ok_or("no plain_cases")?;
    let mut ok_q = 0;
    for c in qc {
        let text = c.get("text").and_then(|x| x.as_str()).ok_or("bad case")?;
        let want = ids_of(c)?;
        match tok.encode(text) {
            Ok(ids) if ids == want => ok_q += 1,
            Ok(ids) => {
                println!("    MISMATCH for text {:?}", &text[..text.len().min(60)]);
                show("ids", &ids, &want);
            }
            Err(e) => println!("    ERROR for text {:?}: {}", &text[..text.len().min(60)], e),
        }
    }
    println!(
        "  real tokenizer (loaded in {:.0} ms): {} of {} prompts identical (chat template, padding, cutting), {} of {} plain texts identical",
        load_ms,
        ok_p,
        pc.len(),
        ok_q,
        qc.len()
    );
    Ok(ok_p == pc.len() && ok_q == qc.len())
}

/// Runs all checks; returns true when everything passed.
pub fn tiny(g: &Gpu, dir: &str) -> bool {
    let mut all = true;
    let sections = [
        ("image model", "flux_config.json", flux as fn(&Gpu, &str) -> Result<bool, String>),
        ("text encoder", "qwen_config.json", qwen),
        ("image decoder", "vae_config.json", vae),
        ("whole pipeline", "pipe_config.json", pipeline),
    ];
    let mut ran = 0;
    for (name, file, f) in sections {
        if !std::path::Path::new(&format!("{}/{}", dir, file)).exists() {
            continue;
        }
        ran += 1;
        match f(g, dir) {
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
    if ran == 0 {
        println!("  no reference files found in {}", dir);
        return false;
    }
    let tdir = format!("{}/../tok", dir);
    if std::path::Path::new(&format!("{}/tok_tests.json", tdir)).exists() {
        match tokenizer(&tdir) {
            Ok(p) => {
                println!("  => tokenizer {}", if p { "matches Hugging Face tokenizers" } else { "DOES NOT MATCH" });
                all &= p;
            }
            Err(e) => {
                println!("  => tokenizer: error: {}", e);
                all = false;
            }
        }
        println!();
    }
    all
}
