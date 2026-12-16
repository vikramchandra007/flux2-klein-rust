//! `stills generate`: prompt (+ optional reference pictures) -> PNG, with a model folder in the diffusers layout
//! (transformer/, vae/, text_encoder/, tokenizer/). Each model is loaded only for its phase and freed after it, so
//! the most graphics memory used at once stays near the image model's size plus its working memory.
//!
//! Several pictures in one run (`--job <ref.png> <out.png>`, repeated) share the prompt and load each model once:
//! the wallpaper makes one picture per monitor this way.

use crate::cuda::{Buf, Gpu};
use crate::flux2::{Flux2, FluxConfig, Work};
use crate::image::{self, Rgb};
use crate::json::Json;
use crate::num::*;
use crate::pipeline::{self, Klein, RefImage};
use crate::qwen3::{Qwen3, QwenConfig};
use crate::safetensors::SafeTensors;
use crate::tokenizer::Tokenizer;
use crate::vae::{Vae, VaeConfig};
use std::time::Instant;

/// In the error of a run that stopped because the graphics card had too little memory free (exit code 3).
pub const NOT_ENOUGH_MEMORY: &str = "not enough graphics memory";

fn arg<'a>(args: &'a [String], key: &str) -> Option<&'a str> {
    args.iter().position(|a| a == key).and_then(|i| args.get(i + 1)).map(|s| s.as_str())
}

fn args_all<'a>(args: &'a [String], key: &str) -> Vec<&'a str> {
    args.iter().enumerate().filter(|(_, a)| *a == key).filter_map(|(i, _)| args.get(i + 1)).map(|s| s.as_str()).collect()
}

fn wxh(s: &str, what: &str) -> Result<(usize, usize), String> {
    let bad = || format!("bad {} (use WxH, e.g. 1920x1088)", what);
    let (a, b) = s.split_once('x').ok_or_else(bad)?;
    Ok((a.parse().map_err(|_| bad())?, b.parse().map_err(|_| bad())?))
}

fn fnv(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x100_0000_01B3);
    }
}

/// Text features for a prompt: [len][3 * hidden] bf16, from the cache or by running the text encoder.
fn prompt_embeds(g: &Gpu, dir: &str, prompt: &str, q8: bool, cache_dir: &str) -> Result<(Vec<u16>, usize), String> {
    let tok = Tokenizer::load(&format!("{}/tokenizer/tokenizer.json", dir), Some(&format!("{}/tokenizer/tokenizer_config.json", dir)))?;
    let (ids, n_real) = tok.klein_prompt(prompt, 512)?;
    let tdir = format!("{}/text_encoder", dir);
    let qcfg = QwenConfig::from_json(&Json::parse_file(&format!("{}/config.json", tdir))?)?;
    let layers = [qcfg.layers / 4, qcfg.layers / 2, 3 * qcfg.layers / 4];
    let width = 3 * qcfg.hidden;
    // cache key: the token ids, the layers used and the text-encoder files (names and sizes)
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &i in &ids {
        fnv(&mut h, &i.to_le_bytes());
    }
    fnv(&mut h, &(n_real as u64).to_le_bytes());
    for l in layers {
        fnv(&mut h, &(l as u64).to_le_bytes());
    }
    fnv(&mut h, &[q8 as u8]);
    let mut files: Vec<_> = std::fs::read_dir(&tdir).map_err(|e| format!("{}: {}", tdir, e))?.flatten().collect();
    files.sort_by_key(|e| e.file_name());
    for e in files {
        fnv(&mut h, e.file_name().to_string_lossy().as_bytes());
        fnv(&mut h, &e.metadata().map(|m| m.len()).unwrap_or(0).to_le_bytes());
    }
    let path = format!("{}/{:016x}.emb", cache_dir, h);
    if let Ok(d) = std::fs::read(&path) {
        if d.len() == 16 + ids.len() * width * 2 && &d[..8] == b"KLEINEMB" {
            let v: Vec<u16> = d[16..].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            println!("  prompt: {} tokens, text features from the cache", n_real);
            return Ok((v, ids.len()));
        }
    }
    let t0 = Instant::now();
    let st = SafeTensors::open_dir(&tdir)?;
    let q = Qwen3::load(&st, g, qcfg, layers[2], q8)?;
    let e = q.encode(g, &st, &ids, n_real, &layers)?;
    drop(q);
    println!("  prompt: {} tokens, text encoder ({} layers) loaded and run in {:.1} s", n_real, layers[2], t0.elapsed().as_secs_f64());
    std::fs::create_dir_all(cache_dir).map_err(|e| format!("{}: {}", cache_dir, e))?;
    let mut d = b"KLEINEMB".to_vec();
    d.extend_from_slice(&(ids.len() as u32).to_le_bytes());
    d.extend_from_slice(&(width as u32).to_le_bytes());
    for x in &e {
        d.extend_from_slice(&x.to_le_bytes());
    }
    let tmp = format!("{}.part", path);
    std::fs::write(&tmp, &d).and_then(|_| std::fs::rename(&tmp, &path)).map_err(|e| format!("cannot write {}: {}", path, e))?;
    Ok((e, ids.len()))
}

/// One picture to make: its reference pictures (none for text to image) and where it goes.
struct Job {
    refs: Vec<String>,
    out: String,
}

fn jobs(args: &[String]) -> Result<Vec<Job>, String> {
    let mut v = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--job" {
            match (args.get(i + 1), args.get(i + 2)) {
                (Some(r), Some(o)) => v.push(Job { refs: vec![r.clone()], out: o.clone() }),
                _ => return Err("--job needs <ref.png> <out.png>".into()),
            }
            i += 3;
        } else {
            i += 1;
        }
    }
    if v.is_empty() {
        let out = arg(args, "--out").ok_or("--out <file.png> (or --job <ref.png> <out.png>) is required")?;
        v.push(Job { refs: args_all(args, "--ref").iter().map(|s| s.to_string()).collect(), out: out.to_string() });
    } else if arg(args, "--out").is_some() || !args_all(args, "--ref").is_empty() {
        return Err("use either --job ... or --ref / --out, not both".into());
    }
    Ok(v)
}

/// Writes the PNG next to its place and moves it in, so a reader never sees half a file.
fn write_png_whole(path: &str, img: &Rgb) -> Result<(), String> {
    let tmp = format!("{}.part", path);
    image::write_png(&tmp, img)?;
    std::fs::rename(&tmp, path).map_err(|e| format!("cannot move {} into place: {}", path, e))
}

pub fn generate(g: &Gpu, args: &[String]) -> Result<(), String> {
    let t_all = Instant::now();
    let dir = arg(args, "--model").ok_or("--model <folder> is required")?;
    let prompt = match (arg(args, "--prompt"), arg(args, "--prompt-file")) {
        (Some(p), _) => p.to_string(),
        (None, Some(f)) => std::fs::read_to_string(f).map_err(|e| format!("{}: {}", f, e))?.trim().to_string(),
        _ => return Err("--prompt \"...\" or --prompt-file <file> is required".into()),
    };
    let jobs = jobs(args)?;
    let q8 = args.iter().any(|a| a == "--q8");
    let steps: usize = arg(args, "--steps").map(|s| s.parse().map_err(|_| "bad --steps")).transpose()?.unwrap_or(4);
    let seed: u64 = match arg(args, "--seed") {
        Some(s) => s.parse().map_err(|_| "bad --seed")?,
        None => std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1),
    };
    let cache = arg(args, "--cache").map(|s| s.to_string()).unwrap_or_else(|| format!("{}/../prompt_cache", dir));
    // --ref-area: the largest reference picture in pixels before it is scaled down (the pipeline's 1024 * 1024);
    // --ref-pad: make its size a multiple of 16 by repeating its edges instead of cutting them off;
    // --size: the picture made (default: the first reference's prepared size); --fit: scale and cut the result
    // to exactly this size (the monitor's); --match-light: give each picture its job's first reference picture's
    // light back (the render's colour and brightness; image::match_light)
    let max_area: usize = arg(args, "--ref-area").map(|s| s.parse().map_err(|_| "bad --ref-area")).transpose()?.unwrap_or(1024 * 1024);
    let pad = args.iter().any(|a| a == "--ref-pad");
    let size = arg(args, "--size").map(|s| wxh(s, "--size")).transpose()?;
    let fit = arg(args, "--fit").map(|s| wxh(s, "--fit")).transpose()?;
    let match_light = args.iter().any(|a| a == "--match-light");
    if !(1..=50).contains(&steps) {
        return Err("--steps must be 1..50".into());
    }
    // --anchor <k> (13-12): start each picture from its job's first reference picture (the render),
    // noised to the level of step k, instead of from pure noise, and skip the first k steps, so the render's layout
    // (every building's outline and material) carries into the picture more firmly. 0 = off (the pipeline's start).
    let anchor: usize = arg(args, "--anchor").map(|s| s.parse().map_err(|_| "bad --anchor")).transpose()?.unwrap_or(0);
    if anchor >= steps {
        return Err("--anchor must be below --steps".into());
    }
    // --anchor-noise <s>: the same start from the render, at any noise level s (0..1), with all --steps steps on a
    // schedule from s down (pipeline::sigmas_from). --anchor 1 starts at about 0.95 with one step fewer.
    let anchor_noise: Option<f32> = arg(args, "--anchor-noise").map(|s| s.parse::<f32>().map_err(|_| "bad --anchor-noise")).transpose()?;
    if let Some(s) = anchor_noise {
        if !(s > 0.0 && s < 1.0) {
            return Err("--anchor-noise must be between 0 and 1".into());
        }
        if anchor > 0 {
            return Err("use --anchor or --anchor-noise, not both".into());
        }
    }
    if arg(args, "--noise").is_some() && jobs.len() > 1 {
        return Err("--noise works with one picture only".into());
    }
    if let Some((fw, fh)) = fit {
        if fw == 0 || fh == 0 {
            return Err("bad --fit".into());
        }
    }
    // --min-free-gb: give up at once (exit code 3) when the graphics card has less memory free than this
    if let Some(s) = arg(args, "--min-free-gb") {
        let need: f64 = s.parse().map_err(|_| "bad --min-free-gb")?;
        let (free, _) = g.mem_info();
        if (free as f64) / 1e9 < need {
            return Err(format!("{}: {:.1} GB free, {:.1} GB wanted", NOT_ENOUGH_MEMORY, free as f64 / 1e9, need));
        }
    }
    // --copy-only [--copy-wait <s>] [--copy-gray]: a test aid for the wallpaper's own wiring. Each job's first
    // reference picture is only fitted (--fit) and saved, after the given wait (grey with --copy-gray, so a picture
    // of the screen shows at a glance where the copy lies); nothing is repainted and no model is read.
    if args.iter().any(|a| a == "--copy-only") {
        let wait: f64 = arg(args, "--copy-wait").map(|s| s.parse().map_err(|_| "bad --copy-wait")).transpose()?.unwrap_or(0.0);
        let gray = args.iter().any(|a| a == "--copy-gray");
        std::thread::sleep(std::time::Duration::from_secs_f64(wait.clamp(0.0, 600.0)));
        for j in &jobs {
            let src = j.refs.first().ok_or("--copy-only needs a reference picture for every job")?;
            let mut img = image::read_png(src)?;
            if let Some((fw, fh)) = fit {
                img = image::fit_cover(&img, fw, fh);
            }
            if gray {
                for p in img.px.chunks_exact_mut(3) {
                    let y = ((p[0] as u32 * 77 + p[1] as u32 * 150 + p[2] as u32 * 29 + 128) >> 8) as u8;
                    p.fill(y);
                }
            }
            write_png_whole(&j.out, &img)?;
            println!("  copied {} to {} ({}x{})", src, j.out, img.w, img.h);
        }
        println!("done in {:.1} s (copy only: nothing repainted)", t_all.elapsed().as_secs_f64());
        return Ok(());
    }

    // 1. text features
    let (emb, s_txt) = prompt_embeds(g, dir, &prompt, q8, &cache)?;

    // 2. decoder weights; reference pictures -> tokens
    let vcfg = VaeConfig::from_json(&Json::parse_file(&format!("{}/vae/config.json", dir))?)?;
    let vst = SafeTensors::open_dir(&format!("{}/vae", dir))?;
    let vae = Vae::load(&vst, g, vcfg, jobs.iter().any(|j| !j.refs.is_empty()))?;
    let tp = 2 * vae.scale();
    // per picture: its reference tokens and its size in tokens (h2, w2)
    let mut plans: Vec<(Vec<RefImage>, usize, usize)> = Vec::new();
    {
        let t0 = Instant::now();
        let mut pics_all: Vec<Vec<Rgb>> = Vec::new();
        for j in &jobs {
            let mut pics = Vec::new();
            for p in &j.refs {
                let img = image::read_png(p)?;
                let pic = if pad { image::prepare_reference_pad(&img, tp, max_area) } else { image::prepare_reference_area(&img, tp, max_area) };
                if pic.w < 64 || pic.h < 64 {
                    return Err(format!("reference picture {}x{} is too small (at least 64x64)", pic.w, pic.h));
                }
                pics.push(pic);
            }
            pics_all.push(pics);
        }
        let maxpx = pics_all.iter().flatten().map(|p| p.w * p.h).max().unwrap_or(0);
        // Klein needs the image model only for denoising; encoding references uses the decoder's encoder alone
        let vw = if maxpx > 0 { Some(vae.work(0, maxpx)?) } else { None };
        let mut n_pics = 0;
        for pics in &pics_all {
            let mut refs = Vec::new();
            for p in pics {
                let (mean, mh, mw) = vae.encode(g, vw.as_ref().unwrap(), &pipeline::pixels_in(&p.px), p.h, p.w, None)?;
                let c = &vae.cfg;
                let t = crate::latent::pack(&from_bf16(&mean), mh, mw, c.latent, &vae.bn_mean, &vae.bn_var, c.bn_eps);
                refs.push(RefImage { tokens: to_bf16(&t), h2: mh / 2, w2: mw / 2 });
                n_pics += 1;
            }
            let (w, h) = size.or(pics.first().map(|p| (p.w, p.h))).unwrap_or((1024, 1024));
            if w % tp != 0 || h % tp != 0 || w < tp || h < tp {
                return Err(format!("--size must be multiples of {}", tp));
            }
            plans.push((refs, h / tp, w / tp));
        }
        if n_pics > 0 {
            let p0 = &pics_all.iter().flatten().next().unwrap();
            println!("  {} reference picture(s) prepared ({}x{} first) in {:.2} s", n_pics, p0.w, p0.h, t0.elapsed().as_secs_f64());
        }
    }

    // 3. image model: denoise every picture
    let t0 = Instant::now();
    let fcfg = FluxConfig::from_json(&Json::parse_file(&format!("{}/transformer/config.json", dir))?)?;
    if fcfg.joint != emb.len() / s_txt || fcfg.in_ch != 4 * vae.cfg.latent {
        return Err("the text encoder, image model and decoder do not fit together".into());
    }
    let fst = SafeTensors::open_dir(&format!("{}/transformer", dir))?;
    let flux = Flux2::load(&fst, g, fcfg.clone(), q8)?;
    g.sync();
    let t_load = t0.elapsed().as_secs_f64();
    let tokens = |(refs, h2, w2): &(Vec<RefImage>, usize, usize)| s_txt + h2 * w2 + refs.iter().map(|r| r.h2 * r.w2).sum::<usize>();
    let work = Work::new(&fcfg, plans.iter().map(tokens).max().unwrap())?;
    let txt = Buf::upload(&emb)?;
    let k = Klein { g, flux: &flux, vae: &vae };
    println!("  image model loaded in {:.1} s", t_load);
    let mut lats: Vec<Vec<f32>> = Vec::new();
    for (j, plan) in plans.iter().enumerate() {
        let (refs, h2, w2) = plan;
        let n = h2 * w2 * fcfg.in_ch;
        let mut x: Vec<f32> = match arg(args, "--noise") {
            Some(p) => {
                let st = SafeTensors::open(&[p.to_string()])?;
                let v = st.f32("noise")?;
                if v.len() != n {
                    return Err(format!("{}: noise has {} values, expected {}", p, v.len(), n));
                }
                v.iter().map(|&a| rbf(a)).collect()
            }
            None => Rng::new(seed.wrapping_add(j as u64)).normals(n, 1.0).iter().map(|&a| rbf(a)).collect(),
        };
        let sig = match anchor_noise {
            Some(s) => pipeline::sigmas_from(steps, h2 * w2, s),
            None => pipeline::sigmas(steps, h2 * w2),
        };
        if anchor > 0 || anchor_noise.is_some() {
            // flow matching: x_s = (1 - s) * picture + s * noise, with the render standing in for the picture
            let r = refs.first().ok_or("--anchor needs a reference picture for every job")?;
            if (r.h2, r.w2) != (*h2, *w2) || r.tokens.len() != x.len() {
                return Err(format!("--anchor needs the reference at the picture's size ({}x{} tokens; reference {}x{})", w2, h2, r.w2, r.h2));
            }
            let s = sig[anchor];
            for (xi, zi) in x.iter_mut().zip(from_bf16(&r.tokens)) {
                *xi = rbf((1.0 - s) * zi + s * *xi);
            }
        }
        let t1 = Instant::now();
        k.denoise(&work, &txt, s_txt, &mut x, *h2, *w2, refs, &sig, anchor, |_, _| {})?;
        g.sync();
        let dt = t1.elapsed().as_secs_f64();
        let run = steps - anchor;
        let how = if anchor > 0 || anchor_noise.is_some() { format!(" (started from the render at noise {:.3})", sig[anchor]) } else { String::new() };
        println!("  picture {}: {} steps on {} tokens in {:.2} s ({:.0} ms a step){}", j + 1, run, tokens(plan), dt, dt * 1e3 / run as f64, how);
        lats.push(x);
    }
    drop(work);
    drop(txt);
    drop(flux);

    // 4. decode -> PNG
    let vw = vae.work(4 * plans.iter().map(|(_, h2, w2)| h2 * w2).max().unwrap(), 0)?;
    for (j, ((_, h2, w2), x)) in plans.iter().zip(&lats).enumerate() {
        let t2 = Instant::now();
        let c = &vae.cfg;
        let z = crate::latent::unpack(x, *h2, *w2, c.latent, &vae.bn_mean, &vae.bn_var, c.bn_eps);
        let (pic, ph, pw) = vae.decode(g, &vw, &to_bf16(&z), 2 * h2, 2 * w2, None);
        let mut img = Rgb { w: pw, h: ph, px: pipeline::to_u8(&pipeline::pixels_out(&pic)) };
        if let Some((fw, fh)) = fit {
            img = image::fit_cover(&img, fw, fh);
        }
        let mut lit = String::new();
        if match_light {
            // the render's light back on the picture (see image::match_light)
            let t3 = Instant::now();
            let mut frame = image::read_png(&jobs[j].refs[0])?;
            if (frame.w, frame.h) != (img.w, img.h) {
                frame = image::fit_cover(&frame, img.w, img.h);
            }
            img = image::match_light_default(&img, &frame)?;
            lit = format!(", the render's light put back in {:.2} s", t3.elapsed().as_secs_f64());
        }
        write_png_whole(&jobs[j].out, &img)?;
        println!("  picture {}: decoded {}x{}{}{} and saved {} in {:.2} s", j + 1, pw, ph, if fit.is_some() { format!(" (fitted to {}x{})", img.w, img.h) } else { String::new() }, lit, jobs[j].out, t2.elapsed().as_secs_f64());
    }
    println!("done in {:.1} s (seed {})", t_all.elapsed().as_secs_f64(), seed);
    Ok(())
}
