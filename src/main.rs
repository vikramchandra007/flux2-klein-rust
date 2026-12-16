//! stills: photoreal stills for the Shenzhen live wallpaper.
//! FLUX.2 [klein] 4B written from scratch in Rust, with hand-written CUDA kernels.
//! No Python, no PyTorch, no crates: the program talks to the NVIDIA driver directly.
#![allow(dead_code)]

mod app;
mod bench_model;
mod cuda;
mod flux2;
mod image;
mod json;
mod latent;
mod num;
mod ops;
mod pipeline;
mod qwen3;
mod safetensors;
mod selftest;
mod tokenizer;
mod vae;
mod verify;
mod verify_real;
mod weights;
mod win;

use std::time::Instant;

/// The GPU kernels: kernels/kernels.cu compiled to PTX by ptxgen at build time; the driver turns it into GPU code.
static PTX: &str = include_str!("../kernels/kernels.ptx");

fn open_gpu() -> cuda::Gpu {
    let t0 = Instant::now();
    match cuda::Gpu::new(PTX) {
        Ok(g) => {
            let (free, total) = g.mem_info();
            println!(
                "GPU: {} (compute {}.{}, {} SMs), driver CUDA {}.{}, {:.1} of {:.1} GB free, kernels ready in {} ms",
                g.name,
                g.cc.0,
                g.cc.1,
                g.sms,
                g.driver / 1000,
                (g.driver % 1000) / 10,
                free as f64 / 1e9,
                total as f64 / 1e9,
                t0.elapsed().as_millis()
            );
            g
        }
        Err(e) => {
            eprintln!("cannot start the GPU: {}", e);
            std::process::exit(2);
        }
    }
}

fn usage() {
    println!("stills - photoreal stills for the Shenzhen live wallpaper (FLUX.2 [klein] 4B in Rust + CUDA)");
    println!();
    println!("  stills generate --model <folder> --prompt \"...\" --out <file.png> [--ref <picture.png>]... [--size WxH]");
    println!("                  [--steps 4] [--seed N] [--q8] [--noise <file.safetensors>] [--cache <folder>]");
    println!("                  [--ref-area <pixels>] [--ref-pad] [--fit WxH] [--match-light] [--min-free-gb <GB>]");
    println!("                  [--anchor-noise <s> | --anchor <k>]");
    println!("                    make a still (with reference pictures: an edit of them); --anchor-noise starts from");
    println!("                    the first reference picture at noise level s (0..1) instead of pure noise, --anchor");
    println!("                    from it at step k's level with the first k steps skipped, so its layout stays");
    println!("  stills generate ... --job <ref.png> <out.png> [--job <ref.png> <out.png>]...");
    println!("                    several edits in one run (each model loaded once)");
    println!("                    exit codes: 0 done, 1 failed, 2 no usable GPU, 3 not enough graphics memory");
    println!("  stills info       show the GPU and check that the kernels load");
    println!("  stills selftest   check every GPU kernel against an exact CPU version");
    println!("  stills bench      measure the speed of the heavy kernels");
    println!("  stills verify-tiny <folder>   check the models against small copies of the official ones");
    println!("  stills verify-real-tok <model>/tokenizer <tests.json>   check the tokenizer on the real word list");
    println!("  stills verify-real <model folder> <reference folder>   check everything against the real model");
    println!("  stills bench-model [--q8] [--size 1920x1088] [--ref 1360x768 | --noref]");
    println!("                    full-size speed and memory test with stand-in weights");
    println!("  stills match-light <render.png> <still.png> <out.png> [r eps dead [cdead]]");
    println!("                    the render's light on a repainted picture (generate's --match-light)");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("info") => {
            open_gpu();
        }
        Some("selftest") => {
            let g = open_gpu();
            let t0 = Instant::now();
            let ok = selftest::run(&g);
            println!("selftest took {:.1} s", t0.elapsed().as_secs_f64());
            if !ok {
                std::process::exit(1);
            }
        }
        Some("bench") => {
            let g = open_gpu();
            selftest::bench(&g);
        }
        Some("png-raw") => {
            // debugging aid: decode a PNG and write its RGB bytes (used by the tests)
            match (args.get(2), args.get(3)) {
                (Some(i), Some(o)) => match image::read_png(i) {
                    Ok(img) => {
                        std::fs::write(o, &img.px).expect("write failed");
                        println!("{}x{}", img.w, img.h);
                    }
                    Err(e) => {
                        eprintln!("{}", e);
                        std::process::exit(1);
                    }
                },
                _ => eprintln!("usage: stills png-raw <in.png> <out.raw>"),
            }
        }
        Some("match-light") => {
            // match-light <render.png> <still.png> <out.png> [r eps dead [cdead]]: generate's --match-light on its own
            // (tests); cdead defaults to 0 (colour follows the render in full)
            let res = (|| -> Result<String, String> {
                let a = |i: usize| args.get(i).cloned().ok_or_else(|| "usage: stills match-light <render.png> <still.png> <out.png> [r eps dead [cdead]]".to_string());
                let (render, still) = (image::read_png(&a(2)?)?, image::read_png(&a(3)?)?);
                let t = std::time::Instant::now();
                let out = match (args.get(5), args.get(6), args.get(7)) {
                    (Some(r), Some(e), Some(d)) => image::match_light(&still, &render, r.parse().map_err(|_| "bad r")?,
                        e.parse().map_err(|_| "bad eps")?, d.parse().map_err(|_| "bad dead")?,
                        match args.get(8) { Some(c) => c.parse().map_err(|_| "bad cdead")?, None => 0.0 })?,
                    _ => image::match_light_default(&still, &render)?,
                };
                let ms = t.elapsed().as_secs_f64() * 1000.0;
                image::write_png(&a(4)?, &out)?;
                Ok(format!("{}x{} in {:.0} ms", out.w, out.h, ms))
            })();
            match res {
                Ok(m) => println!("{}", m),
                Err(e) => {
                    eprintln!("match-light failed: {}", e);
                    std::process::exit(1);
                }
            }
        }
        Some("png-resize") | Some("png-prepare") => {
            // debugging aids for the tests: Pillow-exact Lanczos resize, and the pipeline's reference preparation
            let prep = args[1] == "png-prepare";
            let res = (|| -> Result<String, String> {
                let a = |i: usize| args.get(i).cloned().ok_or_else(|| "missing argument".to_string());
                let img = image::read_png(&a(2)?)?;
                let (out, path) = if prep {
                    // png-prepare <in> <out> [--pad] [--area N]: generate's --ref-pad / --ref-area
                    let area = match args.iter().position(|s| s == "--area") {
                        Some(i) => args.get(i + 1).and_then(|s| s.parse::<usize>().ok()).ok_or("bad --area")?,
                        None => 1024 * 1024,
                    };
                    let pic = if args.iter().any(|s| s == "--pad") { image::prepare_reference_pad(&img, 16, area) } else { image::prepare_reference_area(&img, 16, area) };
                    (pic, a(3)?)
                } else if args.get(5).map(|s| s == "--fit").unwrap_or(false) {
                    // png-resize <in> W H --fit <out>: generate's --fit
                    let w = a(3)?.parse::<usize>().map_err(|_| "bad width")?;
                    let h = a(4)?.parse::<usize>().map_err(|_| "bad height")?;
                    if w == 0 || h == 0 || w > 16384 || h > 16384 {
                        return Err("bad size".into());
                    }
                    (image::fit_cover(&img, w, h), a(6)?)
                } else {
                    let w = a(3)?.parse::<usize>().map_err(|_| "bad width")?;
                    let h = a(4)?.parse::<usize>().map_err(|_| "bad height")?;
                    if w == 0 || h == 0 || w > 16384 || h > 16384 {
                        return Err("bad size".into());
                    }
                    (image::resize(&img, w, h), a(5)?)
                };
                image::write_png(&path, &out)?;
                Ok(format!("{}x{} -> {}x{}", img.w, img.h, out.w, out.h))
            })();
            match res {
                Ok(m) => println!("{}", m),
                Err(e) => {
                    eprintln!("{} failed: {}", args[1], e);
                    std::process::exit(1);
                }
            }
        }
        Some("generate") => {
            let g = open_gpu();
            if let Err(e) = app::generate(&g, &args[2..]) {
                eprintln!("generate failed: {}", e);
                let memory = e.contains(app::NOT_ENOUGH_MEMORY) || e.contains("OUT_OF_MEMORY");
                std::process::exit(if memory { 3 } else { 1 });
            }
        }
        Some("bench-model") => {
            let g = open_gpu();
            if let Err(e) = bench_model::run(&g, &args[2..]) {
                eprintln!("bench-model failed: {}", e);
                std::process::exit(1);
            }
        }
        Some("verify-tiny") => {
            let dir = args.get(2).cloned().unwrap_or_else(|| "testdata/tiny".into());
            let g = open_gpu();
            let t0 = Instant::now();
            let ok = verify::tiny(&g, &dir);
            println!("verify-tiny took {:.1} s: {}", t0.elapsed().as_secs_f64(), if ok { "ALL MATCH" } else { "MISMATCHES FOUND" });
            if !ok {
                std::process::exit(1);
            }
        }
        Some("verify-real") => match (args.get(2), args.get(3)) {
            (Some(model), Some(refs)) => {
                let g = open_gpu();
                let t0 = Instant::now();
                let ok = verify_real::run(&g, model, refs);
                println!("verify-real took {:.1} s: {}", t0.elapsed().as_secs_f64(), if ok { "ALL MATCH" } else { "MISMATCHES FOUND" });
                if !ok {
                    std::process::exit(1);
                }
            }
            _ => usage(),
        },
        Some("verify-real-tok") => match (args.get(2), args.get(3)) {
            (Some(dir), Some(tests)) => match verify::real_tokenizer(dir, tests) {
                Ok(true) => println!("  => tokenizer matches the official one on the real word list"),
                Ok(false) => {
                    println!("  => tokenizer DOES NOT MATCH");
                    std::process::exit(1);
                }
                Err(e) => {
                    eprintln!("verify-real-tok failed: {}", e);
                    std::process::exit(1);
                }
            },
            _ => usage(),
        },
        _ => usage(),
    }
}
