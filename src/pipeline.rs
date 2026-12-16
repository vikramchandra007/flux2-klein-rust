//! The FLUX.2 [klein] pipeline (diffusers Flux2KleinPipeline, Apache-2.0): timestep schedule, Euler steps,
//! reference pictures for editing, latent packing and conversion to pixels. The distilled model needs no
//! classifier-free guidance, so each step is one evaluation of the image model.

use crate::cuda::{Buf, Gpu};
use crate::flux2::{Flux2, Work};
use crate::latent;
use crate::num::*;
use crate::vae::{Vae, VaeWork};

/// compute_empirical_mu from the klein pipeline: how strongly the schedule leans towards high noise.
pub fn empirical_mu(seq: usize, steps: usize) -> f64 {
    let (a1, b1) = (8.73809524e-05, 1.89833333);
    let (a2, b2) = (0.00016927, 0.45666666);
    let s = seq as f64;
    if seq > 4300 {
        return a2 * s + b2;
    }
    let m200 = a2 * s + b2;
    let m10 = a1 * s + b1;
    let a = (m200 - m10) / 190.0;
    let b = m200 - 200.0 * a;
    a * steps as f64 + b
}

/// Noise levels for each step plus the final 0, as FlowMatchEulerDiscreteScheduler computes them with the klein
/// settings (sigmas = linspace(1, 1/n, n) in f64, then f32; exponential time shift by mu, in f32).
pub fn sigmas(steps: usize, seq: usize) -> Vec<f32> {
    assert!(steps >= 1);
    let em = empirical_mu(seq, steps).exp() as f32;
    let mut v: Vec<f32> = (0..steps)
        .map(|i| {
            let lin = if i + 1 == steps { 1.0 / steps as f64 } else { 1.0 + i as f64 * ((1.0 / steps as f64 - 1.0) / (steps - 1).max(1) as f64) };
            let s = lin as f32;
            em / (em + (1.0f32 / s - 1.0f32))
        })
        .collect();
    v.push(0.0);
    v
}

/// The same kind of schedule started part-way, at noise level `start` (0..1) instead of 1: `steps` steps on
/// linspace(t0, t0/n, n), where t0 is the unshifted time whose shifted level is `start`, then the same shift
/// (for --anchor-noise).
pub fn sigmas_from(steps: usize, seq: usize, start: f32) -> Vec<f32> {
    assert!(steps >= 1 && start > 0.0 && start < 1.0);
    let em = empirical_mu(seq, steps).exp() as f32;
    let t0 = 1.0 / (1.0 + em * (1.0 / start - 1.0));
    let mut v: Vec<f32> = (0..steps)
        .map(|i| {
            let t = t0 * (1.0 - i as f32 / steps as f32);
            em / (em + (1.0 / t - 1.0))
        })
        .collect();
    v.push(0.0);
    v
}

/// The timestep the pipeline hands the image model for noise level sigma: bf16(bf16(sigma * 1000) / 1000).
pub fn model_timestep(sigma: f32) -> f32 {
    rbf(rbf(sigma * 1000.0) / 1000.0)
}

/// Encoded reference picture: tokens (bf16) on a h2 x w2 grid.
pub struct RefImage {
    pub tokens: Vec<u16>,
    pub h2: usize,
    pub w2: usize,
}

/// Token positions: text (0, 0, 0, l), the picture being made (0, y, x, 0), reference i (10 (i + 1), y, x, 0).
pub fn positions(s_txt: usize, h2: usize, w2: usize, refs: &[(usize, usize)]) -> Vec<[f32; 4]> {
    let mut ids: Vec<[f32; 4]> = (0..s_txt).map(|l| [0.0, 0.0, 0.0, l as f32]).collect();
    for y in 0..h2 {
        for x in 0..w2 {
            ids.push([0.0, y as f32, x as f32, 0.0]);
        }
    }
    for (i, &(rh, rw)) in refs.iter().enumerate() {
        let t = 10.0 * (i + 1) as f32;
        for y in 0..rh {
            for x in 0..rw {
                ids.push([t, y as f32, x as f32, 0.0]);
            }
        }
    }
    ids
}

/// Pipeline pixel input: RGB bytes -> bf16(2 * (p / 255) - 1).
pub fn pixels_in(rgb: &[u8]) -> Vec<u16> {
    rgb.iter().map(|&p| f2bf(2.0 * (p as f32 / 255.0) - 1.0)).collect()
}

/// Pipeline pixel output: decoder output (bf16, about -1..1) -> 0..1 as bf16(x * 0.5 + 0.5), clamped.
pub fn pixels_out(pic: &[u16]) -> Vec<f32> {
    pic.iter().map(|&p| rbf(bf2f(p) * 0.5 + 0.5).clamp(0.0, 1.0)).collect()
}

/// 0..1 floats -> bytes, rounding half to even like numpy.
pub fn to_u8(v: &[f32]) -> Vec<u8> {
    v.iter().map(|&x| (x * 255.0).round_ties_even().clamp(0.0, 255.0) as u8).collect()
}

pub struct Klein<'a> {
    pub g: &'a Gpu,
    pub flux: &'a Flux2,
    pub vae: &'a Vae,
}

impl<'a> Klein<'a> {
    /// Pixels per token side: decoder downscale x 2 (FLUX.2: 16; the tiny test models: 8).
    pub fn token_px(&self) -> usize {
        2 * self.vae.scale()
    }

    /// Reference picture (RGB bytes, h x w, multiples of token_px) -> tokens.
    pub fn encode_ref(&self, vw: &VaeWork, rgb: &[u8], h: usize, w: usize) -> Result<RefImage, String> {
        let tp = self.token_px();
        if h % tp != 0 || w % tp != 0 || rgb.len() != h * w * 3 {
            return Err(format!("reference picture {}x{} is not a multiple of {}", w, h, tp));
        }
        let (mean, mh, mw) = self.vae.encode(self.g, vw, &pixels_in(rgb), h, w, None)?;
        let c = &self.vae.cfg;
        let t = latent::pack(&from_bf16(&mean), mh, mw, c.latent, &self.vae.bn_mean, &self.vae.bn_var, c.bn_eps);
        Ok(RefImage { tokens: to_bf16(&t), h2: mh / 2, w2: mw / 2 })
    }

    /// The denoising loop from `start` (0 = pure noise) to the end. x: tokens [h2*w2][channels] (bf16 values),
    /// overwritten step by step; on_step sees the tokens after each step. txt: bf16 [s_txt][joint] on the GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise(&self, w: &Work, txt: &Buf, s_txt: usize, x: &mut [f32], h2: usize, w2: usize, refs: &[RefImage], sig: &[f32], start: usize, mut on_step: impl FnMut(usize, &[f32])) -> Result<(), String> {
        let c = &self.flux.cfg;
        let n = h2 * w2;
        assert_eq!(x.len(), n * c.in_ch);
        let rdims: Vec<(usize, usize)> = refs.iter().map(|r| (r.h2, r.w2)).collect();
        let ids = positions(s_txt, h2, w2, &rdims);
        w.set_positions(c, &ids);
        let s_img = ids.len() - s_txt;
        let xin = Buf::new(s_img * c.in_ch * 2)?;
        let mut off = n * c.in_ch * 2;
        for r in refs {
            xin.write(off, &r.tokens);
            off += r.tokens.len() * 2;
        }
        let vout = Buf::new(n * c.in_ch * 4)?;
        for i in start..sig.len() - 1 {
            xin.write(0, &to_bf16(x));
            self.flux.forward(self.g, w, xin.ptr, s_img, txt.ptr, s_txt, model_timestep(sig[i]), n, vout.ptr, None);
            let v = vout.read::<f32>(0, n * c.in_ch);
            // FlowMatchEulerDiscreteScheduler.step: f32 sample + bf16(dt * velocity), stored back as bf16
            let dt = sig[i + 1] - sig[i];
            for (xi, vi) in x.iter_mut().zip(&v) {
                *xi = rbf(*xi + rbf(dt * vi));
            }
            on_step(i, x);
        }
        Ok(())
    }

    /// Latent tokens -> picture as 0..1 RGB floats [h][w][3] (the pipeline's "np" output).
    pub fn decode(&self, vw: &VaeWork, tokens: &[f32], h2: usize, w2: usize) -> (Vec<f32>, usize, usize) {
        let c = &self.vae.cfg;
        let z = latent::unpack(tokens, h2, w2, c.latent, &self.vae.bn_mean, &self.vae.bn_var, c.bn_eps);
        let (pic, ph, pw) = self.vae.decode(self.g, vw, &to_bf16(&z), 2 * h2, 2 * w2, None);
        (pixels_out(&pic), ph, pw)
    }
}
