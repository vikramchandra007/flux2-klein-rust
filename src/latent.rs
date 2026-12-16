//! Moving latents between the image decoder's layout and the image model's tokens, exactly as Flux2KleinPipeline
//! does it: each 2x2 block of latent pixels becomes one token of 4x the channels (channel c*4 + dy*2 + dx), then a
//! fixed batch-norm (statistics stored with the decoder) is applied. All arithmetic rounds to bf16 at the same
//! points as the pipeline's bf16 PyTorch code.

use crate::num::rbf;

/// The decoder's batch-norm statistics as the pipeline uses them: mean as bf16, std = bf16(sqrt(bf16(var + eps))).
pub fn bn_mean_std(bn_mean: &[f32], bn_var: &[f32], eps: f32) -> (Vec<f32>, Vec<f32>) {
    let m = bn_mean.iter().map(|&x| rbf(x)).collect();
    let s = bn_var.iter().map(|&v| rbf(rbf(rbf(v) + eps).sqrt())).collect();
    (m, s)
}

/// Encoder output (latent means, NHWC [h][w][c], bf16 values) -> tokens [(h/2)*(w/2)][4c], row by row.
pub fn pack(mean: &[f32], h: usize, w: usize, c: usize, bn_mean: &[f32], bn_var: &[f32], eps: f32) -> Vec<f32> {
    assert!(h % 2 == 0 && w % 2 == 0 && mean.len() == h * w * c && bn_mean.len() == 4 * c);
    let (m, s) = bn_mean_std(bn_mean, bn_var, eps);
    let (h2, w2, c4) = (h / 2, w / 2, 4 * c);
    let mut out = vec![0f32; h2 * w2 * c4];
    for y in 0..h2 {
        for x in 0..w2 {
            let o = (y * w2 + x) * c4;
            for dy in 0..2 {
                for dx in 0..2 {
                    let src = ((2 * y + dy) * w + 2 * x + dx) * c;
                    for ch in 0..c {
                        let k = ch * 4 + dy * 2 + dx;
                        out[o + k] = rbf(rbf(mean[src + ch] - m[k]) / s[k]);
                    }
                }
            }
        }
    }
    out
}

/// Tokens [h2*w2][4c] (bf16 values) -> decoder input NHWC [2*h2][2*w2][c], undoing the batch-norm.
pub fn unpack(tokens: &[f32], h2: usize, w2: usize, c: usize, bn_mean: &[f32], bn_var: &[f32], eps: f32) -> Vec<f32> {
    let c4 = 4 * c;
    assert!(tokens.len() == h2 * w2 * c4 && bn_mean.len() == c4);
    let (m, s) = bn_mean_std(bn_mean, bn_var, eps);
    let (h, w) = (2 * h2, 2 * w2);
    let mut out = vec![0f32; h * w * c];
    for y in 0..h2 {
        for x in 0..w2 {
            let o = (y * w2 + x) * c4;
            for dy in 0..2 {
                for dx in 0..2 {
                    let dst = ((2 * y + dy) * w + 2 * x + dx) * c;
                    for ch in 0..c {
                        let k = ch * 4 + dy * 2 + dx;
                        out[dst + ch] = rbf(rbf(tokens[o + k] * s[k]) + m[k]);
                    }
                }
            }
        }
    }
    out
}
