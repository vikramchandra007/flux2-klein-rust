"""Runs the official Flux2KleinPipeline (diffusers 0.42) end to end on the tiny random models that make_tiny_refs.py
saved, so the Rust pipeline (schedule, noise handling, reference-image tokens, Euler steps, unpacking, decoding,
pixel conversion) can be checked as a whole. Text features come from the tiny text-encoder reference (the tokenizer
is checked separately against the real tokenizer files).

Two runs from the same inputs: bf16 (what the real pipeline does) and f32 (the exact answer).
Cases: text-to-image (48x64), and editing with a 64x72 reference picture (output 48x64).

usage: python -I make_tiny_pipeline_ref.py <tiny dir>
"""
import copy
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file

D = sys.argv[1]
torch.set_num_threads(4)
BF = torch.bfloat16

from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2
from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel
from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline
from diffusers.schedulers.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteScheduler

fmeta = json.load(open(os.path.join(D, 'flux_config.json'), encoding='utf-8'))
flux = Flux2Transformer2DModel(**fmeta['config']).eval()
flux.load_state_dict(load_file(os.path.join(D, 'flux_weights.safetensors')))
vcfg = json.load(open(os.path.join(D, 'vae_config.json'), encoding='utf-8'))
vae = AutoencoderKLFlux2(**vcfg).eval()
vae.load_state_dict(load_file(os.path.join(D, 'vae_weights.safetensors')))
embeds = load_file(os.path.join(D, 'qwen_io.safetensors'))['bf16.embeds'].to(BF)  # [64, 768]

# FLUX.2 [klein]'s scheduler settings (dynamic, exponential time shift; the pipeline supplies sigmas and mu)
SCHED = dict(num_train_timesteps=1000, shift=3.0, use_dynamic_shifting=True, base_shift=0.5, max_shift=1.15,
             base_image_seq_len=256, max_image_seq_len=4096, time_shift_type='exponential')

H, W, STEPS, RH, RW = 48, 64, 4, 64, 72
g = torch.Generator().manual_seed(7)
noise = torch.randn(1, 128, H // 8, W // 8, generator=g).to(BF)
rng = np.random.RandomState(3)
yy, xx = np.mgrid[0:RH, 0:RW]
ref = np.stack([128 + 100 * np.sin(xx / 7.0 + c) * np.cos(yy / 5.0 - c) for c in range(3)], -1)
ref = np.clip(ref + rng.randn(RH, RW, 3) * 12, 0, 255).astype(np.uint8)

out = {
    'in.embeds': embeds.float(),
    'in.noise': noise[0].permute(1, 2, 0).reshape(-1, 128).float(),  # packed token order (row by row)
    'in.ref': torch.from_numpy(ref.astype(np.float32)),
}

for tag, dt in (('bf16', BF), ('f32', torch.float32)):
    pipe = Flux2KleinPipeline(scheduler=FlowMatchEulerDiscreteScheduler(**SCHED), vae=copy.deepcopy(vae).to(dt),
                              text_encoder=None, tokenizer=None, transformer=copy.deepcopy(flux).to(dt),
                              is_distilled=True)
    pipe.set_progress_bar_config(disable=True)
    for case, image in (('t2i', None), ('edit', Image.fromarray(ref))):
        caps = []

        def cb(p, i, t, kw):
            caps.append(kw['latents'][0].float().clone())
            return {}

        with torch.no_grad():
            img = pipe(image=image, prompt=None, prompt_embeds=embeds.to(dt).unsqueeze(0), height=H, width=W,
                       num_inference_steps=STEPS, guidance_scale=1.0, latents=noise.to(dt), output_type='np',
                       callback_on_step_end=cb, callback_on_step_end_tensor_inputs=['latents'], return_dict=False)[0]
        for i, c in enumerate(caps):
            out[f'{tag}.{case}.step{i}'] = c
        out[f'{tag}.{case}.image'] = torch.from_numpy(np.ascontiguousarray(img[0])).float()
        if tag == 'bf16':
            out[f'{case}.sigmas'] = pipe.scheduler.sigmas.float().clone()
            out[f'{case}.timesteps'] = pipe.scheduler.timesteps.float().clone()
        if image is not None:
            with torch.no_grad():
                pre = pipe.image_processor.preprocess(image, height=RH, width=RW, resize_mode='crop')
                lat, ids = pipe.prepare_image_latents([pre], 1, None, torch.device('cpu'), dt)
            out[f'{tag}.edit.ref_tokens'] = lat[0].float()
            out[f'{tag}.edit.ref_pixels_in'] = pre[0].permute(1, 2, 0).to(dt).float()
            out['edit.ref_ids'] = ids[0].float()
        print(tag, case, 'steps', len(caps), 'image', tuple(img.shape))

save_file({k: v.contiguous() for k, v in out.items()}, os.path.join(D, 'pipe_io.safetensors'))
with open(os.path.join(D, 'pipe_config.json'), 'w', encoding='utf-8', newline='\n') as f:
    json.dump(dict(height=H, width=W, steps=STEPS, ref_height=RH, ref_width=RW, scheduler=SCHED), f, indent=1)
print('saved', len(out), 'tensors')
