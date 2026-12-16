"""References from the REAL FLUX.2 [klein] 4B, made with the official code (diffusers Flux2KleinPipeline and
transformers Qwen3) on the GPU, one model at a time so everything fits in 16 GB next to the running wallpaper.

  text  the official text encoder (from_pretrained dtype=bf16, as the pipeline loads it) gives the prompt features for
        two prompts; then the same weights run with f32 arithmetic: the "exact" answer.
  vae   the official decoder in bf16 and f32: encode a picture, decode the result.
  pipe  the official pipeline in bf16 with given prompt features and starting noise: text-to-image at 1024x576 and
        an edit of a real wallpaper picture at 1920x1088 (what the wallpaper will use). Saves every step and the
        final picture. Then the exact answer of the same runs (f32 arithmetic, same noise and prompt features):
        the reference picture's tokens, the first image-model call alone, every step and the final picture.

f32 arithmetic with bf16 weights: every Linear widens its bf16 weight to f32 on the fly (lossless), every other
parameter is made f32. This equals running a full f32 copy of the model, which would not fit in memory.

usage: python -I make_real_refs.py <model folder> <out folder> <reference picture.png> [text] [vae] [pipe]
"""
import gc
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file

M, OUT, REF_PNG = sys.argv[1], sys.argv[2], sys.argv[3]
PARTS = sys.argv[4:] or ['text', 'vae', 'pipe']
os.makedirs(OUT, exist_ok=True)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
DEV = torch.device('cuda')
BF = torch.bfloat16

PROMPTS = [
    'Turn this 3D render of Shenzhen, China into a real photograph. Keep every building, road, tree, the layout and '
    'the camera angle exactly the same. Photorealistic, natural light, real materials, sharp detail.',
    'Photorealistic aerial photograph of Shenzhen, China: glass skyscrapers, apartment blocks with balconies, wide '
    'roads with traffic, trees, the bay in the distance. Natural light, sharp detail.',
]
T2I = dict(height=576, width=1024, seed=11, prompt=1)
EDIT = dict(height=1088, width=1920, seed=12, prompt=0)
STEPS = 4


def free():
    gc.collect()
    torch.cuda.empty_cache()


def exact_mode(model):
    """f32 arithmetic with the bf16 weights kept: Linear weights are widened per call, everything else becomes f32."""
    for mod in model.modules():
        if isinstance(mod, torch.nn.Linear):
            def fwd(x, mod=mod):
                b = None if mod.bias is None else mod.bias.float()
                return torch.nn.functional.linear(x.float(), mod.weight.float(), b)
            mod.forward = fwd
        else:
            for p in mod.parameters(recurse=False):
                p.data = p.data.float()
            for name, b in list(mod.named_buffers(recurse=False)):
                if b.is_floating_point():
                    setattr(mod, name, b.float())
    return model


def save(name, d):
    save_file({k: v.detach().float().cpu().contiguous() for k, v in d.items()}, os.path.join(OUT, name))
    print('  saved', name, len(d), 'tensors', flush=True)


def text_part():
    from transformers import AutoTokenizer, Qwen3ForCausalLM
    from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline
    tok = AutoTokenizer.from_pretrained(os.path.join(M, 'tokenizer'))
    te = Qwen3ForCausalLM.from_pretrained(os.path.join(M, 'text_encoder'), dtype=BF).to(DEV).eval()
    assert te.model.rotary_emb.inv_freq.dtype == torch.float32
    out = {}
    with torch.no_grad():
        for i, p in enumerate(PROMPTS):
            e = Flux2KleinPipeline._get_qwen3_prompt_embeds(te, tok, p, dtype=BF, device=DEV)
            out[f'bf16.text{i}.embeds'] = e[0]
        exact_mode(te)
        for i, p in enumerate(PROMPTS):
            text = tok.apply_chat_template([{'role': 'user', 'content': p}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
            enc = tok(text, return_tensors='pt', padding='max_length', truncation=True, max_length=512)
            o = te.model(input_ids=enc['input_ids'].to(DEV), attention_mask=enc['attention_mask'].to(DEV),
                         output_hidden_states=True, use_cache=False)
            hs = torch.stack([o.hidden_states[k] for k in (9, 18, 27)], dim=1)
            out[f'f32.text{i}.embeds'] = hs.permute(0, 2, 1, 3).reshape(512, -1)
            out[f'text{i}.ids'] = enc['input_ids'][0].float()
            out[f'text{i}.n_real'] = enc['attention_mask'][0].sum().float().reshape(1)
    for i in range(len(PROMPTS)):
        a, b = out[f'bf16.text{i}.embeds'].float(), out[f'f32.text{i}.embeds'].float()
        print(f'  prompt {i}: torch bf16 vs exact {((a - b).norm() / b.norm()).item():.3e}', flush=True)
    save('real_text.safetensors', out)
    with open(os.path.join(OUT, 'real_prompts.json'), 'w', encoding='utf-8', newline='\n') as fh:
        json.dump(dict(prompts=PROMPTS), fh, indent=1)
    del te
    free()


def load_vae(dtype):
    from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2
    return AutoencoderKLFlux2.from_pretrained(os.path.join(M, 'vae'), torch_dtype=dtype).to(DEV).eval()


def nhwc(x):
    return x[0].permute(1, 2, 0)


def vae_part():
    pic = Image.open(REF_PNG).convert('RGB').resize((1024, 576), Image.LANCZOS)
    img = torch.from_numpy(np.asarray(pic).astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1)[None].to(DEV)
    out = {'in.img': nhwc(img.to(BF))}
    vb = load_vae(BF)
    with torch.no_grad():
        mean_b = vb.encode(img.to(BF)).latent_dist.mode()
        out['bf16.enc_mean'] = nhwc(mean_b)
        out['in.z'] = nhwc(mean_b)
        out['bf16.dec_out'] = nhwc(vb.decode(mean_b).sample)
    del vb
    free()
    vf = load_vae(torch.float32)
    with torch.no_grad():
        out['f32.enc_mean'] = nhwc(vf.encode(img.to(BF).float()).latent_dist.mode())
        out['f32.dec_out'] = nhwc(vf.decode(mean_b.float()).sample)
    del vf
    free()
    for k in ('enc_mean', 'dec_out'):
        a, b = out[f'bf16.{k}'].float(), out[f'f32.{k}'].float()
        print(f'  {k}: torch bf16 vs exact {((a - b).norm() / b.norm()).item():.3e}', flush=True)
    save('real_vae.safetensors', out)


def pipe_part():
    from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel
    from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline
    text = load_file(os.path.join(OUT, 'real_text.safetensors'))
    tr = Flux2Transformer2DModel.from_pretrained(os.path.join(M, 'transformer'), torch_dtype=BF).to(DEV).eval()
    pipe = Flux2KleinPipeline.from_pretrained(M, text_encoder=None, tokenizer=None, transformer=tr,
                                              vae=load_vae(BF), torch_dtype=BF)
    pipe.set_progress_bar_config(disable=True)
    ref_pic = Image.open(REF_PNG).convert('RGB')
    out, calls = {}, {}
    store = {}
    orig_prep = pipe.prepare_image_latents

    def prep(images, *a, **k):
        lat, ids = orig_prep(images, *a, **k)
        store['pixels'], store['tokens'], store['ids'] = images[0], lat, ids
        return lat, ids

    pipe.prepare_image_latents = prep

    def pre_hook(mod, args, kwargs):
        if 'first' not in calls:
            calls['first'] = {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in kwargs.items()}

    def post_hook(mod, args, kwargs, output):
        if 'out' not in calls:
            calls['out'] = output[0].detach().clone()

    h1 = tr.register_forward_pre_hook(pre_hook, with_kwargs=True)
    h2 = tr.register_forward_hook(post_hook, with_kwargs=True)
    for case, cfg, image in (('t2i', T2I, None), ('edit', EDIT, ref_pic)):
        calls.clear()
        store.clear()
        H, W = cfg['height'], cfg['width']
        g = torch.Generator().manual_seed(cfg['seed'])
        noise = torch.randn(1, 128, H // 16, W // 16, generator=g).to(BF)
        emb = text[f'bf16.text{cfg["prompt"]}.embeds'].to(BF).to(DEV)
        caps = []

        def cb(p, i, t, kw):
            caps.append(kw['latents'][0].float().clone())
            if i == STEPS - 1:
                # the decoder comes next: the image model waits in main memory, so both fit next to what other
                # programs hold on the card (the same sums on the same card: nothing changes in the results)
                tr.to('cpu')
                free()
            return {}

        tr.to(DEV)
        with torch.no_grad():
            img = pipe(image=image, prompt=None, prompt_embeds=emb[None], height=H, width=W, num_inference_steps=STEPS,
                       guidance_scale=1.0, latents=noise.to(DEV), output_type='np', callback_on_step_end=cb,
                       callback_on_step_end_tensor_inputs=['latents'], return_dict=False)[0]
        out[f'{case}.noise'] = noise[0].permute(1, 2, 0).reshape(-1, 128)
        for i, c in enumerate(caps):
            out[f'bf16.{case}.step{i}'] = c
        out[f'bf16.{case}.image'] = torch.from_numpy(np.ascontiguousarray(img[0]))
        out[f'{case}.sigmas'] = pipe.scheduler.sigmas.float().clone()
        out[f'{case}.timesteps'] = pipe.scheduler.timesteps.float().clone()
        f = calls['first']
        for k in ('hidden_states', 'encoder_hidden_states', 'timestep', 'img_ids', 'txt_ids'):
            out[f'fwd.{case}.{k}'] = f[k][0] if f[k].dim() > 1 else f[k]
        out[f'fwd.{case}.bf16_out'] = calls['out'][0]
        if image is not None:
            out['edit.ref_pixels_in'] = store['pixels'][0].permute(1, 2, 0).to(BF)
            out['bf16.edit.ref_tokens'] = store['tokens'][0]
            out['edit.ref_ids'] = store['ids'][0]
        print(f'  {case}: {len(caps)} steps, picture {tuple(img.shape)}, first call '
              f'{tuple(f["hidden_states"].shape)} image tokens + {tuple(f["encoder_hidden_states"].shape)} text',
              flush=True)
    h1.remove()
    h2.remove()
    del pipe
    free()
    # The exact answer: the same runs with f32 arithmetic. Memory-saving attention is required (a plain attention
    # table for the 12752-token edit run would need 16 GB), so it is forced: no silent fallback.
    from torch.nn.attention import sdpa_kernel, SDPBackend

    def rel(a, b):
        a, b = a.float().to(DEV), b.float().to(DEV)
        return ((a - b).norm() / b.norm()).item()

    vf = load_vae(torch.float32)
    bn_mean = vf.bn.running_mean.view(1, -1, 1, 1).float()
    bn_std = torch.sqrt(vf.bn.running_var.view(1, -1, 1, 1).float() + vf.config.batch_norm_eps)
    finals = {}
    with torch.no_grad(), sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
        # the reference picture's tokens: the same bf16 pixels through the f32 encoder, patchified and normalised
        # (the image model still waits in main memory: room for the encoder)
        pix = out['edit.ref_pixels_in'].permute(2, 0, 1)[None].float().to(DEV)
        lat = Flux2KleinPipeline._patchify_latents(vf.encode(pix).latent_dist.mode())
        out['f32.edit.ref_tokens'] = Flux2KleinPipeline._pack_latents((lat - bn_mean) / bn_std)[0]
        print(f'  edit reference tokens: torch bf16 vs exact '
              f'{rel(out["bf16.edit.ref_tokens"], out["f32.edit.ref_tokens"]):.3e}', flush=True)
        del pix, lat
        free()
        tr.to(DEV)
        exact_mode(tr)
        for case in ('t2i', 'edit'):
            # the first image-model call alone, from the rounded inputs PyTorch's run gave it
            y = tr(hidden_states=out[f'fwd.{case}.hidden_states'][None].float(),
                   encoder_hidden_states=out[f'fwd.{case}.encoder_hidden_states'][None].float(),
                   timestep=out[f'fwd.{case}.timestep'].float(), img_ids=out[f'fwd.{case}.img_ids'][None],
                   txt_ids=out[f'fwd.{case}.txt_ids'][None], guidance=None, return_dict=False)[0]
            out[f'fwd.{case}.f32_out'] = y[0]
            print(f'  {case} first call: torch bf16 vs exact {rel(out[f"fwd.{case}.bf16_out"], y[0]):.3e}', flush=True)
            # the whole run from the same noise and prompt features, nothing rounded
            sig, ts = out[f'{case}.sigmas'].float().to(DEV), out[f'{case}.timesteps'].float().to(DEV)
            x = out[f'{case}.noise'].float().to(DEV)
            n = x.shape[0]
            ehs = out[f'fwd.{case}.encoder_hidden_states'][None].float().to(DEV)
            img_ids, txt_ids = out[f'fwd.{case}.img_ids'][None].to(DEV), out[f'fwd.{case}.txt_ids'][None].to(DEV)
            ref = out['f32.edit.ref_tokens'].float().to(DEV) if case == 'edit' else None
            for i in range(STEPS):
                inp = x if ref is None else torch.cat([x, ref], 0)
                v = tr(hidden_states=inp[None], encoder_hidden_states=ehs, timestep=ts[i:i + 1] / 1000,
                       img_ids=img_ids, txt_ids=txt_ids, guidance=None, return_dict=False)[0][0, :n]
                x = x + (sig[i + 1] - sig[i]) * v
                out[f'f32.{case}.step{i}'] = x.clone()
                print(f'  {case} step {i}: torch bf16 vs exact {rel(out[f"bf16.{case}.step{i}"], x):.3e}', flush=True)
            finals[case] = x
    del tr
    free()
    with torch.no_grad(), sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
        for case, cfg in (('t2i', T2I), ('edit', EDIT)):
            h2, w2 = cfg['height'] // 16, cfg['width'] // 16
            lat = finals[case].reshape(h2, w2, -1).permute(2, 0, 1)[None] * bn_std + bn_mean
            img = vf.decode(Flux2KleinPipeline._unpatchify_latents(lat)).sample
            out[f'f32.{case}.image'] = (img * 0.5 + 0.5).clamp(0, 1)[0].permute(1, 2, 0)
            print(f'  {case} picture: torch bf16 vs exact '
                  f'{rel(out[f"bf16.{case}.image"], out[f"f32.{case}.image"]):.3e}', flush=True)
    del vf
    free()
    save('real_pipe.safetensors', out)
    with open(os.path.join(OUT, 'real_config.json'), 'w', encoding='utf-8', newline='\n') as fh:
        json.dump(dict(prompts=PROMPTS, t2i=T2I, edit=EDIT, steps=STEPS, ref_png=os.path.basename(REF_PNG)), fh,
                  indent=1)


if __name__ == '__main__':
    if 'text' in PARTS:
        text_part()
    if 'vae' in PARTS:
        vae_part()
    if 'pipe' in PARTS:
        pipe_part()
    print('done; GPU peak', round(torch.cuda.max_memory_allocated() / 1e9, 2), 'GB', flush=True)
