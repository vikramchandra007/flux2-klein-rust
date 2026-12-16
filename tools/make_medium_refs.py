"""Medium-size references: the official classes at FLUX.2 [klein] 4B's REAL widths (image model 24 heads x 128 =
3072 wide, MLP 9216, text width 7680; Qwen3-4B 2560 wide, 32/8 heads, MLP 9728; the real 4-level decoder with
128/256/512/512 channels) but only a few layers, random weights, realistic token counts (512 text tokens, a few
thousand image tokens), run by PyTorch on the GPU in bf16 and in f32 (TF32 off). This catches problems that only
show at real sizes (tile edges, multi-tile attention, large offsets) and checks against PyTorch's CUDA code paths.

Files have the same names and keys as testdata/tiny, so `stills verify-tiny <this dir>` checks them.

usage: python -I make_medium_refs.py <out dir>
"""
import copy
import json
import os
import sys

import torch
from safetensors.torch import save_file

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(4321)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
DEV = torch.device('cuda')
BF = torch.bfloat16


def save(name, tensors):
    save_file({k: v.detach().to('cpu').contiguous().clone() for k, v in tensors.items()}, os.path.join(OUT, name))


def randomise(model):
    with torch.no_grad():
        for mod in model.modules():
            if isinstance(mod, torch.nn.Linear):
                mod.weight.normal_(0, 1 / mod.in_features ** 0.5)
                if mod.bias is not None:
                    mod.bias.normal_(0, 0.1)
            elif isinstance(mod, torch.nn.Conv2d):
                fan = mod.in_channels * mod.kernel_size[0] * mod.kernel_size[1]
                mod.weight.normal_(0, 1 / fan ** 0.5)
                if mod.bias is not None:
                    mod.bias.normal_(0, 0.1)
            elif isinstance(mod, torch.nn.Embedding):
                mod.weight.normal_(0, 1)
        for n, p in model.named_parameters():
            if p.ndim == 1 and 'norm' in n:
                if n.endswith('weight'):
                    p.copy_(1 + 0.2 * torch.randn_like(p))
                else:
                    p.copy_(0.1 * torch.randn_like(p))


def keep_rope_f32(model):
    """The official pipeline loads the text encoder with from_pretrained(dtype=bf16), which keeps the rotary
    frequency table in f32. model.to(bf16) rounds that table too (0.59 rad off at position 509), so put the exact f32
    table back; a fresh rotary module computes it the same way transformers does."""
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
    rot = model.model.rotary_emb
    fresh = Qwen3RotaryEmbedding(config=model.config)
    assert fresh.inv_freq.dtype == torch.float32
    rot.inv_freq = fresh.inv_freq.to(rot.inv_freq.device)
    if hasattr(rot, 'original_inv_freq'):
        rot.original_inv_freq = rot.inv_freq


def nhwc(x):
    return x[0].permute(1, 2, 0).float()


def flux_test():
    from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel
    cfg = dict(patch_size=1, in_channels=128, num_layers=1, num_single_layers=1, attention_head_dim=128,
               num_attention_heads=24, joint_attention_dim=7680, timestep_guidance_channels=256, mlp_ratio=3.0,
               axes_dims_rope=[32, 32, 32, 32], rope_theta=2000, eps=1e-6, guidance_embeds=False)
    mb = Flux2Transformer2DModel(**cfg).eval()
    randomise(mb)
    mb = mb.to(BF).to(DEV)
    hl, wl, hr, wr, st = 40, 48, 24, 32, 512
    hs = torch.randn(1, hl * wl + hr * wr, 128).to(BF).to(DEV)
    ehs = torch.randn(1, st, 7680).to(BF).to(DEV)
    lat_ids = torch.cartesian_prod(torch.arange(1), torch.arange(hl), torch.arange(wl), torch.arange(1))
    ref_ids = torch.cartesian_prod(torch.tensor([10]), torch.arange(hr), torch.arange(wr), torch.arange(1))
    img_ids = torch.cat([lat_ids, ref_ids], 0).unsqueeze(0).to(DEV)
    txt_ids = torch.cartesian_prod(torch.arange(1), torch.arange(1), torch.arange(1), torch.arange(st)).unsqueeze(0).to(DEV)
    ts = 0.25  # bf16(0.25) * 1000 = 250 is exact in bf16: both runs see the same timestep
    out = {'in.hs': hs[0], 'in.ehs': ehs[0], 'in.img_ids': img_ids[0].float(), 'in.txt_ids': txt_ids[0].float()}
    for tag, dt in (('bf16', BF), ('f32', torch.float32)):
        model = mb if dt == BF else copy.deepcopy(mb).float()
        caps, hooks = {}, []
        hooks.append(model.time_guidance_embed.register_forward_hook(lambda m, i, o: caps.__setitem__('temb', o[0])))
        for k, blk in enumerate(model.transformer_blocks):
            def hk(m, i, o, k=k):
                caps[f'double{k}_txt'] = o[0][0]
                caps[f'double{k}_img'] = o[1][0]
            hooks.append(blk.register_forward_hook(hk))
        for k, blk in enumerate(model.single_transformer_blocks):
            hooks.append(blk.register_forward_hook(lambda m, i, o, k=k: caps.__setitem__(f'single{k}', o[0])))
        with torch.no_grad():
            y = model(hidden_states=hs.to(dt), encoder_hidden_states=ehs.to(dt), timestep=torch.tensor([ts], device=DEV).to(dt),
                      img_ids=img_ids, txt_ids=txt_ids, guidance=None, return_dict=False)[0]
        for h in hooks:
            h.remove()
        caps['out'] = y[0]
        for k, v in caps.items():
            out[f'{tag}.{k}'] = v.float()
        if dt != BF:
            del model
    save('flux_weights.safetensors', mb.state_dict())
    save('flux_io.safetensors', out)
    with open(os.path.join(OUT, 'flux_config.json'), 'w', encoding='utf-8', newline='\n') as f:
        json.dump(dict(config=cfg, h_lat=hl, w_lat=wl, h_ref=hr, w_ref=wr, txt=st, timestep=ts), f, indent=1)
    print('flux: weights', sum(p.numel() for p in mb.parameters()), 'tokens', st + hl * wl + hr * wr)
    del mb
    torch.cuda.empty_cache()


def qwen_test():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    cfg = Qwen3Config(vocab_size=4096, hidden_size=2560, intermediate_size=9728, num_hidden_layers=4,
                      num_attention_heads=32, num_key_value_heads=8, head_dim=128, max_position_embeddings=1024,
                      rms_norm_eps=1e-6, tie_word_embeddings=True,
                      rope_parameters={'rope_type': 'default', 'rope_theta': 1000000.0}, attention_bias=False)
    mb = Qwen3ForCausalLM(cfg).eval()
    randomise(mb)
    mb = mb.to(BF).to(DEV)
    keep_rope_f32(mb)
    seq, n_real = 512, 37
    ids = torch.randint(0, 4095, (1, seq))
    ids[0, n_real:] = 4095
    mask = torch.zeros(1, seq, dtype=torch.long)
    mask[0, :n_real] = 1
    ids, mask = ids.to(DEV), mask.to(DEV)
    out = {'in.ids': ids[0].float()}
    for tag, dt in (('bf16', BF), ('f32', torch.float32)):
        model = mb if dt == BF else copy.deepcopy(mb).float()
        with torch.no_grad():
            o = model(input_ids=ids, attention_mask=mask, output_hidden_states=True, use_cache=False)
        for k in (1, 2, 3):
            out[f'{tag}.h{k}'] = o.hidden_states[k][0].float()
        emb = torch.stack([o.hidden_states[k] for k in (1, 2, 3)], dim=1)
        out[f'{tag}.embeds'] = emb.permute(0, 2, 1, 3).reshape(seq, 3 * 2560).float()
        if dt != BF:
            del model
    # only what the engine reads: the embedding table and layers 0-2 (layer 3 exists so that hidden state 3 is a
    # plain layer output, not the final normed one)
    sd = {k: v for k, v in mb.state_dict().items() if k != 'lm_head.weight' and not k.startswith('model.layers.3.')}
    save('qwen_weights.safetensors', sd)
    save('qwen_io.safetensors', out)
    with open(os.path.join(OUT, 'qwen_config.json'), 'w', encoding='utf-8', newline='\n') as f:
        json.dump(dict(vocab_size=4096, hidden_size=2560, intermediate_size=9728, num_hidden_layers=4,
                       num_attention_heads=32, num_key_value_heads=8, head_dim=128, rms_norm_eps=1e-6,
                       rope_theta=1000000.0, seq=seq, n_real=n_real, layers=[1, 2, 3]), f, indent=1)
    print('qwen: weights', sum(p.numel() for p in mb.parameters()))
    del mb
    torch.cuda.empty_cache()


def vae_test():
    from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2
    from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline as P
    cfg = dict(in_channels=3, out_channels=3, down_block_types=['DownEncoderBlock2D'] * 4,
               up_block_types=['UpDecoderBlock2D'] * 4, block_out_channels=[128, 256, 512, 512], layers_per_block=2,
               latent_channels=32, norm_num_groups=32, sample_size=1024, mid_block_add_attention=True,
               batch_norm_eps=1e-4, patch_size=[2, 2])
    mb = AutoencoderKLFlux2(**cfg).eval()
    randomise(mb)
    with torch.no_grad():
        mb.bn.running_mean.normal_(0, 0.5)
        mb.bn.running_var.uniform_(0.5, 2.0)
    mb = mb.to(BF).to(DEV)
    img = (torch.rand(1, 3, 256, 384) * 2 - 1).to(BF).to(DEV)
    z = torch.randn(1, 32, 32, 48).to(BF).to(DEV)
    out = {'in.img': nhwc(img), 'in.z': nhwc(z)}
    for tag, dt in (('bf16', BF), ('f32', torch.float32)):
        model = mb if dt == BF else copy.deepcopy(mb).float()
        caps, hooks = {}, []
        for k, blk in enumerate(model.encoder.down_blocks):
            hooks.append(blk.register_forward_hook(lambda m, i, o, k=k: caps.__setitem__(f'enc_down{k}', o)))
        hooks.append(model.encoder.mid_block.register_forward_hook(lambda m, i, o: caps.__setitem__('enc_mid', o)))
        hooks.append(model.decoder.mid_block.register_forward_hook(lambda m, i, o: caps.__setitem__('dec_mid', o)))
        for k, blk in enumerate(model.decoder.up_blocks):
            hooks.append(blk.register_forward_hook(lambda m, i, o, k=k: caps.__setitem__(f'dec_up{k}', o)))
        with torch.no_grad():
            caps['enc_mean'] = model.encode(img.to(dt)).latent_dist.mode()
            caps['dec_out'] = model.decode(z.to(dt)).sample
        for h in hooks:
            h.remove()
        for k, v in caps.items():
            out[f'{tag}.{k}'] = nhwc(v)
        if dt != BF:
            del model
    with torch.no_grad():
        mean = mb.encode(img).latent_dist.mode()
        lat = P._patchify_latents(mean)
        bn_m = mb.bn.running_mean.view(1, -1, 1, 1).to(BF)
        bn_s = torch.sqrt(mb.bn.running_var.view(1, -1, 1, 1) + mb.config.batch_norm_eps).to(BF)
        lat = (lat - bn_m) / bn_s
        packed = P._pack_latents(lat)
        ids = P._prepare_latent_ids(lat).to(DEV)
        un = P._unpack_latents_with_ids(packed, ids)
        un = un * bn_s + bn_m
        un = P._unpatchify_latents(un)
    out['pack.mean'] = nhwc(mean)
    out['pack.packed'] = packed[0].float()
    out['pack.unpacked'] = nhwc(un)
    save('vae_weights.safetensors', mb.state_dict())
    save('vae_io.safetensors', out)
    with open(os.path.join(OUT, 'vae_config.json'), 'w', encoding='utf-8', newline='\n') as f:
        json.dump(cfg, f, indent=1)
    print('vae: weights', sum(p.numel() for p in mb.parameters()))


if __name__ == '__main__':
    parts = sys.argv[2:] or ['flux', 'qwen', 'vae']
    if 'flux' in parts:
        flux_test()
    if 'qwen' in parts:
        qwen_test()
    if 'vae' in parts:
        vae_test()
    print('saved to', OUT, '; GPU peak', round(torch.cuda.max_memory_allocated() / 1e9, 2), 'GB')
