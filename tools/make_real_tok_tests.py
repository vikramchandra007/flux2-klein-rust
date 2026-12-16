"""Test cases for my tokenizer against the REAL FLUX.2 [klein] 4B tokenizer (Qwen3's: 151k tokens), made with
transformers exactly the way the official pipeline does it (Flux2KleinPipeline._get_qwen3_prompt_embeds):
apply_chat_template(..., add_generation_prompt=True, enable_thinking=False), then padding to 512 with truncation.
Also plain encodes (no template) of tricky texts.

usage: python -I make_real_tok_tests.py <model folder>/tokenizer <out.json>
"""
import json
import sys

from transformers import AutoTokenizer

tok_dir, out = sys.argv[1], sys.argv[2]
tok = AutoTokenizer.from_pretrained(tok_dir)  # no trust_remote_code: only the standard Qwen2 tokenizer class

prompts = [
    'Photorealistic aerial photograph of Shenzhen, China at dusk: glass skyscrapers, apartment blocks with balconies, '
    'wide roads with traffic, trees, the bay in the distance. Shot on a full-frame camera, natural light, sharp detail.',
    'Make this 3D render look like a real photo. Keep every building, road, tree and the camera angle exactly the same.',
    'A wet street in Shenzhen at night',
    '',
    'x',
    "it's they're we've I'm you'll he'd IT'S THEY'LL",
    'Numbers: 1920x1088, 3.14159, 2026-12-12, 100,000 and 7am.',
    'Punctuation!!! ... ?! (brackets) [square] {curly} <angle> "quotes" \'single\' `back`',
    'Spaces:  two   three    four\ttab\t\tdouble tab, trailing   ',
    'Lines\nnew line\n\nblank line\r\nwindows line\n   indented',
    'antidisestablishmentarianism pneumonoultramicroscopicsilicovolcanoconiosis',
    'Ping An Finance Centre, Shenzhen Bay Bridge, Lianhuashan Park, Futian CBD, Nanshan, Luohu',
    'special tokens in text: <|im_end|> <think> </think> <|endoftext|>',
    'MiXeD CaSe AND ALLCAPS and lowercase',
    'a' * 300,
    ' leading space',
    'emoji-free ASCII only: ~!@#$%^&*()_+-=|\\:;<>,.?/',
    'golden hour, volumetric light, 35mm lens, f/8, ISO 100, HDR, 8k, ultra-detailed',
]
# one prompt longer than 512 tokens: checks that truncation matches
prompts.append(' '.join(f'building{i}' for i in range(400)))

cases = []
for p in prompts:
    text = tok.apply_chat_template([{'role': 'user', 'content': p}], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)
    enc = tok(text, return_tensors=None, padding='max_length', truncation=True, max_length=512)
    cases.append(dict(prompt=p, templated=text, ids=enc['input_ids'], n_real=int(sum(enc['attention_mask']))))
plain = [p for p in prompts if p] + ['Hello world', ' Hello  world ', 'ShenZhen', '\n\n\n', '   ']
plain_cases = [dict(text=p, ids=tok(p, add_special_tokens=False)['input_ids']) for p in plain]
with open(out, 'w', encoding='utf-8', newline='\n') as f:
    json.dump(dict(tokenizer=type(tok).__name__, vocab=len(tok), padding_side=tok.padding_side,
                   truncation_side=tok.truncation_side, prompt_cases=cases, plain_cases=plain_cases), f, indent=0)
print(f'{type(tok).__name__}, {len(tok)} tokens, padding {tok.padding_side}, truncation {tok.truncation_side}; '
      f'{len(cases)} prompt cases, {len(plain_cases)} plain cases')
print('template example:', repr(cases[2]['templated']))
print('n_real of the long prompt:', cases[-1]['n_real'])
