"""Builds a small byte-level BPE tokenizer with Hugging Face `tokenizers`, configured exactly like Qwen2/Qwen3's
tokenizer.json (NFC normaliser, Qwen's Split pattern, ByteLevel without prefix space, BPE, the same added tokens),
trains it on a little text, and saves it with test strings, their pre-tokenizer pieces and token ids. The Rust
tokenizer must reproduce the pieces and ids exactly. (The real vocabulary is checked after the model download.)

usage: python -I make_tiny_tokenizer.py <out dir>
"""
import json
import os
import sys

from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
PAT = r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""

tok = Tokenizer(models.BPE(unk_token=None, fuse_unk=False, byte_fallback=False))
tok.normalizer = normalizers.NFC()
tok.pre_tokenizer = pre_tokenizers.Sequence([
    pre_tokenizers.Split(Regex(PAT), behavior='isolated', invert=False),
    pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
])
tok.decoder = decoders.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False)

corpus = [
    "A photograph of Shenzhen at dusk, glass towers reflecting the orange sky, wet streets after rain.",
    "Realistic aerial photo of the Ping An Finance Centre, 599 metres tall, with haze over Futian district.",
    "Apartment balconies with air conditioners, laundry and potted plants; banyan trees line the road.",
    "It's a long exposure: car light trails on Shennan Boulevard, 30-second shutter, f/8, ISO 100.",
    "We'll keep the exact geometry; don't change the buildings. They're real, aren't they? I'm sure.",
    "Numbers like 1,000,000 and 3.14159 and 2026-12-11 appear; so do e-mail@example.com and #hashtags!",
    "Tabs\tand  double  spaces,   triple spaces, line\nbreaks\r\nand CRLF\r\n\r\nparagraphs.",
    "Symbols: ()[]{}<>+-*/=%&|^~`$@!?.,;:\"' and ... ellipses --- dashes ___ underscores.",
    "photorealistic, 4k, sharp focus, natural light, overcast sky, clouds, bridges, sea, mountains",
] * 40
trainer = trainers.BpeTrainer(vocab_size=1500, min_frequency=2, show_progress=False,
                              initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=[])
tok.train_from_iterator(corpus, trainer)
tok.add_special_tokens([AddedToken('<|endoftext|>', special=True, normalized=False),
                        AddedToken('<|im_start|>', special=True, normalized=False),
                        AddedToken('<|im_end|>', special=True, normalized=False)])
tok.add_tokens([AddedToken('<think>', special=False, normalized=False),
                AddedToken('</think>', special=False, normalized=False)])
tok.save(os.path.join(OUT, 'tokenizer.json'))

tests = [
    "Hello world",
    "A photograph of Shenzhen at dusk, glass towers reflecting the orange sky.",
    "it's I'M we'LL they'Re you'VE he'd 'twas rock'n'roll o'clock",
    "   leading spaces and trailing spaces   ",
    "x   y\tz\t\tw  \t q",
    "a\n\nb\r\nc\r\n\r\n  d \n e\n",
    "3.14 and 2026 and 1,000,000 and 007",
    "!!! ??? ... --- ___ ### $$$ (a) [b] {c} <d>",
    " !x !!y ' 's 'S '  ",
    "e-mail@example.com https://example.org/a_b?c=d&e=f",
    "f/8, ISO 100; 30-second shutter: wow!\n",
    "unseenwordsqzx PingAnFinanceCentre zzzzzzzz aaaaaaa",
    "\t\n \r",
    "'",
    " ",
    "end with symbol;",
    "<|im_start|>user\nA wet street at night<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    "<|im_start|>user\nPhotorealistic aerial view of Shenzhen, 4k, sharp<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<|endoftext|><|endoftext|>",
]
cases = []
for t in tests:
    enc = tok.encode(t)
    plain = t.replace('<|im_start|>', '').replace('<|im_end|>', '').replace('<|endoftext|>', '')
    plain = plain.replace('<think>', '').replace('</think>', '')
    pieces = [list(off) for _, off in tok.pre_tokenizer.pre_tokenize_str(plain)]
    cases.append(dict(text=t, ids=enc.ids, plain=plain, pieces=pieces))
with open(os.path.join(OUT, 'tok_tests.json'), 'w', encoding='utf-8', newline='\n') as f:
    json.dump(dict(cases=cases), f, indent=1)
print('vocab', tok.get_vocab_size(), 'tests', len(cases))
