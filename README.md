# FLUX.2 [klein] 4B in Rust and CUDA, from scratch

`stills` runs Black Forest Labs' FLUX.2 [klein] 4B image model on an NVIDIA GPU. The model code is plain Rust and the GPU kernels are hand-written CUDA C. There are no dependencies: `Cargo.toml` lists no crates, nothing uses Python or PyTorch, and the finished program needs no CUDA toolkit. It loads `nvcuda.dll`, which comes with every NVIDIA driver, and gives the driver PTX code that is compiled into the executable.

About 5,700 lines of Rust and 700 lines of CUDA.

It was written to make photo-like stills for a 3D live wallpaper of Shenzhen (a separate project, not in this repo). When the wallpaper's camera rests, the engine repaints the rendered frame into a photo-like picture at the monitor's full resolution, and the picture is laid exactly over the 3D view.

## What is in it

| Part | File | Notes |
|---|---|---|
| Text encoder | `src/qwen3.rs` | Qwen3-4B the way FLUX.2 [klein] uses it: the hidden states after layers 9, 18 and 27 of 36, side by side. Only the layers up to 27 are loaded. |
| Tokenizer | `src/tokenizer.rs` | Qwen2/Qwen3 byte-level BPE, read from `tokenizer.json`. Prompts are limited to ASCII. |
| Image model | `src/flux2.rs` | Flux2Transformer2DModel, ported from diffusers 0.42. 5 double-stream blocks (separate text and image weights) and 20 single-stream blocks. Text and image tokens share one residual stream kept in f32; matrix inputs are bf16. |
| Image decoder and encoder | `src/vae.rs` | AutoencoderKLFlux2. Pictures are stored NHWC in bf16; 3x3 convolutions run as matrix multiplies on the tensor cores. |
| Pipeline | `src/pipeline.rs`, `src/latent.rs` | Timestep schedule, Euler steps, reference pictures for editing, latent packing. The distilled model needs no classifier-free guidance, so each of the 4 steps is one pass of the image model. |
| Weights | `src/weights.rs`, `src/safetensors.rs` | bf16, or 8-bit numbers in blocks of 32 with one scale each (`--q8`, half the memory), expanded to bf16 just before each matrix multiply. |
| GPU access | `src/cuda.rs`, `src/win.rs` | The CUDA driver API, loaded with `LoadLibrary` / `GetProcAddress`. |
| Files | `src/image.rs`, `src/json.rs` | PNG reading and writing with its own deflate decoder, Lanczos resizing, and a strict JSON reader. Every input file is treated as untrusted: sizes and offsets are checked before anything is allocated. |
| Command line | `src/main.rs`, `src/app.rs` | `generate`, the checks and the benchmarks below. |

Each model is loaded only for its own phase and freed afterwards. The most GPU memory used at once is the image model plus its working memory, about 10 GB for a 1920x1080 picture.

### Kernels

`kernels/kernels.cu` uses no CUDA headers; bf16 values are handled as raw 16-bit patterns.

- Matrix multiply on the tensor cores (`mma.sync` m16n8k16 in bf16, `cp.async` loads into shared memory) with fused endings: f32 or bf16 output, bias, gating and residual add. Tiles run in a grouped order, so 8 row tiles share each weight tile through the L2 cache. This matters when a weight matrix is larger than L2.
- Flash attention, with causal masking and grouped key/value heads for the text encoder.
- Layer norm with FLUX's modulation, RMS norm, softmax, q/k norm with rotary embeddings (FLUX's interleaved pairs and Qwen's rotate-half), SwiGLU, group norm with optional SiLU.
- 3x3 convolutions as implicit matrix multiplies, with stride 2, 2x upsampling and residual add fused in where the decoder needs them.

`ptxgen` (`src/bin/ptxgen.rs`) compiles the kernels to PTX with NVRTC. It is only needed after changing `kernels.cu`. The generated `kernels/kernels.ptx` is in the repo, so building the engine needs nothing but Rust.

## Correctness

Every part was compared number by number with the official PyTorch code (diffusers and transformers):

- `stills selftest` checks all 28 kernel configurations against slow, exact CPU versions (f64) on random data. All 28 pass: [docs/selftest.txt](docs/selftest.txt).
- `stills verify-tiny <folder>` runs the Rust models on tiny random-weight copies of the official models and compares each block's output with what the official classes produce. Every reference is computed twice from the same bf16 weights: in bf16 (what the real pipeline does) and in f32 (the exact answer for those weights). The engine passes when it lands about as close to the exact answer as PyTorch's own bf16 run does. It passes for the image model, the text encoder, the image decoder and encoder, the whole 4-step pipeline (text-to-image and editing) and the tokenizer: [docs/verify_tiny.txt](docs/verify_tiny.txt).
  For example, the image model's output is 3.4e-3 away from the exact answer, against 6.1e-3 for PyTorch's bf16 run. With 8-bit weights, the finished test pictures differ from PyTorch's by 0.8 of 255 per pixel on average (at most 6).
- The same check at the real model widths (24 heads of 128, 512 text and 2688 image tokens) catches problems that only show at full size, such as tile edges and large offsets: [docs/verify_medium.txt](docs/verify_medium.txt).
- `stills verify-real` checks everything against the real 4B weights, using references made by `tools/make_real_refs.py`. `stills verify-real-tok` checks the tokenizer against the real vocabulary.

The reference files are large and not in the repo. `tools/make_tiny_refs.py`, `make_tiny_pipeline_ref.py`, `make_tiny_tokenizer.py`, `make_medium_refs.py`, `make_real_refs.py` and `make_real_tok_tests.py` recreate them with PyTorch, diffusers 0.42 and transformers.

## Speed

`stills bench` on an RTX 5070 Ti, at the sizes of a 1920x1088 picture (8672 tokens: 8160 image and 512 text):

| Kernel | Shape | Best run | Median of 6 runs |
|---|---|---|---|
| Matrix multiply, qkv / feed-forward in | 8672 x 9216 x 3072 | 90.9 TFLOPS | 77.2 TFLOPS |
| Matrix multiply, single block in | 8672 x 27648 x 3072 | 91.0 | 77.8 |
| Matrix multiply, single block out | 8672 x 3072 x 12288 | 88.6 | 76.0 |
| Matrix multiply, text encoder MLP | 512 x 19456 x 2560 | 86.4 | 72.0 |
| Flash attention, 24 heads | 8672 tokens | 85.9 | 74.3 |
| 3x3 convolution, 128 to 128 channels | 1920 x 1088 | 85.5 | 73.2 |

The GPU also drives the desktop, so other programs share it and runs vary. Raw outputs: [docs/bench.txt](docs/bench.txt).

In the wallpaper's dusk and night settings, one 1920x1080 picture takes about 17 seconds: about 6 s to load the models, about 7 s for 3 steps of the image model (the first of the 4 is skipped, since the picture starts from the frame) and under 2 s to decode it and put the light back. By day all 4 steps run, which adds about 2 s. `stills bench-model` runs the full-size work with stand-in weights, so speed and memory can be measured without downloading the model.

## Building and running

Needs Windows, an NVIDIA GPU with bf16 tensor cores (RTX 30 series or newer; tested on an RTX 5070 Ti) and stable Rust.

```powershell
cargo build --release
target\release\stills.exe info        # finds the GPU and loads the kernels
target\release\stills.exe selftest
target\release\stills.exe bench
```

The model files (about 16 GB, Apache-2.0) come from Hugging Face. `tools/download_klein.py` downloads a pinned commit of `black-forest-labs/FLUX.2-klein-4B` with only the Python standard library, checks every file's hash, resumes partial files, and pauses while Valorant is running so a game keeps the connection.

```powershell
python -I tools\download_klein.py D:\models\flux2-klein-4b
target\release\stills.exe generate --model D:\models\flux2-klein-4b --prompt "a narrow street in the rain at night, photo" --size 1920x1088 --out street.png
```

Editing a picture, the way the wallpaper does by day:

```powershell
target\release\stills.exe generate --model D:\models\flux2-klein-4b --prompt-file prompts\prompt.txt --ref frame.png --ref-pad --ref-area 2100000 --steps 4 --anchor-noise 0.97 --match-light --min-free-gb 10 --out photo.png
```

`stills` with no arguments lists every command and option (`--prompt-file <file>` can stand in for `--prompt`). Exit codes: 0 done, 1 failed, 2 no usable GPU, 3 not enough GPU memory.

## How the wallpaper uses it

- The wallpaper's own frame is the reference picture (`--ref`). The generation starts from that frame covered in noise instead of pure noise (`--anchor-noise 0.97` keeps 3 % of it by day; `--anchor 1` keeps 5 % at dusk and night). Starting from pure noise, the model now and then changed the city: a glass tower grew into the building behind it, a dark glass tower came out as pale concrete, a lit road appeared across a dark park. Starting from the frame keeps the buildings, roads and layout. This was tested on 13 views, plus 8 random seeds for each view that had gone wrong: the changed buildings stayed right every time, and about 94 % less was added to the dark park.
- The prompts (in `prompts/`, one per kind of light and weather) ask for every building, road, tree, car and person to stay exactly as it is, with nothing added or removed.
- The model shifts the light (a pink dusk turned blue, a night became a bright long exposure), so `--match-light` puts the render's own light back afterwards. An edge-aware filter keeps glow from spilling across the skyline. The colours follow the render's light in full, while the picture keeps its own brightness and shading where it is within about a third of the render's.
- It runs at low priority, only while the wallpaper is live and the GPU is otherwise idle, and stops as soon as a game or a full-screen app starts.

## Layout

```text
src/main.rs          command line, GPU checks
src/app.rs           generate: prompt (+ reference pictures) -> PNG, one model in memory at a time
src/flux2.rs         image model
src/qwen3.rs         text encoder
src/tokenizer.rs     Qwen2/Qwen3 BPE tokenizer
src/vae.rs           image decoder and encoder
src/pipeline.rs      schedule, Euler steps, editing
src/latent.rs        latent packing
src/ops.rs           typed wrappers around the kernels, with shape checks
src/cuda.rs          CUDA driver API
src/weights.rs       bf16 and 8-bit weights on the GPU
src/safetensors.rs   weight file reader
src/image.rs         PNG, resizing, light matching
src/json.rs          JSON reader
src/num.rs           bf16 conversion, random numbers
src/win.rs           LoadLibrary / GetProcAddress
src/selftest.rs      kernel checks and benchmarks
src/verify.rs        checks against the tiny and medium references
src/verify_real.rs   checks against the real model
src/bench_model.rs   full-size speed test with stand-in weights
src/bin/ptxgen.rs    kernels.cu -> kernels.ptx with NVRTC
kernels/             CUDA source and generated PTX
tools/               model download and reference makers (Python)
prompts/             the prompts the wallpaper uses
docs/                logs of the checks and benchmarks
```

## License

Apache-2.0 (see [LICENSE](LICENSE)). The model weights are not included; FLUX.2 [klein] 4B by Black Forest Labs is also Apache-2.0. The model code follows the structure of diffusers and transformers (Apache-2.0).
