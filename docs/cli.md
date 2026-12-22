# `tela` CLI, Server & Context-Window Reference

This document covers one-line installation, model layout, CLI recipes across every modality, all 10 flow-matching samplers, multi-window long-video scripting, upfront incompatible-flag guards, persistent HTTP server usage, every CLI flag and environment variable, and the `scripts/plots/` benchmark suite.

---

## Quick Install

Prebuilt multi-arch release fatbins (`sm_86` Ampere, `sm_89` Ada, `sm_120` Blackwell) install with one command and run `tela doctor` automatically:

```bash
# Linux (x86_64)
curl -fsSL https://raw.githubusercontent.com/sfumato-ai/tela/main/install.sh | sh
```

```powershell
# Windows (x86_64, PowerShell)
irm https://raw.githubusercontent.com/sfumato-ai/tela/main/install.ps1 | iex
```

Override version or prefix with `TELA_VERSION` (default `latest`) and `TELA_INSTALL_DIR` (default `~/.local` on Linux, `%LOCALAPPDATA%\tela` on Windows). For ARM64 / DGX Spark (`sm_121`) or custom source builds, see [`CONTRIBUTING.md`](../CONTRIBUTING.md).

---

## Model Directory & Weights

`tela` resolves bare model filenames across ordered model roots with zero symlinks:

1. `$TELA_MODELS` (default `~/.tela/models`) is the primary root and the only default write target (`tela refmod` writes here, never into ComfyUI or the HuggingFace cache).
2. `$COMFYUI_MODELS` is an optional read-only fallback. When unset, `tela` auto-discovers `~/ComfyUI/models` (and `%USERPROFILE%\Documents\ComfyUI\models` on Windows). Set `COMFYUI_MODELS` to a `models/` directory, a ComfyUI root (`~/ComfyUI`), or a Windows Portable root (`D:\ComfyUI_windows_portable`), or set `COMFYUI_MODELS=off` to disable fallback.
3. **HuggingFace Hub cache** (`$HF_HUB_CACHE` → `$HF_HOME/hub` → `$XDG_CACHE_HOME/huggingface/hub` → `~/.cache/huggingface/hub`) is a read-only fallback after ComfyUI (`HF_HUB_CACHE=off` or `HF_HOME=off` disables it). Bare filenames resolve in cached ComfyUI-layout and flat snapshots, repo specs (`org/repo[@rev][/subpath]`) resolve directly into cached snapshots, and `hf://` / `https://huggingface.co/...` URLs reuse cached snapshot files with zero download.
4. Passing `--models <dir>` enforces strict single-root isolation with no ComfyUI or HuggingFace cache fallback.
5. Explicit paths (`/abs/file.safetensors`, `./local.safetensors`, `../file.safetensors`, `C:\file.safetensors`) bypass root search and load directly with zero fallback. Bare filenames (`--checkpoint foo.safetensors`, `--lora bar.safetensors`, `--refmod hero`) search the active roots in order and log the winning path and source.
6. **Direct HuggingFace & Civitai URLs:** Any model flag (`--checkpoint`, `--lora`, `--upscaler`, `--video-vae`, `--text-encoder`, `--refmod`, `--controlnet`, `--dial`, etc.) accepts a direct `https://huggingface.co/...`, `hf://<owner>/<repo>[@<rev>]/<path>`, or `https://civitai.com/models/<id>[?modelVersionId=<vid>]` (`civitai.red` and `/api/download/models/<vid>` also work) URL. `tela` downloads it once into `<models>/<folder>/<filename>` (resumable `.part` + atomic rename, SHA256-verified on Civitai) and reuses the local cache on every subsequent run:

```bash
tela render \
  --checkpoint https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --lora hf://sfumato-ai/AnyFlow2-H3-safetensors/anyflow2_h3_ref2va_33b_4step_bf16.safetensors:1.0:fold \
  --lora https://civitai.com/models/2890588:0.7 \
  --prompt "..." -o out.mp4
```

Set `HF_TOKEN` (or `HUGGING_FACE_HUB_TOKEN`) for gated HuggingFace repos, `CIVITAI_TOKEN` for gated Civitai models, and pass `--offline` (or `TELA_OFFLINE=1`) to forbid remote downloads while still resolving already-cached URLs. `tela serve` never triggers outbound downloads on HTTP requests.

```text
~/.tela/models/
├── diffusion_models/
│   ├── minimax_h3_ref2va_pruned_int8_convrot.safetensors          # 21 GB Ref2VA INT8 (default)
│   ├── minimax_h3_fl2va_pruned_int8_convrot.safetensors           # 21 GB FL2VA INT8 (T2V, FL2VA, pi-H3)
│   ├── minimax_h3_image_pruned_int8_convrot.safetensors           # 21 GB MiniMax-H3-Image 16 MP INT8
│   ├── Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors # 21 GB Singularity Ref2VA INT8 (default.txt)
│   ├── viggle_remake_{swap,edit}_pruned_int8_convrot.safetensors  # 21 GB Viggle Remake INT8 (--preset viggle-remake)
│   ├── ideogram_4.6_{int8_convrot,bf16}.safetensors               # 9.0 / 18.0 GB Ideogram 4.6 dev DiT
│   └── minimax-h3-{ref2va,fl2va,image}-int4.safetensors           # optional 11.8 GB INT4/W4A8 DiTs (also viggle-remake-*-int4)
├── text_encoders/
│   ├── qwen3vl_32b_minimax_h3_int8_convrot.safetensors            # 27.14 GB (25.28 GiB) INT8 Qwen3-VL 32B
│   ├── qwen3vl_32b_minimax_h3_int4.safetensors                    # optional 14.73 GB W4A8 Qwen3-VL 32B (all GPUs)
│   ├── qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors               # optional 15.69 GB NVFP4-AWQ Qwen3-VL 32B (Blackwell)
│   └── qwen3vl_8b_{int8_convrot,bf16}.safetensors                 # 8.8 / 16.4 GB Qwen3-VL-8B (Ideogram 4.6 dev)
├── vae/
│   ├── minimax_h3_video_vae_int8_convrot.safetensors              # 2.4B ViT3D Video VAE (F16/F32 encoder + INT8 decoder)
│   ├── minimax_h3_video_vae_fp16.safetensors                      # optional 5.2 GB FP16 Video VAE
│   ├── ostris_h3_image_vae_fp16.safetensors                       # 1.11 GB 2D Image VAE (preferred for stills; fallback: minimax_h3_image_vae_fp16)
│   ├── minimax_h3_audio_vae_fp32.safetensors                      # BigVGAN Audio VAE
│   ├── flux2-vae.safetensors                                      # 321 MB Flux.2 32-ch VAE (Ideogram 4.6 dev)
│   └── {relayvsr_flash_vae_x2_fp32,seedvr2_ema_vae_fp16}.safetensors # Upscaler VAEs
├── vae_approx/
│   └── taeh3_decoder_int8.safetensors                             # 9.9 MB live HUD preview TAE (auto-downloaded)
├── upscale_models/
│   └── {relayvsr_x2_lightx2v_int8_convrot,seedvr2_3b_int8_convrot,seedvr2_7b_sharp_fp16}.safetensors
├── latent_upscale_models/
│   └── minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors     # Latent upscaler / TaoMate-RefVSR checkpoints
├── model_patches/
│   └── minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors # H3 Fun ControlNet-Union v2
├── dials/
│   └── <name>.safetensors                                         # Steering vectors (`--dial`; also searches loras/dials/)
├── refmods/
│   └── <name>.safetensors                                         # Pre-encoded RefMod latents (`tela refmod`)
├── plato_keys/
│   └── <key>.safetensors                                          # Optional Plato Key linear projections (`--plato-key`)
└── loras/
    ├── anyflow2_h3_{ref2va,t2va}_33b_4step_bf16.safetensors       # Apache-2.0 4-step AnyFlow 2.0 basis LoRAs
    ├── pika_h3_flex_ref2va_v1_bf16.safetensors                    # 6-step Ref2VA LoRA
    ├── minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors
    ├── pi_h3_1_5_{2,4}step_dwd_adapter_int8_convrot.safetensors   # Stanford pi-H3 1.5 DWD adapters (also searched in diffusion_models/)
    ├── pi_h3_1_5_4step_adapter/diffusion_pytorch_model.safetensors
    └── codecopsd_minimax_h3_ref2va.safetensors                    # CodecOPSD reference-row LoRA (`--ref-tokens codec`)
```

`minimax_h3_video_vae_fp16.safetensors` is optional (5.2 GB) and enables native FP16 decoding via `--quant vae-video-dec=fp16`. `minimax_h3_video_vae_int8_convrot.safetensors` already bundles full F16/F32 encoder weights alongside the default INT8 decoder, so `tela` uses it automatically whenever the FP16 file is absent. Pure text-to-video with `--dwd-adapter` requires no Video VAE file at all.

Unpruned Comfy-Org H3 checkpoints (`minimax_h3_{fl2va,ref2va}_{bf16,int8_convrot}.safetensors`) also load directly: `tela` projects their AdaLN layers to rank-8 on the fly at load time with zero extra runtime VRAM or latency (`--controlnet` and AdaLN-targeting LoRAs still require a pruned checkpoint or `tela quantize`).

Download the default **INT8** stack, 2D Image VAE, and optional adapters or 4-bit weights with `huggingface-cli`:

```bash
export TELA_MODELS="${TELA_MODELS:-$HOME/.tela/models}"
mkdir -p "$TELA_MODELS"/{diffusion_models,text_encoders,vae,loras,refmods,model_patches,upscale_models,latent_upscale_models,dials,plato_keys}

# 1. Default INT8 stack: Qwen3-VL 32B INT8, Video VAE (INT8 convrot includes full encoder),
#    BigVGAN Audio VAE, Ref2VA & FL2VA INT8 DiTs, and LightX2V 8-step LoRA
huggingface-cli download Comfy-Org/MiniMax-H3 \
  text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors \
  vae/minimax_h3_video_vae_int8_convrot.safetensors \
  vae/minimax_h3_audio_vae_fp32.safetensors \
  diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  loras/minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors \
  --local-dir "$TELA_MODELS"

# 2. Native 16.82 MP H3-Image INT8 DiT + 2D Image VAE (Ostris recommended, auto-preferred for stills)
huggingface-cli download Comfy-Org/MiniMax-H3-Image \
  diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors \
  --local-dir "$TELA_MODELS"
huggingface-cli download ostris/ostris_h3_image_vae \
  ostris_h3_image_vae_fp16.safetensors --local-dir "$TELA_MODELS/vae"

# 3. Optional low-VRAM 4-bit weights (universal INT4/W4A8 or Blackwell-only NVFP4)
huggingface-cli download sfumato-ai/MiniMax-H3-INT4 \
  text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors \
  dit/minimax-h3-ref2va-int4.safetensors \
  dit/minimax-h3-fl2va-int4.safetensors \
  dit/minimax-h3-image-int4.safetensors --local-dir /tmp/h3-dl
mv /tmp/h3-dl/text_encoders/* "$TELA_MODELS/text_encoders/"
mv /tmp/h3-dl/dit/minimax-h3-*.safetensors "$TELA_MODELS/diffusion_models/"

# 3b. Optional Blackwell-only (sm_120/sm_121) 12.83 GB NVFP4 DiTs + 15.69 GB NVFP4-AWQ text encoder
huggingface-cli download sfumato-ai/MiniMax-H3-NVFP4 \
  dit/minimax-h3-ref2va-nvfp4.safetensors \
  dit/minimax-h3-fl2va-nvfp4.safetensors \
  dit/minimax-h3-image-nvfp4.safetensors --local-dir /tmp/h3-nvfp4
mv /tmp/h3-nvfp4/dit/minimax-h3-*.safetensors "$TELA_MODELS/diffusion_models/"
huggingface-cli download Comfy-Org/MiniMax-H3 \
  text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors --local-dir "$TELA_MODELS"

# 4. Optional adapters & model families: pi-H3 1.5, AnyFlow 2.0, CodecOPSD, Viggle Remake, Ideogram 4.6 dev
huggingface-cli download Lakonik/pi-H3 \
  pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors \
  pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors \
  pi_h3_1_5_4step_adapter/diffusion_pytorch_model.safetensors --local-dir "$TELA_MODELS/loras"
huggingface-cli download sfumato-ai/AnyFlow2-H3-safetensors \
  anyflow2_h3_ref2va_33b_4step_bf16.safetensors \
  anyflow2_h3_t2va_33b_4step_bf16.safetensors --local-dir "$TELA_MODELS/loras"
huggingface-cli download HikariDawn/CodecOPSD-H3-Ref2VA \
  codecopsd_minimax_h3_ref2va.safetensors --local-dir "$TELA_MODELS/loras"
huggingface-cli download Viggle/Viggle-Remake \
  int8/viggle_remake_swap_pruned_int8_convrot.safetensors \
  int8/viggle_remake_edit_pruned_int8_convrot.safetensors --local-dir /tmp/viggle-dl
mv /tmp/viggle-dl/int8/viggle_remake_*.safetensors "$TELA_MODELS/diffusion_models/"
# Ideogram 4.6 dev (gated HF repo: accept license & run `huggingface-cli login`; qwen2-tokenizer ships bundled)
huggingface-cli download ideogram-ai/Ideogram-4.6-dev-Comfy \
  diffusion_models/ideogram_4.6_int8_convrot.safetensors \
  text_encoders/qwen3vl_8b_int8_convrot.safetensors \
  vae/flux2-vae.safetensors --local-dir "$TELA_MODELS"

# 5. Verify GPU, residency plan, models, cache, and ffmpeg
tela doctor
```

### One-command fetch (`tela pull`)

`presets/recipes.json` pins each weight file to its upstream Hugging Face repo, the `dest` under the models root, the LFS sha256, and the byte count, so `tela` can fetch and verify a stack without `huggingface-cli`:

```bash
tela pull --list                                            # recipes, components, formats, sizes, dests, licenses
tela pull ref2va --yes                                      # DiT + Qwen3-VL 32B + Video VAE + Audio VAE (51.53 GB)
tela pull ref2va --quant dit=w4a8 --quant text=w4a8 --yes   # 4-bit variants, smaller VRAM/RAM footprint
tela pull ref2va --gpu auto --yes                           # the same recipe, weights chosen from the local GPU class
tela pull ref2va --offline                                  # verify installed files against sha256, no network
```

A download lands at `<dest>.part` and only becomes `<dest>` once the sha256 and the byte count both match (atomic rename); a mismatch removes the partial file and prints expected vs. actual. Recipe variant names match the values `render --quant` accepts, so `text=w4a8` fetches the pre-quantized 14.73 GB encoder that `render --quant text=w4a8` loads, with no on-the-fly repack. `--models <dir>` overrides the write root (default `$TELA_MODELS`, else `~/.tela/models`) and `dest` can never escape it; `--yes` skips the confirmation prompt and is required when stdin is not a TTY. `HF_ENDPOINT` (for example `https://hf-mirror.com`) and `HF_TOKEN` cover mirrors and gated repos; `TELA_RECIPES` points at a different recipes file. `ref2va` ships today; the `huggingface-cli` commands above stay the complete manual list.

A component may carry an optional `auto` map from architecture class (`turing`, `ampere`, `ada`, `blackwell`) to a format. `--gpu auto` reads the local card's compute capability and picks the class (`sm_75` turing, `sm_86` ampere, `sm_89` ada, `sm_120`/`sm_121` blackwell), so the download already matches the card that will run it; `ref2va` takes the DiT and text encoder as `w4a8` on Ampere/Ada. Nothing changes without the flag: `pull` alone keeps the recipe `default`, `--gpu off` is that same default spelled out, `--gpu sm_<n>` pins a class when fetching for another box, and an explicit `--quant` always wins over the pack. Unsupported or unmapped classes (`sm_80`, Hopper `sm_90`, or any capability without a mapped class) fall back to the default, and a recipe without an `auto` map behaves exactly as before.

---

## Prompting MiniMax-H3

Short one-sentence prompts on `Ref2VA` frequently collapse into copying `<Video 1>` unchanged, especially at `cfg=1.0` with distilled 6-step LoRAs or multi-reference swaps. `Ref2VA` expects the six-section structured format (`subject_definitions`, `summary`, `retention_analysis`, `detailed_description`, `overall_soundscape`, `non_diegetic_music`) with spoken/sung lines wrapped in `<d>[Language] ...</d>` paired with `(S1)`.

- Full prompting rules, reference indexing, and copy-paste templates: [`skills/tela/models/minimax-h3.md`](../skills/tela/models/minimax-h3.md)
- Verbatim canonical test scenes & prompts: [`docs/calibration/canonical_scenes.md`](calibration/canonical_scenes.md)
- Upstream guides: [Ref2VA](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md) · [Base T2VA/FL2VA](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md) · [MiniMax Skill](https://github.com/MiniMax-AI/MiniMax-H3/blob/main/skills/h3-prompt-writing/SKILL.md)

Save structured prompts to a plain text file and pass `--prompt @prompt.txt`:

```bash
tela render \
  --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --ref face.png:0.92mp --size 736x1024 --frames 124 --audio generate --seed 42 \
  --prompt @prompt.txt -o out.mp4
```

---

## CLI Recipes

Omit `-o` to auto-save into `$TELA_OUTPUT_DIR` (`~/tela-output/`) using `%date:yyyy-MM-dd%_%counter%_%guide%_%prompt%_s%seed%` (never overwrites — explicit `-o name.png` auto-bumps to `name_00001.png` unless `TELA_OVERWRITE=1`). `.mp4` encodes with `libx264` (`--crf 16`, `yuv420p`) by default; use `--video-codec h264_nvenc --video-preset p4` for GPU encoding (`47.23 dB` PSNR vs `libx264`). `--seed` defaults to random (`0`, `-1`, or `random`); pass a positive integer (`>= 1`) for deterministic renders.

```bash
# 1. Ref2VA Character Swap (INT8 default, forced guide audio)
tela render \
  --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --ref sheet.png:0.92mp --ref guide.mp4 --audio forced --seed 1489 \
  --prompt @swap_prompt.txt -o swap.mp4

# 2. Multi-Ref Video (<Picture 1..N>, <Video 1..K>, or <Audio 1..N> discrete voice refs)
#    N >= 2 videos or standalone audios auto-switch to --audio generate.
tela render \
  --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --ref speaker1.png:0.92mp --ref speaker2.png:0.92mp --ref voice1.wav --ref voice2.wav \
  --size 736x1024 --frames 107 --seed 1489 \
  --prompt @two_speakers_prompt.txt -o two_speakers.mp4

# 3. Text-to-Video + First/Last-Frame Keyframes (FL2VA + LightX2V 8-step; omit --last-frame for I2V, same file for loop)
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 --spark on \
  --lora minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors:1.0:fold \
  --sampler euler --cfg 1.0 --shift 6/3 \
  --knots 1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0 \
  --first-frame start.png --last-frame end.png --frames 124 --audio generate --seed 42 \
  --prompt "Smooth handheld camera move between the opening and closing keyframes." \
  -o fl2va_transition.mp4

# 4. 25-Step Base FL2VA T2V + Spark + TeaCache (or --step-cache liteca on 10+ step ODE schedules)
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 \
  --spark on --spark-topk 0.15 --spark-warmup 0.12 \
  --step-cache tea --step-cache-thresh 0.30 \
  --lora none --sampler euler --cfg 1.0 --steps 25 --shift 6/3 \
  --size 736x1312 --frames 362 --audio generate --seed 2026 \
  --prompt @speech_15s_prompt.txt -o t2v_15s_fast.mp4

# 5. Native 16.82 MP Stills (MiniMax-H3-Image: auto 6-step PDD, euler, cfg=1.0, 16 MP, Ostris VAE)
tela render \
  --checkpoint minimax_h3_image_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --lora none --image-vae auto \
  --ref face.png:640x768 --size 3552x4736 --seed 42 \
  --prompt "Candid 35mm direct-flash portrait of the woman from <Picture 1> in Milan." \
  -o portrait_16mp.png

# 5b. Spectral Tracing 28-step Euler Still (coarse-to-fine DCT diffusion; use --spectral speed with dense refs)
tela render --sampler euler --steps 28 --size 1536x2048 --frames 1 --spectral on \
  --prompt "A portrait in soft window light, 35mm documentary lens." -o spectral_still.png

# 6a. Stanford pi-H3 1.5 DWD (decoder-free, 0 Video VAE; pass standalone adapter via --lora for Video VAE mode)
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --sampler piflow --steps 4 --shift 12/3 --spark on --lora none \
  --dwd-adapter pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors \
  --width 1280 --height 736 --frames 73 --cfg 1.0 --audio generate --seed 3003 \
  --prompt "Golden-hour Amalfi Coast villas above turquoise Mediterranean swells, ocean surf audio" -o amalfi_dwd.mp4

# 6b. FastH3 Omni (auto-detects 32-bin PDD video+audio heads) & AnyFlow 2.0 4-Step Basis
tela render --preset anyflow2-ref2va --quant dit=int8 --quant text=int8 \
  --ref face.png --size 736x1312 --frames 107 --audio generate --seed 42 \
  --prompt @prompt.txt -o anyflow2_4step.mp4

# 7. 3-6 GB VRAM Streaming & Multi-Window Context Windows (:w<spec> scopes refs to 0-based windows)
tela render --vram-budget 6gb \
  --window-frames 124 --window-overlap 22 --window-blend warmup:4:5 --window-rope local \
  --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --ref sheet.png:0.92mp --ref intro_clip.mp4:0.23mp:w0 --frames 209 --audio generate \
  --prompt "Beat 0 matching <Video 1> || Beat 1 continuation of <Picture 1>" -o long_scoped.mp4

# 8. Seamless Multi-Frame Video+Audio Continuation (--extend; omitted --size inherits clip geometry)
#    Use .safetensors segments with --decode=off + `tela decode` for lossless latent chaining (zero VAE round-trip).
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 --spark on \
  --lora minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors:1.0:fold \
  --sampler euler --cfg 1.0 --shift 6/3 \
  --knots 1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0 \
  --extend seg1.safetensors:39 --frames 90 --audio generate --seed 43 --decode=off \
  --prompt "She turns toward the window as rain clears and footsteps fade down the corridor." \
  -o seg2.safetensors

tela decode seg1.safetensors seg2.safetensors -o continued.mp4

# 9. Viggle Remake Swap & Edit (--pins locks keyframes; use --pins none,0 to leave sheet.png unpinned)
tela render --preset viggle-remake \
  --checkpoint viggle_remake_swap_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 \
  --ref source.mp4 --ref sheet.png --ref frame0.png --pins none,0 --frames 107 --seed 42 \
  --prompt @prompt_partial_pin.txt -o remake_partial_pin.mp4

tela render --preset viggle-remake \
  --checkpoint viggle_remake_edit_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 \
  --knots 1.0,0.983607,0.96,0.923077,0.857143,0.705882,0.0 \
  --ref edit_source.mp4 --ref edit_ref1.png --ref edit_ref2.png --pins 12,190 --frames 226 --seed 42 \
  --prompt @prompt_edit.txt -o remake_edit.mp4

# 10a. Pixel Upscaling: RelayVSR & SeedVR2 (standalone -i or chained onto any render; see --upscaler in Core Flags)
tela render -i clip.mp4 --upscaler relayvsr -o clip_relay_2x.mp4
tela render -i clip.mp4 --upscaler seedvr2-7b -o clip_7b_int8_2x.mp4
tela render -i clip.mp4 --upscaler seedvr2-7b:quant=bf16 -o clip_7b_bf16_2x.mp4

# 10b. Latent Upscaler (split :6+2, refine :denoise=, same-size none:denoise=, or TaoMate-RefVSR auto-detect)
tela render --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --spark on --spark-warmup 0 \
  --size 960x544 --frames 362 --steps 8 --audio generate --seed 777 \
  --latent-upscaler minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors:6+2:size=1920x1088 \
  --prompt @prompt.txt -o out_1920x1088.mp4

tela render --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --lora adapter.safetensors:1.0 \
  --latent-upscaler upsampler.safetensors:x2 --spark on \
  --canvas clip.mp4 --ref face.png --prompt @prompt.txt -o clip_refvsr_2k.mp4

# 11. Reusable RefMod & Multi-Shot Storyboard (--shots)
tela refmod --ref face.png:1mp --concept character --retention fully_preserved \
  --description "Young woman with dark brown hair" -o dama
tela render --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --spark on --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --refmod dama --size 736x1024 --audio generate --seed 42 --shots @storyboard.json -o story.mp4

# 12. Localized Inpainting, FaceFix & Lossless Video-to-Audio Dubbing (--dub)
tela render --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --spark on --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --canvas base_swap.mp4 --mask face_mask_bw.mp4:feather=12 --facefix \
  --denoise 0.65 --refmod dama --audio base_swap.mp4 --seed 42 \
  --prompt "Sharp natural eyes, lips, and skin texture matching her exact likeness." -o facefix.mp4

tela render --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --spark on --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --dub silent_clip.mp4 --seed 42 \
  --prompt "Steady rain on cobblestones, distant traffic hum, soft leather footsteps." -o dubbed.mp4

# 13. Two-Pass Latent Handoff (zero VAE round-trip; or --stop-after-step k -> --resume-step k)
tela render --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --spark on --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --ref face.png:0.5mp --size 960x544 --frames 209 --audio generate --steps 8 --seed 42 \
  --prompt @swap_prompt.txt -o pass1.safetensors
tela render --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --spark on --lora none \
  --canvas pass1.safetensors --denoise 0.35 --sampler euler --steps 4 --seed 43 \
  --audio generate -o pass2.mp4

# 14. Composable Guidance (--guidance) & Skip-Layer Guidance (--slg) on Base H3 (--cfg > 1.0 requires --prompt-neg)
tela render --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --spark on --lora none \
  --sampler euler --steps 25 --shift 6/3 --cfg 4.5 \
  --guidance zero-star,tcfg,norm=1.0 --slg 7,8,9:scale=2.5:range=0.1..0.5 \
  --size 1280x704 --frames 73 --audio generate --seed 42 \
  --prompt @t2v_prompt.txt --prompt-neg "blurry, deformed, low quality, jitter, artifacts" -o t2v_guided.mp4

# 15. Optional Low-VRAM 4-Bit (W4A8 universal or Blackwell NVFP4; requires :branch LoRAs)
tela render --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-video-dec=int8 \
  --spark on --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref sheet.png:0.92mp --ref guide.mp4 --audio forced --seed 1489 --prompt @swap_prompt.txt -o swap_w4a8.mp4

# 16. Ideogram 4.6 dev (9.3B DiT, Qwen3-VL-8B, Flux.2 VAE, 12-step CFG-free Euler, --snapback)
tela render --checkpoint ideogram_4.6_int8_convrot.safetensors --steps 12 --seed 42 \
  --prompt 'Minimalist Swiss typographic poster reading "MILANO DESIGN WEEK" in bold black grotesque.' -o ideogram_t2i.png
tela render --checkpoint ideogram_4.6_int8_convrot.safetensors \
  --ref photo.png --snapback on --steps 12 --seed 42 \
  --prompt "Change her denim jacket to a tailored charcoal wool blazer, keeping face, hair, and background unchanged." \
  -o ideogram_edit.png
tela render --checkpoint ideogram_4.6_int8_convrot.safetensors \
  --ref subject.png --ref outfit.png --ref courtyard.png --size 1024x1280 --snapback off --steps 12 --seed 42 \
  --prompt "Woman from the first image wearing the outfit from the second image inside the courtyard from the third image." \
  -o ideogram_3ref.png
```

---

## RefMod, Storyboards, Inpainting & ControlNet

### Reusable Latent Modules (`tela refmod` & `--refmod`)

`tela refmod` pre-encodes one or more `--ref` images, videos, or audio files through the Video or Audio VAE into a portable `.safetensors` latent file (`v4` for a single item, `v5` bundle for up to 256 items). Passing a bare name to `-o` saves under `$TELA_MODELS/refmods/<name>.safetensors`; passing `--refmod <name>` resolves the same directory automatically.

- **Build flags (`tela refmod`):** `--ref <path>[:<size>|:match|:max]` (repeatable; `:match`/`:max` are image-only), `-o <name|path>`, `--name <label>`, `--concept <type>` (`--concept-type`), `--description <text>`, `--mask <path>`, `--retention <0..1|fully_preserved|partially_preserved|attribute_transfer|weak_reference>`, `--max-seconds <float>` (default `30.0` for audio), `--frames <N>` (video cap), `--dtype <f32|f16|bf16>` (default `f32`), `--size <WxH|Xmp>`, `--models <dir>`, `--device <n>`.
- **Render syntax (`--refmod`):** Repeatable `--refmod <name|path>[:strength[:copies]]`, where `strength` is in `[0, 1]` (default `1.0`) and `copies` is in `1..10` (default `1`). Pass `--refmod none` or `off` to clear. Visual RefMods also satisfy `--preset viggle-remake`'s reference requirement.

### Multi-Shot Storyboards (`--shots @storyboard.json`)

`--shots` accepts a JSON array (or `{"shots": [...]}` up to `64` shots, `k_max_shots = 64`) and renders each shot sequentially on one warm engine instance, concatenating all shots into `-o`.

| Field | Required | Meaning |
|---|---|---|
| `prompt` | yes | Positive prompt text for this shot |
| `prompt_neg` | no | Per-shot negative prompt override |
| `frames` / `seconds` | no | Per-shot length (`seconds` snaps to `17k + 5` at 24 fps) |
| `seed`, `cfg` | no | Per-shot RNG seed (`-1`/`0`/`random` for random; defaults to `base_seed + i`) and CFG scale |
| `refmod` | no | String or array overriding CLI `--refmod` (`"none"`/`"off"` clears) |
| `ref` | no | String or array of per-shot image (`<Picture 1..N>`), video (`<Video 1..K>`), or audio (`<Audio 1..N>`) references |
| `first_frame`, `last_frame` | no | Keyframe paths (`"prev"`/`"chain"` chains from the previous shot's last frame; `"none"`/`"off"` disables) |
| `chain` (`continue`) | no | Boolean; defaults to `true` after shot 1 whenever `first_frame` is unset |

### Localized Inpainting & FaceFix (`--canvas`, `--mask`, `--denoise`, `--diff-diffusion`, `--facefix`)

Pass `--canvas <image|video|latents.safetensors>` to edit an existing still or video in latent space while locking untouched tokens at clean anchor `0.999`. Pass `--audio <canvas.mp4>` on video edits to preserve the original audio track cleanly.

- **`--mask` contract:** Black-and-white or grayscale PNG/MP4 read via RGB luminance (`0.299 R + 0.587 G + 0.114 B`, ignores alpha): white (`255`) edits, black (`0`) locks untouched (`> 41–43 dB` PSNR on H.264 video, pixel-exact outside feather on stills), gray (`1..254`) blends softly and activates `--diff-diffusion auto`. Modifiers apply in fixed order `:invert` (`:inv`) → `:grow=<px>` → `:feather=<px>`.
- **`--denoise <0..1>`:** Denoising strength (default `1.0`). Values `0.55–0.75` preserve more underlying canvas structure.
- **`--facefix`:** Crops the union bounding box of active mask pixels across frames with padding, renders at high detail (`--size` or floored to `0.26 MP`, `3–7×` faster DiT), and feathers back onto `--canvas`.
- **Latent canvas (`--canvas <latents>.safetensors`):** Skips Video VAE encode; the file's geometry and frame count are authoritative. Produced by `--decode=off -o pass1.safetensors` (or `--stop-after-step <k> -o pass1.safetensors`, which also stores `audio_state` for `--resume-step <k>`). Constraints: same model family, no `--mask`/`--facefix`/`--megapixels`, and any explicit `--size`/`--frames` must match the latent exactly.

### Structure Control (`--controlnet`, `--control`)

```bash
tela render --ref dancer.png:640x1120 --ref stage.png:640x1120 --size 640x1120 --frames 124 --steps 20 --sampler euler \
  --controlnet minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors:1.5:0:0.75 \
  --control depth.mp4 --prompt @prompt.txt -o out.mp4
```

- **`--controlnet <file>[:strength[:start[:end]]]`** (defaults `1.0:0.0:1.0`, `off`/`none` clears): bare names resolve in `model_patches/`; `tela serve` accepts `"controlnet": "<name>[:strength[:start[:end]]]"`. On H3, auto-detects v2 (10 blocks) and v1 (5 blocks); requires pruned `adaln_basis` checkpoints in INT8 or BF16. Control blocks run dense attention (`~4.3 GB` VRAM for INT8 v2) on steps where `shift(1 - end) <= sigma_s <= shift(1 - start)`.
- **`--control <image|video>`:** Center-cropped (`fit_cover`) to render size, last-frame-clamped if shorter than `--frames`.
- **Rejected upfront on H3:** image-only H3 checkpoints, context windowing, `--step-cache`/`--reuse`/`--ref-cache`/`--ref-tokens pcrg`, CodecOPSD `:ref` LoRA, `--canvas`/`--mask`/`--facefix`, `--capture-hessians`, `--latent-upscaler` two-stage modes, and DiT formats other than INT8/BF16.

### Reproducible Metadata (`--metadata` & `--from`)

By default (`--metadata embed`), `tela render` embeds the resolved `RenderSpec` JSON inside the output (`.png` `tEXt` chunk `tela`, `.mp4`/`.jpg`/`.webp` container `comment` tag, `.safetensors` `__metadata__["tela"]`). Pass `--metadata sidecar` for `<out>.json` or `--metadata none` for clean uploads.

```bash
tela render --checkpoint minimax_h3_image_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --lora none --image-vae auto \
  --ref face.png:640x768 --size 1280x1728 --frames 1 --seed 101 \
  --prompt @portrait.txt -o hero.png

tela render --from hero.png -o replay.png
tela render --from hero.png --prompt "Same framing at golden hour" --size 1024x1344 --seed 99 -o remix.png
```

`--from` clears the saved output path (never overwrites the source unless `-o` points to it), lets explicit CLI flags override loaded fields, and fails loudly if the target file has no `tela` metadata.

---

## Long Videos & Context Windows

- **Single-pass by default:** `tela` runs single-pass whenever the DiT and attention arena fit inside VRAM; auto-windowing activates only if single-pass would overflow VRAM. Pass `--window-frames N` to force constant-VRAM windows.
- **Forced windows collapse on short clips:** A requested window snaps to a `5k+2` latent span (`snap_window_tokens()`), and `plan_windows()` stays single-pass whenever that window covers the clip (so window-incompatible flags fail only once the clip actually splits into `>= 2` windows).
- **Overlap blend modes (`--window-blend`):**
  - `auto` *(default)*: `pin` for unguided T2V/I2V, `average` for guided `--ref <video>` swaps.
  - `warmup[:steps[:carry]]`: runs `steps` sequential warm-up steps carrying `carry` frames on GPU, then finishes with MultiDiffusion averaging (`−52%` lower seam jumps vs `average`, 0 extra DiT passes, supports multi-speaker audio refs). The sequential count clamps to `--steps` (with `--steps 4`, use `warmup:2:5` or bare `warmup` to keep a blended tail).
  - `pin[:carry]`: freezes carried overlap frames (`mask = 0`) sequentially with a 75 ms linear audio seam crossfade. Supports all 10 samplers, including multistep history solvers. Pair with `--prefix-noise-aug <0..0.5>` (e.g. `0.05`–`0.10`) to apply asymmetric flow-matching noise augmentation to pinned video prefix frames (clamped to `min(aug, sigma)` and matching DiT AdaLN timesteps while leaving `--ref` images and output clean-pinning untouched).
  - `average`: joint MultiDiffusion pyramid averaging across overlaps (0-history samplers only).
- **Few-step windowed runs (`--steps <= 4`):** Pass `--spark-reblock-reuse off` (~`+1%` DiT time) so sparse block ordering recomputes cleanly across windows without losing subject continuity.
- **Per-window prompts & `:w<spec>` scoping:** Split beats with ` || ` (multi-line safe) or ` | ` (single-paragraph); extra windows repeat the last beat. Append `:w0`, `:w0-2`, or `:w0,2` (combinable with `:size`/`:match`/`:max` in either order) to scope image/video refs (and embedded audio) to listed 0-based windows while keeping `<Picture K>`/`<Video K>`/`<Audio K>` indices stable.

```bash
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors --quant dit=int8 --quant text=int8 --lora none \
  --sampler euler --cfg 1.0 --shift 6/3 --size 576x1024 --frames 141 --audio generate --seed 42 \
  --window-frames 90 --window-overlap 22 --window-blend pin \
  --prompt "Handheld iPhone selfie in a sunlit room, woman speaking warmly: <d>[English] Today we finally closed our first deal.</d> || Handheld iPhone selfie in the same sunlit room, woman smiling excitedly: <d>[English] Two thousand dollars a month, all from cold outreach.</d>" \
  -o talking_2win.mp4
```

---

## Flow-Matching Samplers (`--sampler`)

`tela` ships 10 Flow-Matching samplers unified in one CUDA step kernel with 1-slot noise staging (`0` extra VRAM for stochastic solvers):

| Sampler | History Slots | NFE / Step | Stochastic | Single-Pass & `pin` | Blended Windowing (`average` / `warmup`) | Typical Use |
|---|---:|---:|:---:|:---:|:---:|---|
| `lcm` *(default)* | `0` | `1` | yes | yes | yes | 6-step distilled Pika Ref2VA LoRA |
| `euler` | `0` | `1` | no | yes | yes | 25-step base H3, AnyFlow 2.0, LightX2V, Viggle Remake, H3-Image, FastH3 Omni, Ideogram 4.6 |
| `piflow` | `0` | `1` | no | yes | yes | Stanford `pi-H3 1.5` 2/4/8-step DWD & Video VAE (`--shift 12/3`) |
| `res_2s` | `0` | `2` *(1 on `sigma=0`)* | no | yes | yes | RES4LYF 2-stage exponential RK (`c2=0.5`); auto-bypasses `--step-cache tea/taylor` |
| `euler_ancestral` | `0` | `1` | yes | yes | yes | Stochastic ancestral Euler; full blended windowing support |
| `res_multistep` | `1` | `1` | no | yes | no | Second-order exponential integrator |
| `dpmpp_2m` | `1` | `1` | no | yes | no | Deterministic second-order multistep ODE solver |
| `dpmpp_2m_sde` | `1` | `1` | yes | yes | no | Second-order multistep SDE solver |
| `er_sde` | `2` | `1` | yes | yes | no | Extended Reverse-Time SDE solver |
| `dpmpp_3m_sde` | `2` | `1` | yes | yes | no | Third-order multistep SDE solver |

### Official Turbo / Distiller Knots

| Model / Distiller | Steps | Sampler | CFG | `--knots` / Schedule |
|---|---:|---|---:|---|
| **AnyFlow 2.0 Ref2VA** (`--preset anyflow2-ref2va`) | `4` | `euler` | `1.0` | `1.0,0.968944,0.905660,0.705882,0.0` (auto; `--steps 6`/`8` supported) |
| **AnyFlow 2.0 T2VA** (`--preset anyflow2-t2va`) | `4` | `euler` | `1.0` | `1.0,0.967742,0.900000,0.666667,0.0` (auto; `--steps 6`/`8` supported) |
| **Pika H3 Flex** (`Ref2VA` default) | `6` | `lcm` | `1.0` | `1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0` |
| **FastH3 Omni** (32-bin PDD) | `8` | `euler` | `1.0` | auto from checkpoint (`pdd_sigmas`) |
| **pi-H3 1.5** (DWD / Video VAE) | `4` | `piflow` | `1.0` | auto from `--steps 4` (`--shift 12/3`) |
| **Viggle Remake** (`--preset viggle-remake`) | `6` | `euler` | `1.0` | `1.0,0.990476,0.965243,0.923077,0.8,0.631579,0.0` |
| **Base MiniMax-H3** (undistilled) | `25–32` | `euler` | `4.5–5.0` | auto from `--steps` (`--shift 6/3` video, `3/3` stills; `--cfg > 1.0` requires `--prompt-neg`) |

---

## Swapping Weights, Precision & LoRAs

> **Warning (`default.txt` + `--lora`):** Omitting both `--checkpoint` and `--preset` auto-loads `presets/default.txt` (Singularity + Pika 6-step LoRA + Pika knots + `spark=on`). Passing `--lora pika_h3_flex_ref2va_v1_bf16.safetensors:...` overrides `default.txt`'s Pika entry cleanly, and duplicate `--lora` entries resolving to the same file are deduplicated (last wins) with a warning — **but passing a different turbo LoRA without `--checkpoint`, `--preset`, or `--lora none` first stacks two turbo LoRAs onto Pika's knots.**

| Goal | Exact Flags | Notes |
|---|---|---|
| **Default Ref2VA / FL2VA / H3-Image · INT8** | `--checkpoint <ckpt_int8_convrot.safetensors> --quant dit=int8 --quant text=int8` | 21.0 GB full-fidelity default; pair with `:fold` LoRAs (`0 ms` runtime cost) |
| **Optional Low-VRAM · W4A8** | `--checkpoint minimax-h3-{ref2va,fl2va,image}-int4.safetensors --quant dit=w4a8` | 11.8 GB universal (`sm_86`/`sm_89`/`sm_120`/`sm_121`); also `viggle-remake-{swap,edit}-int4.safetensors`; use `:branch` LoRAs |
| **Optional Blackwell · NVFP4** | `--checkpoint minimax-h3-{ref2va,fl2va,image}-nvfp4.safetensors` | 12.83 GB `sm_120`/`sm_121` only; auto-selects `dit=nvfp4` (add `--quant attn=fp4` for max speed or `dit=nvfp4a8` for higher fidelity); use `:branch` LoRAs |
| **LyCORIS LoKr** | `--lora adapter.safetensors:1.0:branch` | Direct 2D `lokr_w1`/`lokr_w2` factors in `:branch` (including INT4) or `:fold` (INT8/BF16); decomposed factors and `:ref` unsupported |
| **AnyFlow 2.0 · 4-Step Basis** | `--preset anyflow2-ref2va` or `--preset anyflow2-t2va` | Apache-2.0 (`sfumato-ai/AnyFlow2-H3-safetensors`); auto-sets 4-step `euler`, `cfg=1.0`, `shift=12/3`; convert upstream `.pt` via `scripts/convert_anyflow2.py` |
| **4-Bit Qwen3-VL 32B** | `--quant text=w4a8` (`14.73 GB`, all GPUs) or `--quant text=nvfp4a8` (`15.69 GB`, Blackwell) | Auto-selected by `text=auto` when installed; `text=w4a16` opts into legacy CPU repacking of INT8 |
| **CodecOPSD Ref-Only LoRA** | `--lora codecopsd_minimax_h3_ref2va.safetensors:1.0:ref --ref-tokens codec` | Prunes reference tokens; stops upfront without its `:ref` LoRA; requires `codec_gazer=on` in `tela doctor` (else `scripts/build_codec_gazer.sh`) |
| **Bake Custom Folded INT4 / NVFP4** | `tela quantize --format int4\|nvfp4 --in base_int8.safetensors [--hessians <dir>] [--av-lambda <f>] [--keep-int8-blocks <csv>] [--lora <spec>] -o out.safetensors` | Capture Hessians directly on the exact target checkpoint via `--capture-hessians <dir>` (never transfer across fine-tunes). Default pure 4-bit (`K=0`) uses `--av-lambda 0.25` (`int4`) or `0.35` (`nvfp4`). Per-block precision auto-detects at load time |

> **On INT8, a `:branch` LoRA drops the fused `quant_norm` and `swiglu_quant` kernels** (`quant_norm=OFF(branch_lora)`, `swiglu_quant=OFF(branch_lora)`), while `:fold` keeps both `ON`. Activations are still quantized in the separate `linear::quantize()` pass; only `--quant dit=bf16` runs MLP activations unquantized. On INT4 (`g=256`, `r=32`), both stay `ON` with `:branch`.

---

## Persistent Server · `tela serve`

`tela serve` keeps DiT weights, codecs (`--preload-codecs on` by default), and the Qwen3-VL `<Picture 1..N>` KV prefix cache warm across requests with `0 MiB` VRAM drift. All endpoints route through one serialized render handler.

| Method & Path | Mode | Purpose |
|---|---|---|
| `GET /health` | sync | Server status (`status: "ok"`, `version`, GPU, VRAM, residency, render & video queue counts) |
| `POST /free` | sync | Unload/park VRAM on demand while keeping the process alive |
| `GET /livez` | sync | Liveness probe (`200` `{"status":"ok","alive":true}`) |
| `GET /readyz` | sync | Readiness probe (`200` once loaded and not draining, else `503` + `Retry-After: 2`) |
| `GET /metrics` | sync | Prometheus metrics: `tela_ready`, `tela_jobs_queued`, `tela_jobs_active`, `tela_requests_total`, `tela_renders_total`, `tela_vram_free_bytes` |
| `GET /v1/models` | sync | List probed checkpoints across all active model roots (`diffusion_models/` and `upscale_models/`) for all families with `capabilities` and `upscaler` flags |
| `GET /v1/models/{id}` | sync | Inspect a single installed checkpoint card |
| `GET /v1/refmods` | sync | List available `refmods/*.safetensors` bundles (`object: "list"`, `data[].id`) |
| `POST /v1/images/generations` | sync | Image generation (`prompt`, `size`, `model`, `n` `1..10`, `response_format` `b64_json`/`url`, `output_format` `png`/`jpeg`/`webp`, `output_compression` `0..100`, `seed`, `steps`, `cfg`, `options`; `quant` is denied over HTTP) |
| `GET /v1/images/{id}/content` | sync | Stream a `response_format: "url"` image artifact (`image/png`, `image/jpeg`, or `image/webp`) |
| `POST /v1/images/edits` | sync | Multipart or JSON (`image`/`ref` upload or data URI) reference-conditioned edit or masked inpaint (`n` `1..10`, `output_compression` `0..100`, structured refs, `mask`/`inpaint_mask` + `mask_invert`/`mask_grow`/`mask_feather` `0..256`) |
| `GET /v1/videos` | sync | Paginated list of video jobs (`limit` `1..100`, `after`, `order` `asc`/`desc`) |
| `POST /v1/videos` | async (`202`) | Enqueue video job (JSON or multipart); accepts `input_reference`, structured `refs[]`, multi-shot `"shots": [...]`, `"preview": true\|false\|"auto"\|"on"\|"off"\|"linear"\|"vae"` (with optional `:fps=<N>`), and `mask`/`inpaint_mask` + modifiers |
| `POST /v1/videos/{id}/remix` | async (`202`) | Remix a completed video job (`prompt` plus optional overrides); attaches source MP4 and sets `remixed_from_video_id` |
| `GET /v1/videos/{id}` | sync | Poll job `status`, `progress` (`0..100`), `preview_available`, `prompt`, `elapsed_s`, and `error` (`openai-poll-after-ms: 1000` while active) |
| `GET /v1/videos/{id}/preview` | sync | Latest live preview PNG while `in_progress` (`404` before first frame or after finish) |
| `GET /v1/videos/{id}/events` | SSE | Live Server-Sent Events progress stream (`event: progress`, `completed`, `failed`) |
| `GET /v1/videos/{id}/content` | sync | Stream completed `video/mp4` (`400 video_failed` if failed, `409` while running) |
| `DELETE /v1/videos/{id}` | sync | Remove a completed, failed, or queued video job and delete its temporary MP4 |
| `POST /render` *(deprecated)* | sync | Legacy shim disabled by default (`404`); pass `--allow-legacy-render` to re-enable (`Deprecation: true`) |

**Motion previews.** To see motion within one sampling step, pass `"preview": "vae:fps=6", "preview_frames": 6`
on a video job. The optional top-level `preview_frames` accepts a JSON integer from 1 to 8 or a decimal
integer form field for multipart uploads. It is validated even when previews are off and never enables them.
The same limit applies to each shot in a multi-shot job. There is no per-shot override. Remixes accept the
field but default to one frame even if the parent requested a strip. This option is for the video HTTP API only.

Omitting the field or setting it to 1 keeps the original single PNG. For 2–8, the preview endpoint returns
one horizontal PNG. Poll the job for `preview.available` and a new `preview.revision`. Display a PNG only
when its `X-Tela-Preview-Seq` matches that revision. The `preview` object includes the actual `frame_count`,
per-frame `frame_width` and `frame_height`, `source` (`vae` or `linear`), `fps`, `step` (one-based) and
`steps`. The existing `X-Tela-Preview-Step` header stays zero-based.

The strip samples the full shot including both endpoints from decoded TAEH3 images or, on fallback,
latent time positions. These are approximate positions in the final video. Linear previews report
`fps: 0` (no playback rate). Short clips and the 64 MiB per-slot source copy limit may reduce the count.
Each tile fits within 320 × 320 pixels. Busy or oversized updates can be skipped. Only the latest preview
is available, while the job is running.

```bash
tela serve \
  --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant text=int8 --quant vae-video-dec=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:fold \
  --listen 127.0.0.1:8765 --allow-local-paths

curl -s http://127.0.0.1:8765/health
curl -s http://127.0.0.1:8765/v1/models

# Synchronous image generation (b64_json or url -> GET /v1/images/{id}/content)
curl -s -X POST http://127.0.0.1:8765/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Sunlit Milanese cafe portrait, 35mm f/1.8","size":"736x1024","seed":42,"response_format":"b64_json"}'

# Multipart image edit (works without --allow-local-paths)
curl -s -X POST http://127.0.0.1:8765/v1/images/edits \
  -F "image=@face.png" -F "prompt=Golden-hour studio portrait of <Picture 1>" -F "size=736x1024"

# Async multi-video Ref2VA via local paths (requires --allow-local-paths; otherwise upload via multipart or data URI)
JOB_ID=$(curl -s -X POST http://127.0.0.1:8765/v1/videos \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Combine <Picture 1>, <Video 1>, and <Video 2>","refs":["/abs/sheet.png:0.92mp","/abs/v1.mp4","/abs/v2.mp4:0.23mp"],"frames":73,"seed":1489}' | jq -r .id)
curl -s "http://127.0.0.1:8765/v1/videos/$JOB_ID/content" -o out.mp4
curl -s -X DELETE "http://127.0.0.1:8765/v1/videos/$JOB_ID"
```

A thin zero-dependency ComfyUI custom node pack talking to `/v1/*` lives in [`comfyui/`](../comfyui/README.md).

### Server Flags

Render flags (`--checkpoint`, `--quant`, `--crf`, `--pix-fmt`, `--video-codec`, `--video-preset`, etc.) are accepted after `tela serve` as defaults; the flags below are server-only.

| Flag | Default | Description |
|---|---|---|
| `--port <n>` | `8765` | Shorthand for `--listen 127.0.0.1:<n>`; accepts `1..65535`. |
| `--listen <host:port>` | `127.0.0.1:8765` | Bind address (`:8765` opens `0.0.0.0`, IPv6 in brackets `[::1]:8765`). Overrides `TELA_LISTEN`. |
| `--device <n>` | `0` | CUDA device index. |
| `--cors-origin <origin>` | unset | Echoed as `Access-Control-Allow-Origin` on every response (CR/LF rejected). Overrides `TELA_CORS_ORIGIN`. |
| `--work-dir <dir>` | OS temp `tela_serve_<pid>_<rand>` (deleted on exit) | Holds uploaded refs, masks, and outputs; an explicit dir survives shutdown. Overrides `TELA_WORK_DIR`. |
| `--job-ttl-s <n>` | `3600` | Seconds finished video jobs stay pollable before reaping (`0` disables expiry). |
| `--max-work-mb <n>` | `0` (unbounded) | Artifact budget for the work dir; evicts oldest finished jobs past the cap. |
| `--max-body-mb <n>` | `256` | Largest accepted request body (including multipart uploads); must be positive. |
| `--max-queue <n>` | `64` | Live video-job records; evicts finished jobs first, then replies `503` with `Retry-After: 5`. |
| `--log-format <text\|json>` | `text` | Access-log format (`text` or one JSON object per request/job transition). |
| `--allow-local-paths` | off | Allows clients to pass server-side filesystem paths in `refs` / `image` instead of uploads or data URIs. |
| `--allow-legacy-render` | off | Re-enables the deprecated `POST /render` shim (`404` when off). |
| `--start-free` | off | Starts the HTTP server immediately without loading weights; loads on first request. |
| `--idle-unload-seconds <n>` | `0` (disabled) | Releases GPU memory after `<n>` idle seconds (`0..31536000`) and reloads transparently on the next request. |
| `--api-key <key>`, `--api-key-file <path>` | unset (`TELA_API_KEY` fallback) | Gates every `/v1/*` route plus `/free` and `/render` (`/health`, `/livez`, `/readyz`, `/metrics` stay open). Accepts `Authorization: Bearer <key>` or `x-api-key: <key>` (constant-time compare, `401` on failure, mutually exclusive flags, CR/LF rejected). Binding non-loopback without a key logs a warning. |

---

## Subcommands

| Subcommand | Purpose |
|---|---|
| `tela render [flags]` | Render a still, video, batch (`--guides`), or storyboard (`--shots`). Passing `--request <req.safetensors> -o <latent.safetensors>` runs sampling-only on a request produced by `--save-request <path.safetensors>` (or C API `engine::request::write`), skipping prompt/ref encode and VAE decode. |
| `tela decode <seg1.safetensors> [<seg2.safetensors>[:overlap=<N\|auto>] ...] -o <out>` | Stitch (`1..64` segments, auto-detected or explicit `5+17k` overlap, drift-free audio join) and single-pass VAE-decode `tela_av_latent_v1` `.safetensors` files into `.mp4`/`.png`, or stitch CPU-only into `-o <out.safetensors>`. Accepts `--overlap`, `--crf`, `--pix-fmt`, `--video-codec`, `--video-preset`, and model/VAE/VRAM flags. |
| `tela refmod --ref <path> ... -o <name\|path>` | Pre-encode image, video, or audio references into a reusable `.safetensors` latent bundle (bare names save under `$TELA_MODELS/refmods/`). |
| `tela serve [server-flags] [render-defaults]` | Persistent OpenAI-compatible HTTP/JSON server keeping weights and caches warm. |
| `tela doctor [--json] [--device N] [--models dir]` | Inspect GPU, `sm_arch`, residency plan, model roots, cache, `ffmpeg`/`ffprobe`, and `codec_gazer`. |
| `tela quantize --in <ckpt> -o <out.safetensors> [--format int4\|nvfp4] [--hadamard none\|16] [flags]` | Bake self-contained INT4/W4A8 or Blackwell NVFP4 checkpoints with HSVD/GPTQ, SmoothQuant/AWQ/SVDQuant, or Full-Hessian Cholesky (`--act-scales`, `--hessians`, `--hadamard`, `--av-lambda`, `--keep-int8-blocks`, `--lora`). |
| `tela pull <recipe> [--models dir] [--quant c=f ...] [--gpu auto\|off\|sm_<n>] [--yes] [--offline]` | Fetch and SHA256-verify recipe weights from `presets/recipes.json` (`tela pull --list` shows recipes and `auto` packs). |
| `tela version` / `--version` / `-V` · `--help` / `-h` | Print build version / ABI and usage help. |

---

## Incompatible Flags Matrix (Upfront Fail-Fast Guards)

`tela` validates all incompatible combinations upfront before loading weights.

### 1. Hard Model / Physics Limits

| Combination | Reason | Fix |
|---|---|---|
| `H3-Image` (`!has_audio`) + `--frames > 1` | Image-only checkpoint has no temporal or audio heads | Use `--frames 1` (or omit `--frames`) and an image extension |
| **Ideogram 4.6 dev** + `--cfg > 1.0`, `--prompt-neg`, non-`euler` `--sampler`, or `--quant dit` outside `int8`/`bf16` | CFG-free Euler image model (`int8`/`bf16` DiT only; pre-quantized INT8 rejects `dit=bf16`) | Use `--cfg 1.0`, omit `--prompt-neg`, `--sampler euler`, `--quant dit=int8\|bf16` |
| `--cfg > 1.0` without non-empty `--prompt-neg` | Classifier-free guidance requires a negative prompt | Pass `--prompt-neg "<text>"` or use `--cfg 1.0` |
| `--frames 1` (or image ext) + `--ref <video>`, `--first-frame`/`--last-frame`, or `--pins` | Guide videos and frame pins require a multi-frame video timeline | Use `--frames >= 5` and `.mp4` output |
| `--audio forced` + silent input (outside `--remake`) or `>= 2` standalone audio refs | Forced audio copies one clean target soundtrack verbatim | Use `--audio generate` or `--audio none` (or pass one audio track) |
| `--facefix` + `--remake`, `--first-frame`/`--last-frame`, or `--pins` (or without `--canvas` + `--mask`) | FaceFix crops spatially around `--mask` on `--canvas` | Pass `--canvas` and `--mask` without `--remake`, keyframes, or `--pins` (`--mask` / `--denoise < 1.0` also require `--canvas`) |
| `.safetensors` `--canvas` + `--mask`, `--facefix`, or `--megapixels` | Latent canvas has no pixel frame to mask and its geometry/frames are authoritative | Use a pixel `--canvas` for masked edits, and omit `--megapixels`/`--size`/`--frames` (or match exactly) |
| `--remake` + `!= 1` guide video, `0` ref images/RefMods, or `--frames 1` | Viggle Remake expects `[1 guide, >= 1 sheet/RefMod]`, video output, and explicit `--checkpoint` | Pass one guide video and at least one `--ref` image or `--refmod` |
| `--dwd-adapter` + `--cfg > 1.0` or windowed render | `pi-H3` DWD decodes single-pass `cfg=1.0` hidden states directly to pixels | Use `--cfg 1.0` single-pass, or pass the adapter via `--lora` for Video VAE decode |
| Blended windowing (`average` / `warmup`) + multistep samplers (`res_multistep`, `er_sde`, `dpmpp_*`) | Cross-window overlap averaging invalidates per-window solver history | Use `--window-blend pin` or a 0-history sampler (`lcm`, `euler`, `piflow`, `res_2s`, `euler_ancestral`) |

### 2. Current `tela` Limits

| Combination | Current Behavior | Workaround |
|---|---|---|
| Windowed render + `--cfg > 1.0`, active `--keyframe-until > 0`, or guide video with `--ref-tokens codec`/`pcrg` or `--ref-mask` | Rejected upfront | Run single-pass, or use `--cfg 1.0`, `--keyframe-until 0`, `--ref-tokens full` |
| Multi-video (`>= 2` `--ref <video>`) + `--ref-tokens pcrg` or `--ref-mask` | Rejected upfront | Use `--ref-tokens full` or `--ref-tokens codec` (with CodecOPSD `:ref` LoRA) |
| Colliding keyframe indices (`--first-frame` + `--pins 0`, `--last-frame` + `--pins <last>`, duplicate `--pins`) | Rejected upfront | Use disjoint frame indices across `--first-frame`, `--last-frame`, and `--pins` |
| `--controlnet` + windowed render, `--step-cache`, `--reuse`, `--ref-cache`, `--ref-tokens pcrg`, CodecOPSD `:ref` LoRA, `--canvas`/`--facefix`, `--capture-hessians`, or two-stage `--latent-upscaler` | Rejected upfront | Render single-pass with caches off |
| `--latent-upscaler` split (`:<S1>+<S2>`) + `--upscaler`, `--remake`, `--facefix`, `--controlnet`, `--spectral`, `--dub`, `--denoise < 1.0`, `--stop-after-step`, `--resume-step`, or `--window-frames > 0` | Rejected upfront (split *allows* partial `--audio START-END` and `--dwd-adapter`) | Use `:denoise=<d>` refine or upscale-only when windowing; omit conflicting flags |

*Additional automatic guards:* `--guides <list.txt>` rejects `--ref <video>`; `--ref-tokens codec` requires the CodecOPSD `:ref` LoRA; `:fold` LoRAs and DWD overlays require INT8/BF16 base checkpoints (`:branch` on INT4/NVFP4); windowed renders auto-disable `--ref-cache` and `--step-cache` (`[tela:perf] event=windowed_cache_disable`).

---

## Plato Keys (`--plato-key` & `tools/calibrate_plato_key.py`)

`tela` natively supports [Plato's Keys](https://github.com/sfumato-ai/tela) linear manifold projections so you can swap the 27.14 GB (`25.28 GiB`) `Qwen3-VL-32B` encoder for a smaller `Qwen3-VL-2B` (`3.63 GB`), `Qwen3-VL-4B` (`8.10 GB`), or `Qwen3-VL-8B` (`15.04 GB`) encoder without touching DiT weights.

- **Dynamic Qwen3-VL auto-sizing:** `Config::load` derives `hidden`, `layers`, heads, `ffn`, and vision tower dims directly from the safetensors header (single-file or sharded HF dir). On H3, `cfg.hidden != 5120` fails fast unless `--plato-key` matches `(d_source == cfg.hidden, d_target == 5120)`.
- **Auto-detected schemas:** Standard/Ridge (`weight`, `mu_x`, `mu_y`, optional `weight_vision`/`mu_x_vision`/`mu_y_vision`) and H3/Procrustes (`R`, `donor_mean`, `target_mean`, optional `scale` and `vision_*`), plus optional `token0_sink` and `plato.contrast`. Bare filenames resolve in `plato_keys/`.

```bash
# Render with Qwen3-VL-2B + Plato Key (works down to --vram-budget 3gb)
tela render --text-encoder /path/to/Qwen3-VL-2B-Instruct \
  --plato-key qwen3vl_2b_to_h3_32b_ridge.safetensors --vram-budget 3gb \
  --ref sheet.png:0.92mp --ref guide.mp4 --audio forced --seed 1489 --prompt @prompt.txt -o swap_2b.mp4

# Calibrate a Plato Key from a Hugging Face model pair (closed-form FP64 Ridge)
python3 tools/calibrate_plato_key.py \
  --source Qwen/Qwen3-VL-4B-Instruct --target Qwen/Qwen3-VL-32B-Instruct \
  --prompts-file prompts.txt --capture-token0-sink --save-dtype fp16 \
  -o ~/.tela/models/plato_keys/qwen3vl_4b_to_h3_32b.safetensors
```

---

## Core Flags

| Flag | Default | Values & Purpose |
|---|---|---|
| `--models <dir>` | `$TELA_MODELS` → `$COMFYUI_MODELS` → HF Hub cache | Strict single-root model directory override (disables fallback); expects `diffusion_models/`, `text_encoders/`, `vae/`, `vae_approx/`, `upscale_models/`, `latent_upscale_models/`, `model_patches/`, `dials/`, `loras/`, `refmods/`, `plato_keys/` |
| `--preset <name\|path>` | `default` | Named preset in `presets/` (`anyflow2-ref2va`, `anyflow2-t2va`, `viggle-remake`, `ideogram4.6`) or path to a `key=value` preset file; omitting both `--checkpoint` and `--preset` auto-loads `presets/default.txt` |
| `--checkpoint <file>`, `--model <file>` | preset default | DiT `.safetensors` checkpoint (`MiniMax-H3`, `Viggle Remake`, or `Ideogram 4.6 dev` — auto-probed by tensor layout); `--model` aliases `--checkpoint` |
| `--text-encoder <path>` | auto in `text_encoders/` | Qwen3-VL encoder override (`.safetensors` or sharded HF dir); auto-sizes `2B/4B/8B/32B` (on H3, `hidden != 5120` requires `--plato-key`; Ideogram 4.6 uses `qwen3vl_8b_*`) |
| `--tokenizer <dir>` | auto (bundled `qwen2-tokenizer`) | Explicit Qwen2 tokenizer directory (`tokenizer.json` or `vocab.json` + `merges.txt`) |
| `--plato-key <path>` | off | Linear Plato Key `.safetensors` projecting a `2B/4B/8B` Qwen3-VL encoder into H3's `5120`-d space (bare names resolve in `plato_keys/`) |
| `-i`, `--input`, `--ref <path[:size\|:match\|:max][:w<spec>][:prompt]>` | none, repeatable | Reference image `<Picture 1..N>`, video `<Video 1..K>` (`:Xmp`, up to 16), or standalone audio `<Audio 1..N>` (up to 16; `N >= 2` auto-switches to `--audio generate`). `-i`/`--input` alias `--ref`. Image-only `:match` (default) scales down to render pixel area; `:max` caps short edge at `2048` without upscaling. `:w0`, `:w0-2`, `:w0,2` scope image/video refs to 0-based windows. `:prompt` sends image/video refs to Qwen3-VL only (skipping VAE + DiT rows; rejected on audio, `refmod`, `--remake`, pinned `--pins`) |
| `--guides <list.txt>` | off | Batch render one output per guide clip listed in `<list.txt>` (`#` comments ignored; rejects `--ref <video>`, `--shots`, `--save-request`, `--stop-preview`) |
| `--refmod <name\|path>[:strength[:copies]]` | none, repeatable | Pre-encoded RefMod `.safetensors` (`strength` `[0, 1]`, `copies` `1..10`); bare names resolve in `refmods/`; `none`/`off` clears |
| `--dial <name\|path>[:strength[:hold]]` | none, repeatable | Training-free steering vector (bare names search `dials/` then `loras/dials/`; `strength` default `1`, `:hold` orthogonalizes other dials, `none` clears) |
| `--shots <@storyboard.json>` | off | Multi-shot JSON storyboard (up to 64 shots) rendered on one warm engine instance and concatenated into `-o` |
| `--controlnet <file>[:strength[:start[:end]]]` | off | ControlNet checkpoint (bare names resolve in `model_patches/`, defaults `1.0:0.0:1.0`, `off`/`none` clears); needs `--control` |
| `--control <image\|video>` | off | Control image or video (depth, pose, Canny) for `--controlnet` |
| `--canvas <path\|off>` | off | Base image, video, or latent `.safetensors` canvas for localized inpainting, partial re-denoising, or two-pass handoff |
| `--mask <path>[:invert\|:grow=<px>\|:feather=<px>]` | off | Inpainting mask PNG/MP4 read via RGB luminance (ignores alpha; white = edit, black = keep, gray = soft feather + auto Differential Diffusion); requires `--canvas` |
| `--denoise <0..1>` | `1.0` | Denoising strength (`0 < d <= 1`); values `< 1.0` require `--canvas` |
| `--diff-diffusion <auto\|on\|off>` | `auto` | Differential Diffusion per-token schedule for soft/feathered masks (`auto` activates on grayscale masks) |
| `--facefix [on\|off]` | `off` | Crop tightly around `--mask` bbox, render at high detail, and blend back onto `--canvas`; requires `--canvas` and `--mask` |
| `--dub <video\|off>` | off | Video-to-audio dubbing: locks 100% of video latents, defaults to `--audio generate`, skips Video VAE decode, remuxes `-c:v copy` (or writes audio directly to `.wav`/`.flac`/`.mp3`) |
| `--guidance <spec>` | `linear` | Composable CFG stages (`off`/`linear`, `zero-star[:zero-init]`, `apg[:eta[:norm_thresh[:momentum]]]`, `tcfg`, `norm=<f>[:pre\|:post]`); requires `--cfg > 1.0` |
| `--slg <spec>` | `off` | Skip-Layer Guidance DiT block indices/ranges (`0..49`, e.g. `7..9`) with optional `:scale=<f>` (`3.0`), `:range=<a..b>` (`0.01..0.15`), `:rescale=<0..1>` (`0.0`); `off` disables |
| `--spectral [off\|on\|speed][:<delta>[:<min_scale>]\|:<schedule>]` | `off` | Coarse-to-fine DCT diffusion (bare `--spectral` = `on`; `delta` in `(0, 0.25]`; `speed` also shrinks dense refs on coarse steps when `>= 10%` of tokens). Supports `lcm`, `euler`, `piflow`, `res_multistep`, `dpmpp_2m`. Rejected with `--window-frames`, `--remake`, `--dub`, `--extend`, `--guidance` stages, `--slg`, `--diff-diffusion on`, `--canvas`, `--mask`, `--facefix`, `--controlnet`, `--latent-upscaler`, `--keyframe-until > 0`, `--denoise < 1`, `--stop-after-step`, `--resume-step` |
| `--first-frame <path>`, `--last-frame <path>` | off | Opening (`0`) / closing (`frames - 1`) keyframe images, center-cropped to canvas aspect; requires video (`--frames >= 5`); combines with `--ref`, `--remake`, and non-colliding `--pins` |
| `--remake <on\|off>` | `off` (`on` in `viggle-remake`) | Enable Viggle Remake pipeline (text-only 2 fps Qwen3-VL, 1:1 cover-cropped guide unless `:Xmp`, held clean target audio); requires explicit `--checkpoint` |
| `--pins <csv>` | empty | Pin each raw `--ref` image to output frame indices (`none`/`off`/`-`/`x` leaves an image unpinned); combines with `--first-frame`/`--last-frame` when disjoint |
| `--keyframe-until <float>` | `0.0` (`0.9` in `viggle-remake`) | Drop pinned keyframes on steps where `sigma < keyframe-until` |
| `--stop-after-step <k>` | off | Early-stop a single-pass H3 render at step `k` (`1..steps-1`) and dump step-k `x0` + stepped `audio_state` to `-o <path.safetensors>` (implies `--decode=off` unless `--stop-preview` is set) |
| `--stop-preview <path.mp4>` | off | Also VAE-decode the `--stop-after-step` `x0` into a confirmation preview `.mp4` (requires `--stop-after-step`, `-o <path.safetensors>`, video output, `ffmpeg`) |
| `--resume-step <k>` | `0` | Second half of an early-stopped run: requires a latent `.safetensors` `--canvas` (the `--stop-after-step <k>` dump) together with the same `k`, continuing on the original sigma tail with exact audio continuity; must be `< total steps`; rejected with `--denoise < 1.0`, `--latent-upscaler`, and `--spectral` |
| `--decode <on\|off>` | `on` (`off` when `-o` ends in `.safetensors`) | Toggle final VAE decode; `--decode=off` writes raw `tela_av_latent_v1` `.safetensors` |
| `--extend <spec>` | none, repeatable | Video + audio continuation anchor: `<path>[:<frames>][:at=<idx>][:head\|:tail][:no-audio][:soft]`. Accepts video files or lossless `tela_av_latent_v1` `.safetensors` (skips VAE encode; defaults to `:tail` when `:at >= 0` and `:head` when `:at < 0`; video files keep `:head` unless `:tail` is passed). Default locks at frame `0` on `5+17k` / `39+51k` boundaries; `:soft` allows arbitrary frames and `--latent-upscaler`; omitted `--size` inherits clip geometry |
| `--prompt <text\|@file>` | required (except standalone `--upscaler`, `--request`, `--shots`) | Positive prompt string or `@path/to/prompt.txt` |
| `--prompt-neg <text\|@file>` | empty | Negative prompt; **required** (non-empty) whenever `--cfg > 1.0` |
| `-o <path>` | auto in `$TELA_OUTPUT_DIR` | Output `.mp4`, `.png`, `.jpg`, `.webp`, `.safetensors`, `.wav`, or directory |
| `--name <template>` | `$TELA_OUTPUT_NAME` | Auto-filename template (`%date:...%`, `%time:...%`, `%counter%`, `%prompt%`, `%guide%`, `%ref%`, `%seed%`, `%model%`, `%quant%`, `%w%`, `%h%`, `%frames%`, `/` subfolders) |
| `--metadata <embed\|sidecar\|none>` | `embed` | Replayable `RenderSpec` export: embedded tag (`embed`), `<out>.json` (`sidecar`), or none (`none`) |
| `--from <path>` | off | Recreate 1:1 from embedded `.png`/`.mp4`/`.jpg`/`.webp`/`.safetensors` or `.json` sidecar; explicit CLI flags override loaded fields |
| `--save-request <path.safetensors>` | off | Save the resolved text-encoder request (prompt, negatives, reference conditioning) to `.safetensors` for later replay via `--request <file>` (skipping Qwen3-VL); `off`/`none` clears; rejected with `--window-frames > 0`, `--request`, `--shots`, `--guides` |
| `--dry-run`, `--explain` | off | Validate options, print resolved plan/spec, and exit without loading weights or rendering |
| `--offline` | off (`TELA_OFFLINE`) | Forbid outbound HuggingFace/Civitai/TAEH3 downloads while still resolving local caches |
| `--crf <0..51>`, `--pix-fmt <yuv420p\|yuv444p>`, `--video-codec <libx264\|h264_nvenc\|auto>`, `--video-preset <preset>` | `16` (`$TELA_CRF`), `yuv420p`, `libx264` (`$TELA_VIDEO_CODEC`), unset (`$TELA_VIDEO_PRESET`) | `.mp4` H.264 quality (`0` = lossless), chroma format, encoder, and speed preset (`ultrafast..placebo` or `p1..p7`) |
| `--size <WxH\|Xmp>`, `--width <px>`, `--height <px>` | `0.92mp` (`16mp` for H3-Image, `1024x1024` or `ref[0]` for Ideogram 4.6) | Output resolution (multiples of 32 on H3, multiples of 16 on Ideogram 4.6) |
| `--frames <N>`, `--seconds <float>` | auto (`1` for stills, guide length for guided video, `73` otherwise) | Frame count (`1` or `17k+5`, rounded up) or duration in seconds (at 24 fps, mutually exclusive with `--frames`) |
| `--seed <N\|-1\|random>` | random (`0`, `-1`, `random`) | RNG seed; `0`, `-1`, and `random` pick a fresh 32-bit random seed — pass a positive integer (`>= 1`) for deterministic renders |
| `--sampler <name>` | `lcm` (`euler` on Ideogram 4.6 / H3-Image) | 10 Flow-Matching samplers: 0-history `lcm`, `euler`, `piflow`, `res_2s`, `euler_ancestral`; multistep `res_multistep`, `dpmpp_2m`, `dpmpp_2m_sde`, `er_sde`, `dpmpp_3m_sde` |
| `--steps <N>`, `--knots <csv>` | schedule length / Pika 6-step ladder | Step count (auto-shifted from `--shift`) or explicit comma-separated video sigma schedule ending in `0.0` (mutually exclusive) |
| `--cfg <float>`, `--shift <V/A>` | `1.0`, `12/3` | Classifier-free guidance scale (`> 1.0` requires non-empty `--prompt-neg`) and dual-clock video/audio shift |
| `--dwd-adapter <path>` | off | Stanford `pi-H3 1.5` DWD `.safetensors` (bare names search `diffusion_models/` then `loras/`); bypasses the 2.4B Video VAE |
| `--upscaler <name\|path\|off>[:modifiers]` | off | Native 2D/3D pixel upscaler (`relayvsr`, `relayvsr-x2`, `relayvsr-x4`, `seedvr2`, `seedvr2-7b`, or checkpoint path; standalone with `-i` or chained with hard VRAM deload). Modifiers: `:x<scale>` (default `x2`), `:vae=<path>`, `:quant=auto\|int8\|bf16\|fp16` (default `auto` = INT8-ConvRot), `:seed=<n>`; RelayVSR `:detail=<0..1>`, `:interval=<n>`; SeedVR2 `:color-fix=lab\|wavelet\|adain\|off`, `:batch=<4n+1>`, `:overlap=<n>`, `:tile=<px>`, `:tile-overlap=<px>`, `:noise=<f>` |
| `--latent-upscaler <spec>` | off | H3 latent upscaler `<name\|path\|none>` (bare names resolve in `latent_upscale_models/`). Modifiers: `:<S1>+<S2>` split (`--steps` must match `S1+S2`), `:split=<sigma>`, `:denoise=<d>` refine, `:steps=<n>` (`1\|2` for RefVSR or resampled refine steps), `:sampler=<name>` stage-2 solver, `:size=<WxH>` / `:x<scale>`, or `none:denoise=<d>[:steps=<n>][:sampler=<name>]` for same-size in-place refine. Spatial-residual TaoMate-RefVSR checkpoints auto-activate RefVSR (`:denoise=0.5`, `:steps=2`, locked audio, `--spark-warmup 0`) |
| `--image-vae <mode\|path>` | `auto` | 2D FP16 Image VAE for `--frames 1` stills (`auto` prefers `ostris_h3_image_vae_fp16`, falls back to `minimax_h3_image_vae_fp16`; `off` forces 3D Video VAE) |
| `--video-vae <path>` | `minimax_h3_video_vae_fp16.safetensors` (falling back to `--video-vae-decode` if missing) | Explicit 3D Video VAE **encoder** `.safetensors` (bare filenames resolve in `vae/`; controls the encoder only, not the decoder). Does **not** switch encoder precision to FP16 (`is_vae_encode_int8` stays `true` unless `--quant vae-video-enc=fp16` is also passed) |
| `--video-vae-decode <path>` | `minimax_h3_video_vae_int8_convrot.safetensors` (`minimax_h3_video_vae_fp16.safetensors` for `--quant vae-video-dec=fp16`) | Decoder-only Video VAE used by the decode stage (bare filenames resolve in `vae/`). Pinning a checkpoint clears any earlier `--quant vae-video-dec=int4`/`=fp16` and auto-detects `fp16` vs `int8` from the checkpoint via `is_float_checkpoint()` (a later `--quant vae-video-dec=...` still overrides) |
| `--audio-vae <path>` | `minimax_h3_audio_vae_fp32.safetensors` | Explicit BigVGAN Audio VAE `.safetensors` (bare filenames resolve in `vae/`) |
| `--vae <path>` | auto (`flux2-vae.safetensors` for Ideogram 4.6) | Explicit VAE `.safetensors` in `vae/` for model families using `--vae` |
| `--snapback [on\|off]` | `on` (Ideogram 4.6) | Pixel-exact background preservation when editing a `--ref` image (`out.size == ref[0].size`; pass `off` for global restyles or multi-ref fusions) |
| `--quant <part>=<type>` | `dit=int8` (`w4a8` on INT4, `nvfp4` on NVFP4), `vae-video-dec=int8`, `vae-video-enc=int8`, `text=auto` | Repeatable: `dit=bf16\|int8\|w4a4\|w4a8\|nvfp4\|nvfp4a8`, `attn=fp4\|fp8\|int8`, `attn-dense=f16\|fp4\|fp8\|int8`, `attn-sparse=fp4\|fp8\|int8`, `vae-video-enc=int8\|fp16`, `vae-video-dec=int8\|int8:bf16\|int4\|fp16`, `text=auto\|int8\|int4\|w4a8\|w4a16\|nvfp4\|nvfp4a8\|bf16` |
| `--act-scales <path>`, `--hessians <dir>`, `--capture-hessians <dir>`, `--av-lambda <float>`, `--keep-int8-blocks <csv>` | auto / off / `0.25` (INT4) or `0.35` (NVFP4) / off | Calibration & `tela quantize` options: activation scales, empirical Hessian dir, live Hessian capture during render, modality weighting, and optional ConvRot-256 INT8 block retention |
| `--cuda-graph <auto\|on\|off>` | `auto` | Static-shape DiT CUDA Graph capture (bit-exact with eager). On H3, `auto` captures dense resident runs with `steps >= 2` and `>= 100 MiB` VRAM headroom, skipping only when `cc < 90 && tokens > 16,384 && steps < 8` |
| `--strict-fastpath [on\|off]` | `off` (`$TELA_STRICT_FASTPATH`) | Fail fast instead of degrading if a fastpath kernel or graph cannot activate |
| `--preload-codecs <on\|off>` | `off` on CLI (`$TELA_PRELOAD_CODECS`), `on` on `tela serve` | Keep text encoder and VAEs resident in host RAM when `plan_host_tier` confirms sufficient host RAM (automatically bypassed in `--one-shot` mode or degraded to disk if host RAM is tight) |
| `--lora <spec>` | preset default | Repeatable `file[:strength[:fold\|branch\|ref]]`; `none` clears; duplicate files deduplicated (last wins) with a warning |
| `--audio <mode\|path[:<start>-<end>]>` | `forced` (single guide/audio) else `generate` | `forced`, `generate`, `none`, or audio file; optional `:<start>-<end>` (`s`/`ms` units) locks `[start, end)` sample-exact while regenerating outside the window |
| `--spark <on\|off>` | `on` (via `default.txt`), else `off` | Toggle Spark-H3 block-sparse attention (warmup steps run dense). Tune with `--spark-topk`, `--spark-warmup`, `--spark-min-rows` |
| `--spark-min-rows <N>` | `12288` | Layouts with fewer than `N` total rows run dense (`0` removes this threshold; hardware still requires `17..65535` sparse tiles) |
| `--spark-reblock-reuse <on\|off>` | `on` | Reuse the previous sparse step's block ordering; set `off` on windowed `--steps <= 4` runs for subject continuity |
| `--spark-warmup <0..1>` | `0.2` | Dense warmup fraction (`ceil(steps * warmup)`); `0` disables warmup |
| `--spark-topk <(0, 1)>` | `0.2` | Open range `(0, 1)`: fraction of video tiles each query routes to (`round(topk * video_tiles)`, clamped to `[1, video_tiles - 1]`) |
| `--spark-tau <float>` | `1.0` | Reserved no-op (validated positive and finite, not read by any kernel) |
| `--ref-tokens <spec>`, `--ref-mask <path>`, `--ref-vlm-drop <on\|off>` | `full`, off, `on` | Reference-token pruning (`full`, `codec[:drop]` requiring CodecOPSD `:ref` LoRA, or training-free `pcrg[:drop[:sigma]]`), optional keep-mask, and VLM-side drop toggle |
| `--guide-megapixels <mp>` | `0.23` | Pixel budget the conditioning pass downscales guide videos (`--ref <video>` only — never `--canvas <video>`) to before encoding; must be positive; per-guide `:Xmp`/`:WxH` still wins |
| `--sheet-megapixels <mp>` | render pixel area | Pixel budget for all `--ref` images (pinned or unpinned), overriding the default budget; must be positive; per-image `:Xmp`/`:WxH`/`:max` still wins |
| `--ref-cache <mode>` | `off` | DnA source-KV caching: `off`, `auto` (`>= 35%` reusable ref tokens), `dna`, or `dna:<steps>`; stacks with Spark-H3 |
| `--step-cache <mode>` | `off` | Step caching: `off`, `reuse`, `tea`, `taylor`, `reuse+tea`, `reuse+taylor`, or `liteca` (10+ step deterministic ODE schedules, zero extra knobs) |
| `--step-cache-thresh <float>` | `0.22` | TEA / `reuse+tea` (and `taylor` / `reuse+taylor` at `steps >= 12`) reuse threshold on consecutive-step relative L1 (`last_rel_l1`, plus audio when checked); positive and finite |
| `--step-cache-alpha <float>` | `-0.15` | Taylor extrapolation coefficient for `taylor`/`reuse+taylor` (`prev + alpha * (prev - prev2)` via `plan::forecast_x0_gpu`); finite in `[-1, 2]` (`0` = `prev`, negative damps toward `prev2`) |
| `--reuse <on\|off>` | `off` | Block-level KV reuse across steps (`on` uses 60% of blocks and flips `--step-cache` to `reuse` when it was `off`; `off` disables reuse and resets `--step-cache` to `off` only when it was `reuse`) |
| `--reuse-blocks <N>` | `0` | Explicit reuse depth (`0..block_count`); `0` disables reuse, `> 0` flips `--step-cache` to `reuse` when `off`, `0` resets `--step-cache` to `off` only when it was `reuse` |
| `--reuse-anchor <k>` | `0` | First step that takes part in block-KV reuse; steps before `k` skip block-KV reuse |
| `--reuse-schedule <adaptive\|flat>` | follows `--reuse` / `--reuse-blocks` | `flat` keeps `--reuse-blocks` constant; `adaptive` ramps 48% → 60% → 72% across reused steps; also enables `--step-cache reuse` when it was `off` |
| `--vram-budget <tier>`, `--ram-budget <tier>`, `--spill-dir <dir>` | `auto`, `$TELA_RAM_BUDGET` (physical RAM), `$TELA_SPILL_DIR` → `$TELA_CACHE/spill` | Hard VRAM cap (`auto`, `<N>mb`/`mib`, `<N>gb`/`gib` up to `1024 GiB`), host-RAM ceiling, and NVMe spillover directory for `disk`-tier streaming |
| `--gpu-limit <10..100[%]\|off\|auto>` | `100` (`$TELA_GPU_LIMIT`) | Closed-loop GPU duty-cycle pacing |
| `--swiglu-quant <on\|off>` | `on` | Fused SwiGLU + activation-quantize kernel in quantized DiT MLP (`off` splits BF16 SwiGLU + quantize on INT8) |
| `--refiner-residency <auto\|host>` | `auto` | H3 only: `host` keeps text refiner in ~1.5 GiB system RAM to free VRAM |
| `--qkv-chunk <auto\|off\|N>` | `auto` | Chunked QKV (`auto` starts at 4096 rows above 32,768 tokens; explicit `N` multiple of 64) |
| `--window-frames <N>`, `--window-overlap <N>`, `--window-blend <mode>`, `--window-rope <local\|global>` | `0`, `0`, `auto`, `local` | Context window length (snapped to `5k+2` latent span), overlap, blend mode (`auto`, `warmup[:steps[:carry]]`, `pin[:carry]`, `average`), and RoPE clock |
| `--prefix-noise-aug <0..0.5>` | `0.0` | Asymmetric prefix noise augmentation for pinned video frames (`--extend` and `--window-blend pin`/`warmup`): injects `t_pin = max(1 - sigma, min(0.999, 1 - min(aug, sigma)))` into `mask_video == 0` inputs and video AdaLN modulation while keeping `--ref` images clean and `mask_output` pinned to clean latents; rejected with `--dub`, `--canvas`, `--mask`, `--facefix` |
| `--preview <mode\|path>[:fps=<N>]`, `--preview-scale <0.5..4>` | `auto`, `1` | Live CLI HUD & TAEH3 neural preview (`auto`, `on`, `vae`, `linear`, `off`, or `<path>`) with optional `:fps=<N\|full>` and terminal scale factor |
| `--device <idx>` | `0` | CUDA GPU index |

---

## Environment Variables

Explicit CLI flags override environment variables.

| Variable | Default | Description |
|---|---|---|
| `TELA_MODELS` | `~/.tela/models` | Primary model root and default write target (`refmods/`). Overridden by `--models`. |
| `COMFYUI_MODELS` | `~/ComfyUI/models` (+ `%USERPROFILE%\Documents\ComfyUI\models` on Windows) | Optional read-only fallback root (`off`/`none` disables; ignored when `--models` is passed). |
| `HF_HUB_CACHE` / `HF_HOME` | `~/.cache/huggingface/hub` | Read-only fallback after ComfyUI for cached HuggingFace snapshots (`off`/`none` disables). |
| `HF_ENDPOINT` | `https://huggingface.co` | Override HuggingFace endpoint for `tela pull` (e.g. `https://hf-mirror.com`). |
| `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` | unset | Optional HuggingFace bearer token for gated repos (`tela pull` and direct URL downloads). |
| `CIVITAI_TOKEN` | unset | Optional Civitai API token for gated model URL downloads. |
| `TELA_RECIPES` | bundled `presets/recipes.json` | Override the recipes manifest path read by `tela pull`. |
| `TELA_OFFLINE` | `0` | Set `1`/`true`/`on` to disable outbound URL/TAEH3 downloads (same as `--offline`). |
| `TELA_CACHE` | `~/.cache/tela` | Cache root for auto-calibrated weights, packed `text-w4a16/`, and default `spill/`. |
| `TELA_SPILL_DIR` | `$TELA_CACHE/spill` | Directory for NVMe `disk`-tier weight spillover shards. Overridden by `--spill-dir`. |
| `TELA_OUTPUT_DIR`, `TELA_OUTPUT_NAME`, `TELA_OVERWRITE` | `~/tela-output`, `%date:yyyy-MM-dd%_%counter%_%guide%_%prompt%_s%seed%`, `0` | Auto-output directory, filename template (`--name`), and overwrite opt-in (`1` allows overwriting explicit `-o`). |
| `TELA_CRF`, `TELA_VIDEO_CODEC`, `TELA_VIDEO_PRESET` | `16`, `libx264`, unset | Default `.mp4` encode quality, codec (`libx264`/`h264_nvenc`/`auto`), and preset. |
| `TELA_FFMPEG`, `TELA_FFPROBE` | unset | Explicit `ffmpeg` / `ffprobe` binary paths (skips `PATH` lookup; fails fast if not executable). |
| `TELA_VRAM_BUDGET`, `TELA_RAM_BUDGET`, `TELA_GPU_LIMIT` | `auto`, physical RAM, `100` | Default VRAM budget, host-RAM ceiling (fallback `H3_HOST_RAM_MB`), and GPU duty limit. |
| `TELA_PRELOAD_CODECS` | `off` (`on` in `tela serve`) | Set `1`/`true`/`on` to request keeping Qwen3-VL and VAEs resident in host RAM. Evaluated dynamically against available host RAM via `plan_host_tier` (degrades cleanly to disk if host RAM is tight; bypassed in `--one-shot` CLI runs). Overridden by `--preload-codecs`. |
| `TELA_STRICT_FASTPATH` | `off` | Set `1`/`true`/`on` to enable `--strict-fastpath` by default. |
| `TELA_PREVIEW_PROTO`, `NO_COLOR` | `auto`, unset | Force preview protocol (`auto`/`kitty`/`ansi`) or disable ANSI color and Kitty graphics. |
| `TELA_API_KEY`, `TELA_LISTEN`, `TELA_WORK_DIR`, `TELA_CORS_ORIGIN` | unset, `127.0.0.1:8765`, OS temp, unset | `tela serve` defaults for auth key, bind address, upload/output work dir, and CORS origin. |
| `CUDA_VISIBLE_DEVICES` | unset | Standard CUDA device visibility mask applied before `--device <idx>` selection. |
| `H3_HOST_RAM_MB`, `H3_HOST_PIN_LIMIT_MB`, `H3_CODEC_FFMPEG`, `H3_DATA` | physical RAM / OS pin limit / `ffmpeg` / unset | Runtime safety & testing overrides (host RAM cap, pinned-memory ceiling, pinned FFmpeg 7.0.2 for CodecOPSD, test fixtures root). |
| `TMPDIR`, `TERM`, `TERM_PROGRAM`, `KITTY_WINDOW_ID`, `TMUX`, `STY` | OS defaults | Temp dir for transient CodecOPSD extraction and terminal capability probes for `--preview auto`. |

---

## Reproducible Benchmark & Plotting Suite (`scripts/plots/`)

Every README benchmark chart is reproducible from the locked prompts, assets, and seeds in [`docs/calibration/canonical_scenes.md`](calibration/canonical_scenes.md) via `scripts/plots/`:

| Script | Output Figure | What It Measures |
|---|---|---|
| `scripts/plots/plot_common.py` | shared library | 300-DPI styling, 100 ms `nvidia-smi` VRAM polling, warm `tela` runner, JSON I/O, canonical scene loader |
| `scripts/plots/bench_speedup_vs_comfyui.py` | `docs/assets/fig_speedup_vs_comfyui.png` | `tela` vs ComfyUI 0.45 across modalities (Dense `--spark off`) |
| `scripts/plots/bench_ref2va_scaling.py` | `docs/assets/fig_ref2va_scaling.png` | Ref2VA 3 s / 5 s / 10 s duration scaling on RTX 4090 |
| `scripts/plots/bench_blackwell_nvfp4.py` | `docs/assets/fig_blackwell_nvfp4.png` | Blackwell RTX PRO 6000 INT8 vs W4A8 vs NVFP4 across 4 modalities |
| `scripts/plots/bench_text_encoder_4bit.py` | `docs/assets/fig_text_encoder_4bit.png` | Qwen3-VL 32B INT8 vs W4A8 vs NVFP4-AWQ across RTX 3090 / 4090 / PRO 6000 (`--merge` merges multi-host JSONs) |
