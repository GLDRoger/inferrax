<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.png">
    <img src="docs/logo-light.png" alt="Inferrax" width="320">
  </picture>
</p>

# Inferrax

Rust and native Metal inference engine and OpenAI/Anthropic server for Apple Silicon. Reads MLX SafeTensors, pre-packed `.rax` checkpoints, and Hugging Face repos directly with no Python, MLX runtime, or `llama.cpp` dependency.

Runs 763B MoE checkpoints (`DeepSeek-V4.1`) at up to `36.7 tok/s` (`29.8 tok/s` live server) and 95B MoE checkpoints (`Mistral 5`) in `~23 GiB` RAM with `0 B` macOS swap, and persists prefix KV caches to SSD with zero idle RAM footprint so long prompts are not recomputed across turns or restarts.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/bench-overview-dark.png">
    <img src="docs/bench-overview-light.png" alt="Inferrax overview benchmarks on Apple M5 Max across Qwen4-35B-A3B, Inkling-2-Mini, Mistral 5 95B-A7B, Muse Glimmer 1.5 30B, and DeepSeek-V4.1 763B." width="900">
  </picture>
</p>

Apple Silicon macOS only, inference-only. Benchmarked on Apple M5 Max (Metal 4.1 NAX `tensor_ops::matmul2d`). Metal 4.0 and Metal 3.2 fallback paths (`simdgroup_matrix` prefill and resident GPU MoE) are tested via `EMLX_METAL_VERSION=3`; M1-M4 coverage is still being verified on hardware.

## Quick start

```bash
cargo build --release --locked

# Serve a local checkpoint or Hugging Face repo and attach an agent CLI
./target/release/inferrax --model org/model --harness opencode --cc 1 --max-model-len 131k
./target/release/inferrax launch claude   --model org/qwen4 --max-model-len 131k --kv-cache int8
./target/release/inferrax launch codex    --model org/qwen4 --max-model-len 131k --kv-cache int8
./target/release/inferrax launch hermes   --model org/inkling2-mini --max-model-len 131k
./target/release/inferrax launch xerxes   --model org/qwen4 --cc 4 --max-model-len 131k --quant mxfp4

# Run 763B DeepSeek-V4.1 (1.4-bit) on a 64 GiB Mac with zero-RAM SSD prefix cache
./target/release/inferrax serve --model /path/to/DeepSeek-V4.1-Flash-1.4bit \
  --cc 1 --max-model-len 131k --prefix-cache-entries 0 --prefix-cache-disk-size 32g --port 8080

# Run 95B-A7B Mistral 5 (46.6 GiB on disk) in ~23 GiB RAM on 32-36 GiB Macs
./target/release/inferrax serve --model /path/to/Mistral-Large-5-95B-A7B \
  --quant mxfp4 --expert-cap 19g --max-model-len 131k --cc 4 --port 8085

# Serve Qwen4-35B-A3B or Muse Glimmer 1.5 30B with DFlash2 speculative decoding
./target/release/inferrax serve --model /path/to/Qwen4-35B-A3B \
  --draft /path/to/Qwen4-35B-A3B-Dflash2 --draft-format mxfp4 --kv-cache int8 --cc 4 --port 8080

# Serve Inkling-2-Mini with DFlash2 tree speculation or native DSpark/MTP
./target/release/inferrax serve --model /path/to/Inkling-2-Mini \
  --draft /path/to/Inkling-2-Mini-DFlash2 --draft-format mxfp8 --expert-cap 16g --port 8080

# Interactive terminal chat or persistent SSD cache inspection
./target/release/inferrax chat  --model /path/to/model --thinking high
./target/release/inferrax cache status
./target/release/inferrax cache clear

# Pack a checkpoint into pre-quantized .rax format and push to HF Hub
./target/release/inferrax pack    /path/to/model --out ./model-mxfp4.rax --quant mxfp4
./target/release/inferrax inspect ./model-mxfp4.rax --verify
./target/release/inferrax push    ./model-mxfp4.rax your-org/model-rax --private
```

Connect Anthropic or OpenAI clients manually (`--config-only` writes harness config without launching):

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8085 ANTHROPIC_AUTH_TOKEN=inferrax ANTHROPIC_API_KEY="" claude --model Qwen4-35B-A3B
```

## Architecture

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/pipeline-dark.png">
    <img src="docs/pipeline-light.png" alt="Inferrax execution architecture across zero-eager mmap storage, route-only async I/O, bounded SLRU slabs with zero-RAM SSD prefix KV cache, and Metal 4.1 NAX speculative verification." width="900">
  </picture>
</p>

- **Bounded selective MoE residency**: SafeTensors shards are `mmap`-ed read-only without eagerly loading experts. A ~0.8 ms Metal router pass selects `top_k` experts per layer and prefetches only misses into a hard-capped Ghost-LFU-SLRU GPU slab pool while attention and shared FFNs run in parallel. Swap stays at `0 B` across every tested budget and context length.
- **Persistent zero-RAM SSD prefix cache (`IRXKV001`)**: Full decoder state (attention KV, INT8 KV scales, DeltaNet/GDN/GDP/conv recurrence, DeepSeek MLA/indexer/Engram history, and MTP state) is serialized asynchronously to `~/.cache/inferrax/kv-cache` (`0o600` files, atomic rename, hardware `aarch64` CRC32C checksums, hard LRU disk cap defaulting to `32g`). Boot scans headers only (`0 B` payload RAM read); matching prefixes load lazily on demand across sessions and server restarts with 100% bit-exact greedy parity. Corrupt or truncated files unlink and fall back transparently to prefill.
- **Pre-packed `.rax` checkpoints & native HF Hub client**: 256-byte-aligned pre-quantized single-file or sharded `.rax` archives with embedded config/tokenizer/vision metadata and SHA-256 checksums, plus a pure-Rust TLS Hugging Face Hub client (`Range` resume, `--offline`, LFS/multipart `push`).
- **Agent harnesses & endpoints**: OpenAI (`/v1/chat/completions`, `/v1/responses`, `/v1/completions`), Anthropic (`/v1/messages`, `/v1/messages/count_tokens`), `/health`, loopback-only `POST /v1/cache/clear`, native float ViT + 3D MRoPE image input (Qwen4/Qwen3.5), and `launch` integration for `xerxes`, `hermes`, `claude`, `codex`, and `opencode`.

## Persistent SSD prefix cache

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/bench-ssd-cache-dark.png">
    <img src="docs/bench-ssd-cache-light.png" alt="Cross-restart SSD prefix cache TTFT comparison on DeepSeek-V4.1 763B, Muse Glimmer 1.5 30B, Qwen4-35B-A3B, and Inkling-2-Mini." width="900">
  </picture>
</p>

Measured across a full process restart (`--prefix-cache-entries 0`, Server #1 prefills and exits, Server #2 starts fresh with `disk_bytes_read = 0` and `ram_entries = 0`, `0 B` swap):

| Model | Restored Prefix | Cold TTFT | SSD-Hit TTFT | Speedup | Parity |
| --- | ---: | ---: | ---: | ---: | --- |
| DeepSeek-V4.1 763B (1.4-bit) | 25,308 tok | 71.97 s | **3.72 s** | **19.3×** | Bit-exact |
| Muse Glimmer 1.5 30B | 24,296 tok | 29.84 s | **0.65 s** | **45.6×** | Bit-exact |
| DeepSeek-V4.1 763B (1.4-bit) | 6,245 tok | 15.63 s | **1.60 s** | **9.8×** | Bit-exact |
| Muse Glimmer 1.5 30B | 5,883 tok | 6.99 s | **0.43 s** | **16.2×** | Bit-exact |
| Qwen4-35B-A3B (cross-session) | 6,979 tok | 4.54 s | **1.05 s** | **4.3×** | Bit-exact |
| Inkling-2-Mini | 6,787 tok | 4.33 s | **1.41 s** | **3.1×** | Bit-exact |

Flags: `--prefix-cache-dir <PATH>`, `--prefix-cache-disk-size <SIZE>` (default `32g`, `0` disables), `--no-disk-cache`, `--prefix-cache-entries <N>` (`0` for pure zero-RAM SSD).

## Benchmarks

Measured on **Apple M5 Max** (40-core GPU, 18-core CPU, 64 GiB unified memory, macOS 27.3, Metal 4.1), release builds, greedy decoding, Mach `phys_footprint` peak memory. Complete tables, KLD methodology, and reproduction commands are in **[BENCHMARKS.md](BENCHMARKS.md)**.

### DeepSeek-V4.1 (763B, 384 experts) in 64 GiB RAM

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/bench-deepseek-dark.png">
    <img src="docs/bench-deepseek-light.png" alt="DeepSeek-V4.1 763B decode and single-pass Metal 4.1 NAX prefill throughput on a 64 GiB Apple M5 Max." width="900">
  </picture>
</p>

Runs all 384 routed experts on a 64 GiB Mac with `0 B` swap using SSD-streamed Engram tables, bounded SLRU slabs, single-pass NAX prefill, and adaptive DSpark MTP (`64/64` bit-exact parity across Metal 4.1 and Metal 3.2):

- **1.4-bit JANGHT** (`94.6 GiB` backbone + `189.1 GiB` SSD FP8 Engram): **`36.7 tok/s`** INT8 KV / **`35.4 tok/s`** FP16 KV (`bench-decode`), **`24.9` cold / `29.8 tok/s` warm** live `serve`, **`352` / `362` / `460 tok/s`** 4K/16K/32K Needle prefill.
- **3-bit affine** (`355 GiB` total): **`230` / `448` / `503 tok/s`** single-pass NAX 4K/16K/32K Needle prefill (`5.1×–6.4×` faster than multi-pass, `18.5 GiB` peak at 32K), **`8.2` cold / `10.6 tok/s` warm** decode (`144 tok/s` PP in `16.7 GiB` under `--expert-cap 12g`).

### Muse Glimmer 1.5 30B (30 tokens to 131K)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/bench-muse-dark.png">
    <img src="docs/bench-muse-light.png" alt="Muse Glimmer 1.5 30B prefill and decode throughput from 30 tokens to 131K context." width="900">
  </picture>
</p>

- **Prefill (30 tok → 131K)**: **`371` / `1,188` / `1,109` / `1,018` / `898` / `770 tok/s`** plain FP16; **`324` / `1,149` / `1,106` / `973` / `875` / `745 tok/s`** with DFlash2 (`+19%` to `+53%` faster than Apple MLX 0.32.5 NAX + DFlash2).
- **Decode (30 tok → 131K)**: **`85.9` / `87.5` / `87.2` / `79.2` / `78.0` / `68.7 tok/s`** with DFlash2 (`+18%` to `+73%` faster, `0.00001` FP16 / `0.00016` INT8 decode KLD, 100% bit-exact Plain == DFlash2 parity, `0 B` swap; `17.3 GiB` at 131K with INT8 KV).

### Qwen4-35B-A3B, Inkling-2-Mini & Mistral 5 95B-A7B

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/bench-qwen4-dark.png">
    <img src="docs/bench-qwen4-light.png" alt="Qwen4-35B-A3B short decode and 4K to 113K prefill and decode scaling." width="900">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/bench-inkling2-dark.png">
    <img src="docs/bench-inkling2-light.png" alt="Inkling-2-Mini decode throughput, 16K TTFT, and peak memory comparison." width="900">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/bench-mistral5-dark.png">
    <img src="docs/bench-mistral5-light.png" alt="Mistral 5 95B-A7B bounded residency memory comparison and 4K to 104K prefill throughput." width="900">
  </picture>
</p>

- **Qwen4-35B-A3B**: **`320.6 tok/s`** INT8 KV + DFlash2 (`288.0 tok/s` FP16, `0.22 s` boot vs `16.7–24.6 s` LM Studio), **`5,771 pp`** at 61K (`10.6 s` TTFT), **`5,014 pp`** at 113K (`22.6 s` TTFT); **`0.31 s`** warm mean TTFT on 4×16K simultaneous bursts (`110.6 tok/s` agg); tight `4 GB` / `8 GB` expert caps hold `31–32` / `47–49 tok/s` in `8.0–13.0 GiB` with `0 B` swap.
- **Inkling-2-Mini**: **`207.0 tok/s`** short / **`168.4 tok/s`** @ 4K (`1.26 s` TTFT) / **`150.0 tok/s`** @ 16K (`5.27 s` TTFT) with branching-tree DFlash2 (`4.76×` Apple MLX, `3.58×` LM Studio); **`148.1 tok/s`** with `0.43 s` boot via native DSpark; `0.00235` KLD (`100.0%` Top-1).
- **Mistral 5 95B-A7B**: **`91.1 tok/s`** in **`23.19 GiB`** (`19 GiB` cap, fits 32–36 GiB Macs) and **`160.1 tok/s`** in **`24.95 GiB`** (`28 GiB` cap, `2.72×` Apple MLX at `42.6 GiB` + `5.2 GiB` swap), flat **`1,437–1,585 tok/s`** prefill to `104K`.

### On-load quantization fidelity (`Qwen3.5-9B-BF16` vs Apple MLX BF16)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/kld-summary-dark.png">
    <img src="docs/kld-summary-light.png" alt="Full-vocabulary KL divergence Pareto curve and exact metrics on Qwen3.5-9B-BF16 plus cross-engine 4-bit fidelity." width="900">
  </picture>
</p>

## Telemetry HUD

`inferrax serve` renders a live terminal telemetry HUD (`--plain` for scrolling logs):

<p align="center">
  <img src="docs/hud-dark.gif" alt="Live terminal telemetry HUD in inferrax serve." width="820">
</p>

## Supported architectures

| Architecture | Execution path | Context, vision & speculation |
| --- | --- | --- |
| **DeepSeek-V4.1 & V3 / V3.2 / V4** (`deepseek_v41*`, `deepseek_v3*`) | 4-stream mHC, MLA + softmax-pooled compressed KV, 2-level DSA indexer, SSD-streamed 4-bit/FP8 Engram, single-pass NAX prefill, 3-bit affine + 1–2.5-bit JANGT/JANGH + 6-bit affine | Up to **1M** config limit (tested to 32K Needle); FP16 & INT8 KV; native 3-stage **DSpark MTP** (`confidence_head`); persistent SSD prefix cache |
| **Muse Glimmer 1.0 & 1.5** (`muse_glimmer*`) | Modular `ops` layer, single-CB decode (`1 wait/tok`), SmoothQuant W4I8 + BM=32 HYB NAX prefill, sliding + global attention | Up to **131K**; FP16 & INT8 KV; **DFlash2** (`block_size=16`) & DFlash1; persistent SSD prefix cache |
| **Inkling-2 & Inkling-2-Mini** (`inkling2*`, `inkling2_loop*`) | Modular `ops` layer (`OpsTape`), 3-pass looped core, NVFP4 + MXFP8 + Affine4 MoE, sliding + global banded rel-bias attention, short convs, AttentionResidual | Up to **131K**; FP16 & INT8 KV; branching-tree **DFlash2** & native 8-token **DSpark/MTP**; persistent SSD prefix cache |
| **Mistral Large 5** (`mistral_large5`) | Metal 4.1 NAX & Metal 3 prefill/decode, 3-stream residual, multi-step GDP, sparse-indexer MQA, bounded SLRU MoE | Up to **131K**; native **MTP**; persistent SSD prefix cache |
| **Qwen4 MoE** (`qwen4_moe_text`) | 4-stream hyperconnections, sharded n-gram PLE, hybrid GatedDeltaNet + GQA, hit/miss GPU-I/O MoE overlap | Up to **1M** via **Sparse QSA**; FP16 & INT8 KV; **native ViT + 3D MRoPE**; **DFlash2** & native **MTP**; persistent SSD prefix cache |
| **Qwen3.5 / Qwen3-Next** (`qwen3_5*`, `qwen3_next`) | Metal 4.1 single-CB execution (BF16, 8-bit, 4-bit, Walsh-Hadamard 2-bit NAX prefill) | Dense & hybrid MoE; **native ViT + 3D MRoPE**; persistent SSD prefix cache |

## Repository layout

- `src/kv_store.rs` — zero-RAM lazy-loaded `IRXKV001` persistent SSD prefix cache (hardware CRC32C, atomic `0o600` writer, global LRU disk cap, multi-process reconciliation).
- `src/ops.rs`, `native/ops.{metal,inc}` — shared Metal 4.1 `MTL4` auto-hazard GPU primitives (`OpsTape`: norms, short convs, AttentionResidual, NAX FlashAttention, SmoothQuant W4I8, multi-proj, MoE).
- `src/deepseek.rs`, `native/deepseek.{metal,inc}` — DeepSeek-V4.1 (763B) & V3/V3.2/V4 decoder, SSD Engram reader, single-pass NAX prefill, JANGT/JANGH + 3-bit + 6-bit kernels, native DSpark MTP.
- `src/muse_glimmer.rs`, `src/inkling2.rs`, `src/mistral5.rs`, `src/qwen4.rs`, `src/qwen35.rs`, `src/decoder.rs` — model execution graphs and complete SSD state codecs.
- `src/dflash2.rs`, `src/dspark.rs`, `native/dflash2.{metal,inc}` — DFlash2 tree speculation (adaptive Dinkelbach depth) and native DSpark/MTP drafter.
- `src/quant.rs`, `native/quant.{metal,inc}` — 12-format weight quantization, dynamic activation quant, Metal 4.1 NAX and 4-row SIMD kernels.
- `src/vision.rs`, `native/vision.{metal,m}` — Apple `ImageIO`/`CoreGraphics` image decode, single-CB Metal ViT encoder, 3D interleaved MRoPE.
- `src/experts.rs`, `src/checkpoint.rs` — read-only mmap SafeTensors loader, content-sampled `kv_fingerprint`, on-load requantization, Ghost-LFU-SLRU GPU slab pool.
- `src/scheduler.rs`, `vendor/surgecore/` — continuous batching, two-tier RAM + SSD prefix caching with multimodal hashing, cold burst coalescing, speculative verification.
- `src/rax.rs`, `src/hf.rs`, `src/harness.rs`, `src/cli.rs`, `src/server.rs`, `src/ui.rs` — `.rax` archive format, pure-Rust HF Hub client, agent CLI launchers, OpenAI/Anthropic HTTP/SSE server, telemetry HUD.

## Build & test

```bash
cargo test --release --locked -p surgecore                  # Scheduler core (52 tests)
cargo test --release --locked --workspace                   # Metal 4.1 suite (387 tests)
EMLX_METAL_VERSION=3 cargo test --release --locked --workspace  # Metal 3.2 suite (387 tests)
```

## License

MIT — see [LICENSE](LICENSE) (and [vendor/surgecore/README.md](vendor/surgecore/README.md) for the vendored scheduler crate).
