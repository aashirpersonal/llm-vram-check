# `llm-vram-check`

**Zero-dependency CLI** (available for both **Node.js / `npx`** and **Python / `pip`**) that fetches any Hugging Face model's live `config.json` (or inspects a local `--config` offline) and calculates calibrated **VRAM & KV-cache memory in GiB** across modern quantization levels (`FP16`, `FP8`, `Q8_0` through `Q4_K_M`, `NVFP4`, `MXFP4`, `Q3_K_M`, `Q2_K`, and `IQ2_S`).

Automatically detects modern 2026 attention and state architectures so long-context estimates match real hardware:
- **Full GQA / MHA / MQA** (`Llama 3`, `Qwen 2.5 / Qwen 3`, `Mistral`)
- **Hybrid Sliding Window Attention & Cross-Layer KV Sharing** (`Gemma 3` 5:1 SWA, `Gemma 4` asymmetric global head_dim + `num_kv_shared_layers`)
- **Chunked iRoPE Attention** (`Llama 4` `no_rope_layers` + `attention_chunk_size`)
- **Hybrid SSM / Mamba-2 / Gated DeltaNet / KDA** (`Qwen3-Next`, `Qwen3.5`, `Nemotron-H`, `Granite 4 H`, `Jamba`, `Kimi Linear` with O(1) recurrent state)
- **Multi-Head Latent Attention (MLA / NoPE MLA) & DSA/QSA Sparse Indexer** (`DeepSeek-V3`, `DeepSeek-R1`, `Kimi K2`, `GLM-5`)
- **Cross-Layer Sparse KV (CSA2)** (`DeepSeek-V4.1` pooled MXFP4 latent cache + local SWA)

> **Need mixed multi-GPU splits, 11-engine speed comparison (`llama.cpp`, `Ollama`, `ik_llama.cpp`, `MLX`, `ExLlamaV3`, `Strata`, `Basalt`, `vLLM`, `SGLang`, `TensorRT-LLM`), DFlash2/MTP benchmarks, 1-click CLI flags, or 24/7 Cloud VPS vs. Buy math?**
> Use the free zero-signup browser tools on **[SeeingML LLM Rig Lab](https://seeingml.com/tools/llm-rig-lab/)** and **[SeeingML LLM VRAM Calculator](https://seeingml.com/tools/llm-vram-calculator/)**.

---

## Quick Start

### Node.js (`npx`)
```bash
npx llm-vram-check Qwen/Qwen2.5-32B-Instruct
npx llm-vram-check deepseek-ai/DeepSeek-R1 --ctx 131072 --kv q4
npx llm-vram-check unsloth/gemma-3-27b-it --ctx 32768 --gpu 24
npx llm-vram-check Qwen/Qwen3-30B-A3B --ctx 65536 --runtime serving
npx llm-vram-check --config ./config.json --params 35 --ctx 32768
```

### Python (`pip`)
```bash
pip install -U llm-vram-check
llm-vram-check Qwen/Qwen2.5-32B-Instruct --ctx 32768 --kv q8
llm-vram-check deepseek-ai/DeepSeek-R1 --ctx 131072 --kv q4 --json
llm-vram-check --config ./config.json --gpu 24 --runtime local
```

For gated Hugging Face repositories, export `HF_TOKEN=hf_...` before running, or pass `--config ./config.json`.

---

## Options

| Flag | Description | Default |
|---|---|---|
| `--ctx`, `-c` | Context window length in tokens | `8192` |
| `--kv` | KV cache precision (`fp16`, `fp8`, `q8`, `q4`) | `fp16` |
| `--batch`, `-b` | Concurrent batch size | `1` |
| `--gpu`, `-g` | Your GPU VRAM in GiB (adds `YES`/`NO` fit column) | `none` |
| `--runtime`, `-r` | Runtime overhead profile (`local`, `serving`, `unified`) | `local` |
| `--config` | Inspect a local `config.json` file offline (no network) | `none` |
| `--params` | Override total parameter count in billions (e.g. `35`) | auto |
| `--json` | Emit machine-readable JSON output | `false` |
| `--version`, `-v` | Show CLI version | - |

---

## What's New in `v0.2.0`
Synced with SeeingML's December 2026 calibrated inference physics engine:
- **Exact Binary GiB Units (`1024^3`)**: Matches `nvidia-smi` and SeeingML's calibrated VRAM engine instead of decimal GB.
- **2026 Architecture Coverage**: Added CSA2 cross-layer sparse KV (`DeepSeek-V4.1`), DSA/QSA FP8 sparse attention indexer, NoPE MLA, Hybrid SSM/Mamba-2/DeltaNet/KDA O(1) recurrent state (`Qwen3.5`, `Nemotron-H`), Gemma 4 cross-layer KV sharing + asymmetric global attention dims, and Llama 4 chunked iRoPE.
- **Calibrated Quantization & Overhead**: Added `NVFP4` (4.5 bpw), `MXFP4` (4.25 bpw), and `IQ2_S` (2.9 bpw); calibrated `FP8` (8.0), `Q6_K` (6.6), `Q5_K_M` (5.7), and `Q2_K` (3.1); added SeeingML's low-bit GGUF embedding floor for large-vocab small models; replaced linear overhead guess with chunked compute scratch + `--runtime local|serving|unified`.
- **Late-2026 Hardware Ladder**: Updated GPU and unified-memory recommendations from `RTX 2060 6GB` / `RTX 2080 8GB` up through `RTX 5090`, `Radeon AI PRO R9700`, `Arc Pro B70`, `RTX PRO 6000 96GB`, `DGX Spark`, `Strix Halo`, and `Mac Studio M5 Ultra 256GB/512GB`.
- **100% Node.js & Python Parity + Offline Mode**: Identical JSON schema, parameter fallback, rounding, and new `--config` / `--params` / `--version` flags.

---

## Visual Guides & Interactive Browser Companions (Free, No Login)
- **[SeeingML LLM Rig Lab](https://seeingml.com/tools/llm-rig-lab/)**: 150+ models, 125+ GPUs/Macs, heterogeneous multi-GPU splits, PCIe/OCuLink clamping, 11 inference engines & 24/7 VPS vs. Buy payback curves.
- **[SeeingML LLM VRAM Calculator](https://seeingml.com/tools/llm-vram-calculator/)**: Paste any Hugging Face repo for inference, LoRA, QLoRA, and ZeRO/FSDP training memory.
- **[KV Cache & Context Window Explained Visually](https://seeingml.com/learn/kv-cache-context-window/)**
- **[LLM Quantization Explained Visually](https://seeingml.com/learn/llm-quantization/)**
- **[GPU Offloading & Parallelism Explained Visually](https://seeingml.com/learn/gpu-offloading-parallelism/)**

## License
MIT © 2026 Muhammad Aashir Irshad ([SeeingML](https://seeingml.com))
