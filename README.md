# `llm-vram-check`

**Zero-dependency CLI** (available for both **Node.js / `npx`** and **Python / `pip`**) that fetches any Hugging Face model's live `config.json` and calculates exact **VRAM & KV-cache memory** across quantization levels (`FP16` down to `Q2_K`).

Automatically detects modern attention architectures so your long-context numbers aren't wrong by 5×:
- **Full GQA / MHA / MQA** (`Llama 3`, `Qwen 2.5 / Qwen 3`, `Mistral`)
- **Hybrid Sliding Window Attention (5:1 SWA)** (`Gemma 3`)
- **Multi-Head Latent Attention (MLA)** (`DeepSeek-V3`, `DeepSeek-R1`)

> **Need mixed multi-GPU splits, 11-engine speed comparison (`llama.cpp`, `Ollama`, `ik_llama.cpp`, `MLX`, `ExLlamaV3`, `Strata`, `vLLM`, `SGLang`, `TensorRT-LLM`), 1-click CLI commands, or 24/7 Cloud VPS vs. Buy math?**
> Use the free zero-signup browser tools on **[SeeingML LLM Rig Lab](https://seeingml.com/tools/llm-rig-lab/)** and **[SeeingML LLM VRAM Calculator](https://seeingml.com/tools/llm-vram-calculator/)**.

---

## Quick Start

### Node.js (`npx`)
```bash
npx llm-vram-check Qwen/Qwen2.5-32B-Instruct
npx llm-vram-check deepseek-ai/DeepSeek-R1 --ctx 131072 --kv q4
npx llm-vram-check unsloth/gemma-3-27b-it --ctx 131072 --gpu 24
```

### Python (`pip`)
```bash
pip install llm-vram-check
llm-vram-check Qwen/Qwen2.5-32B-Instruct --ctx 32768 --kv q8
llm-vram-check deepseek-ai/DeepSeek-R1 --ctx 131072 --kv q4 --json
```

For gated Hugging Face repositories, export `HF_TOKEN=hf_...` before running.

---

## Options

| Flag | Description | Default |
|---|---|---|
| `--ctx`, `-c` | Context window length in tokens | `8192` |
| `--kv` | KV cache precision (`fp16`, `fp8`, `q8`, `q4`) | `fp16` |
| `--batch`, `-b` | Concurrent batch size | `1` |
| `--gpu`, `-g` | Your GPU VRAM in GB (adds `YES`/`NO` fit column) | — |
| `--json` | Emit machine-readable JSON output | `false` |

---

## Visual Guides & Interactive Browser Companions (Free, No Login)
- **[SeeingML LLM Rig Lab](https://seeingml.com/tools/llm-rig-lab/)** — 150+ models, 125 GPUs/Macs, heterogeneous multi-GPU splits, PCIe/OCuLink clamping, 11 inference engines & 24/7 VPS vs. Buy payback curves.
- **[SeeingML LLM VRAM Calculator](https://seeingml.com/tools/llm-vram-calculator/)** — Paste any Hugging Face repo for inference, LoRA, QLoRA, and ZeRO/FSDP training memory.
- **[KV Cache & Context Window Explained Visually](https://seeingml.com/learn/kv-cache-context-window/)**
- **[LLM Quantization Explained Visually](https://seeingml.com/learn/llm-quantization/)**
- **[GPU Offloading & Parallelism Explained Visually](https://seeingml.com/learn/gpu-offloading-parallelism/)**

## License
MIT © 2026 Muhammad Aashir Irshad ([SeeingML](https://seeingml.com))
