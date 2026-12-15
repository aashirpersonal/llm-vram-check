#!/usr/bin/env node
/**
 * llm-vram-check — Zero-dependency CLI to inspect any Hugging Face model's
 * exact VRAM & KV-cache requirements (Full GQA, Hybrid SWA, and DeepSeek MLA).
 *
 * MIT License — Built by SeeingML (https://seeingml.com)
 * Full 11-engine multi-GPU Rig Simulator: https://seeingml.com/tools/llm-rig-lab/
 */

const QUANT_BPW = [
  ["FP16", 16.0],
  ["FP8", 8.25],
  ["Q8_0", 8.5],
  ["Q6_K", 6.56],
  ["Q5_K_M", 5.68],
  ["Q4_K_M", 4.85],
  ["Q3_K_M", 3.9],
  ["Q2_K", 3.0],
];

const KV_BYTES = { fp16: 2.0, fp8: 1.0, q8: 1.06, q4: 0.56 };

const GPUS = [
  { name: "8GB GPU", vram: 8 },
  { name: "12GB GPU", vram: 12 },
  { name: "16GB (4060 Ti/5060 Ti)", vram: 16 },
  { name: "24GB (RTX 3090/4090)", vram: 24 },
  { name: "32GB (RTX 5090)", vram: 32 },
  { name: "48GB (Dual 3090 / A6000)", vram: 48 },
  { name: "64GB Mac (Unified ~48GB)", vram: 48 },
  { name: "80GB (A100/H100)", vram: 80 },
  { name: "128GB Mac / DGX Spark", vram: 96 },
  { name: "192GB+ Multi-GPU / Ultra", vram: 192 },
];

function parseArgs(argv) {
  const args = { repo: null, ctx: 8192, kv: "fp16", batch: 1, gpu: null, json: false, help: false };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "-h" || a === "--help") args.help = true;
    else if (a === "--json") args.json = true;
    else if (a === "--ctx" || a === "-c") args.ctx = Number(argv[++i]);
    else if (a === "--kv") args.kv = String(argv[++i] || "fp16").toLowerCase();
    else if (a === "--batch" || a === "-b") args.batch = Number(argv[++i]);
    else if (a === "--gpu" || a === "-g") args.gpu = Number(argv[++i]);
    else if (!a.startsWith("-") && !args.repo) args.repo = a;
  }
  return args;
}

function usage() {
  console.log(`llm-vram-check — Instant Local LLM VRAM & KV-Cache Estimator (MIT)

Usage:
  npx llm-vram-check <huggingface-repo-id> [options]

Examples:
  npx llm-vram-check Qwen/Qwen2.5-32B-Instruct
  npx llm-vram-check deepseek-ai/DeepSeek-R1 --ctx 131072 --kv q4
  npx llm-vram-check unsloth/gemma-3-27b-it --ctx 32768 --gpu 24

Options:
  --ctx, -c <tokens>   Context window length (default: 8192)
  --kv <precision>     KV cache precision: fp16 | fp8 | q8 | q4 (default: fp16)
  --batch, -b <num>    Concurrent batch size (default: 1)
  --gpu, -g <gb>       Highlight fits for your specific GPU VRAM in GB
  --json               Output machine-readable JSON
  --help, -h           Show this help

Full 11-engine multi-GPU Rig Simulator & VPS vs. Buy math:
  https://seeingml.com/tools/llm-rig-lab/`);
}

async function fetchJson(url) {
  const headers = { "User-Agent": "llm-vram-check/0.1.0 (https://seeingml.com)" };
  if (process.env.HF_TOKEN) headers["Authorization"] = `Bearer ${process.env.HF_TOKEN}`;
  const res = await fetch(url, { headers });
  if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${url}`);
  return res.json();
}

function parseParamsFromName(repoId) {
  const m = repoId.match(/(\d+(?:\.\d+)?)\s*[bB](?:\b|[-_])/);
  return m ? parseFloat(m[1]) : null;
}

function estimateParamsFromConfig(cfg) {
  const h = cfg.hidden_size;
  const L = cfg.num_hidden_layers;
  const inter = cfg.intermediate_size || cfg.moe_intermediate_size || (h ? h * 4 : null);
  const vocab = cfg.vocab_size || 128000;
  if (!h || !L) return null;
  const nExperts = cfg.num_local_experts || cfg.n_routed_experts || 1;
  const embed = 2 * vocab * h;
  const attnPerLayer = 4 * h * h;
  const mlpPerLayer = 3 * h * inter * nExperts;
  return (embed + L * (attnPerLayer + mlpPerLayer)) / 1e9;
}

function detectArchitecture(cfg) {
  const tc = cfg.text_config || cfg;
  const layers = tc.num_hidden_layers || tc.n_layer || 32;
  const hidden = tc.hidden_size || tc.n_embd || 4096;
  const heads = tc.num_attention_heads || tc.n_head || 32;
  const kvHeads = tc.num_key_value_heads || heads;
  const headDim = tc.head_dim || Math.floor(hidden / heads);

  // Detect DeepSeek MLA
  if (tc.kv_lora_rank && tc.qk_rope_head_dim) {
    return {
      attnType: "MLA",
      layers,
      kvHeads: 1,
      headDim: tc.kv_lora_rank + tc.qk_rope_head_dim,
      swaWindow: null,
      globalLayers: layers,
    };
  }

  // Detect Hybrid Sliding Window Attention (e.g. Gemma 3 5:1 SWA)
  const swa = tc.sliding_window;
  const pattern = tc.sliding_window_pattern || (tc.layer_types ? null : null);
  if (swa && Array.isArray(tc.layer_types)) {
    const globalLayers = tc.layer_types.filter((t) => t === "full_attention").length;
    if (globalLayers > 0 && globalLayers < layers) {
      return { attnType: "Hybrid SWA", layers, kvHeads, headDim, swaWindow: swa, globalLayers };
    }
  } else if (swa && pattern && pattern > 1) {
    const globalLayers = Math.max(1, Math.floor(layers / pattern));
    return { attnType: `Hybrid SWA (${pattern - 1}:1)`, layers, kvHeads, headDim, swaWindow: swa, globalLayers };
  } else if (swa && (cfg.model_type === "gemma3" || tc.model_type === "gemma3_text")) {
    const globalLayers = Math.max(1, Math.floor(layers / 6));
    return { attnType: "Hybrid SWA (5:1)", layers, kvHeads, headDim, swaWindow: swa, globalLayers };
  }

  const attnType = kvHeads === 1 ? "MQA" : kvHeads < heads ? "GQA" : "MHA";
  return { attnType, layers, kvHeads, headDim, swaWindow: null, globalLayers: layers };
}

function calcKvGb(arch, ctx, kvPrecision, batch) {
  const b = KV_BYTES[kvPrecision] ?? 2.0;
  let bytes;
  if (arch.attnType === "MLA") {
    bytes = arch.layers * arch.headDim * ctx * batch * b;
  } else if (arch.swaWindow) {
    const localLayers = arch.layers - arch.globalLayers;
    const localCtx = Math.min(ctx, arch.swaWindow);
    bytes =
      2 * arch.globalLayers * arch.kvHeads * arch.headDim * ctx * batch * b +
      2 * localLayers * arch.kvHeads * arch.headDim * localCtx * batch * b;
  } else {
    bytes = 2 * arch.layers * arch.kvHeads * arch.headDim * ctx * batch * b;
  }
  return bytes / 1e9;
}

function recommendGpu(totalGb) {
  const hit = GPUS.find((g) => totalGb <= g.vram * 0.94);
  return hit ? hit.name : `Multi-GPU (${Math.ceil(totalGb / 80)}x 80GB+)`;
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (args.help || !args.repo) {
    usage();
    process.exit(args.help ? 0 : 1);
  }
  if (!KV_BYTES[args.kv]) {
    console.error(`Invalid --kv precision "${args.kv}". Use: fp16, fp8, q8, q4`);
    process.exit(1);
  }

  const repo = args.repo.replace(/^https?:\/\/huggingface\.co\//, "").replace(/\/+$/, "");
  let cfg, meta = null;
  try {
    cfg = await fetchJson(`https://huggingface.co/${repo}/raw/main/config.json`);
  } catch (err) {
    console.error(`Failed to load config.json for "${repo}": ${err.message}`);
    console.error(`Tip: For gated repos (e.g. Llama), set HF_TOKEN=... or use an ungated mirror.`);
    process.exit(1);
  }
  try {
    meta = await fetchJson(`https://huggingface.co/api/models/${repo}`);
  } catch {}

  const arch = detectArchitecture(cfg);
  let paramsB = null;
  if (meta?.safetensors?.total) paramsB = meta.safetensors.total / 1e9;
  if (!paramsB) paramsB = parseParamsFromName(repo) || estimateParamsFromConfig(cfg.text_config || cfg);
  if (!paramsB) {
    console.error("Could not determine total parameter count from Hugging Face metadata or config.json.");
    process.exit(1);
  }

  const kvGb = calcKvGb(arch, args.ctx, args.kv, args.batch);
  const overheadGb = 0.8 + 0.015 * (args.ctx / 1024) * args.batch;

  const rows = QUANT_BPW.map(([quant, bpw]) => {
    const weightsGb = (paramsB * bpw) / 8.0;
    const totalGb = weightsGb + kvGb + overheadGb;
    const fitsUser = args.gpu ? (totalGb <= args.gpu * 0.94 ? "FITS" : "SPILL") : null;
    return {
      quant,
      bpw,
      weights_gb: Number(weightsGb.toFixed(2)),
      kv_cache_gb: Number(kvGb.toFixed(2)),
      overhead_gb: Number(overheadGb.toFixed(2)),
      total_vram_gb: Number(totalGb.toFixed(2)),
      min_hardware: recommendGpu(totalGb),
      ...(fitsUser ? { user_gpu_status: fitsUser } : {}),
    };
  });

  if (args.json) {
    console.log(JSON.stringify({ repo, params_b: Number(paramsB.toFixed(2)), architecture: arch, context: args.ctx, kv_precision: args.kv, batch: args.batch, results: rows, simulator_url: "https://seeingml.com/tools/llm-rig-lab/" }, null, 2));
    return;
  }

  console.log(`\nModel:   ${repo} (~${paramsB.toFixed(1)}B params)`);
  console.log(`Attn:    ${arch.attnType} (${arch.layers} layers, ${arch.kvHeads} KV heads, head_dim=${arch.headDim}${arch.swaWindow ? `, SWA=${arch.swaWindow}` : ""})`);
  console.log(`Config:  context=${args.ctx.toLocaleString()} tokens | KV=${args.kv.toUpperCase()} | batch=${args.batch}${args.gpu ? ` | target GPU=${args.gpu} GB` : ""}\n`);

  const hdr = `${"Quant".padEnd(8)} ${"Weights".padStart(9)} ${"KV Cache".padStart(10)} ${"Overhead".padStart(10)} ${"Total VRAM".padStart(12)}  ${args.gpu ? `${`${args.gpu}GB?`.padEnd(7)} ` : ""}Recommended Hardware`;
  console.log(hdr);
  console.log("-".repeat(hdr.length + 12));
  for (const r of rows) {
    const fitCol = args.gpu ? `${(r.user_gpu_status === "FITS" ? "YES" : "NO").padEnd(7)} ` : "";
    console.log(
      `${r.quant.padEnd(8)} ${(r.weights_gb.toFixed(2) + " GB").padStart(9)} ${(r.kv_cache_gb.toFixed(2) + " GB").padStart(10)} ${(r.overhead_gb.toFixed(2) + " GB").padStart(10)} ${(r.total_vram_gb.toFixed(2) + " GB").padStart(12)}  ${fitCol}${r.min_hardware}`
    );
  }
  console.log(`\nInteractive 11-engine multi-GPU Rig Lab, CLI flags & VPS vs. Buy math:\n  https://seeingml.com/tools/llm-rig-lab/\n`);
}

main();
