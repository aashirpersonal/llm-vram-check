#!/usr/bin/env node
/**
 * llm-vram-check - Zero-dependency CLI to inspect any Hugging Face model's
 * calibrated VRAM & KV-cache requirements (GQA, Hybrid SWA, Gemma 4 KV Sharing,
 * Llama 4 iRoPE, Hybrid SSM/DeltaNet, DeepSeek MLA/DSA, and CSA2 Sparse KV).
 *
 * MIT License - Built by SeeingML (https://seeingml.com)
 * Full 11-engine multi-GPU Rig Simulator: https://seeingml.com/tools/llm-rig-lab/
 */

import fs from "node:fs";

const VERSION = "0.2.0";
const GIB = 1024 ** 3;

// Calibrated quantization table synced with SeeingML (seeingml.com/tools/llm-vram-calculator/)
const QUANT_BPW = [
  ["FP16", 16.0],
  ["FP8", 8.0],
  ["Q8_0", 8.5],
  ["Q6_K", 6.6],
  ["Q5_K_M", 5.7],
  ["Q4_K_M", 4.85],
  ["NVFP4", 4.5],
  ["MXFP4", 4.25],
  ["Q3_K_M", 3.9],
  ["Q2_K", 3.1],
  ["IQ2_S", 2.9],
];

const LOW_BIT_GGUF = new Set(["Q4_K_M", "Q3_K_M", "Q2_K", "IQ2_S"]);
const KV_BYTES = { fp16: 2.0, fp8: 1.0, q8: 1.06, q4: 0.56 };
const RUNTIMES = {
  local: { baseContext: 0.45, perLayer: 0.008 },
  serving: { baseContext: 0.85, perLayer: 0.012 },
  unified: { baseContext: 0.35, perLayer: 0.008 },
};

// Late-2026 calibrated hardware recommendation ladder synced with SeeingML hardwareCatalog.ts
const GPUS = [
  { name: "6GB (RTX 2060 / Entry GPU)", vram: 6 },
  { name: "8GB (RTX 2080 / 4060 / 5060)", vram: 8 },
  { name: "12GB (RTX 3060 / 4070 / 5070)", vram: 12 },
  { name: "16GB (RTX 4060 Ti / 5060 Ti / 5070 Ti)", vram: 16 },
  { name: "24GB (RTX 3090 / 4090)", vram: 24 },
  { name: "32GB (RTX 5090 / R9700 / Arc Pro B70)", vram: 32 },
  { name: "48GB (Dual 3090 / A6000 / 64GB Mac)", vram: 48 },
  { name: "80GB (A100 / H100)", vram: 80 },
  { name: "96GB (RTX PRO 6000 / 128GB Mac)", vram: 96 },
  { name: "120GB (DGX Spark 128GB / Strix Halo 128GB)", vram: 120 },
  { name: "192GB (256GB Mac Ultra / 2x RTX PRO 6000)", vram: 192 },
  { name: "248GB (256GB Mac M5 Ultra tuned / 2x DGX Spark)", vram: 248 },
  { name: "384GB (512GB Mac M5 Ultra)", vram: 384 },
];

function round2(v) {
  return Math.floor(v * 100 + 0.5 + 1e-9) / 100;
}

function round3(v) {
  return Math.floor(v * 1000 + 0.5 + 1e-9) / 1000;
}

function posNum(v) {
  return typeof v === "number" && Number.isFinite(v) && v > 0 ? v : null;
}

function finiteNum(v) {
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

function normalizeRepoId(input) {
  let clean = String(input || "").trim();
  if (/^(https?:\/\/)?(www\.)?huggingface\.co\//i.test(clean)) {
    clean = clean.replace(/[?#].*$/, "");
    clean = clean.replace(/^(https?:\/\/)?(www\.)?huggingface\.co\//i, "");
    clean = clean.replace(/\/(blob|raw|tree|resolve)\/[^/]+(\/.*)?$/i, "");
    clean = clean.replace(/\/(discussions|community|commits|settings)(\/.*)?$/i, "");
  }
  clean = clean.replace(/\/config\.json$/i, "");
  return clean.replace(/^\/+|\/+$/g, "");
}

function parseArgs(argv) {
  const args = {
    repo: null,
    config: null,
    params: null,
    ctx: 8192,
    kv: "fp16",
    batch: 1,
    gpu: null,
    runtime: "local",
    json: false,
    help: false,
    version: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "-h" || a === "--help") args.help = true;
    else if (a === "-v" || a === "--version") args.version = true;
    else if (a === "--json") args.json = true;
    else if (a === "--config") args.config = argv[++i];
    else if (a === "--params") args.params = Number(argv[++i]);
    else if (a === "--ctx" || a === "-c") args.ctx = Number(argv[++i]);
    else if (a === "--kv") args.kv = String(argv[++i] || "fp16").toLowerCase();
    else if (a === "--batch" || a === "-b") args.batch = Number(argv[++i]);
    else if (a === "--gpu" || a === "-g") args.gpu = Number(argv[++i]);
    else if (a === "--runtime" || a === "-r") args.runtime = String(argv[++i] || "local").toLowerCase();
    else if (!a.startsWith("-") && !args.repo) args.repo = a;
  }
  return args;
}

function usage() {
  console.log(`llm-vram-check v${VERSION} - Calibrated Local LLM VRAM & KV-Cache Estimator (MIT)

Usage:
  npx llm-vram-check <huggingface-repo-id> [options]
  npx llm-vram-check --config ./config.json [options]

Examples:
  npx llm-vram-check Qwen/Qwen2.5-32B-Instruct
  npx llm-vram-check deepseek-ai/DeepSeek-R1 --ctx 131072 --kv q4
  npx llm-vram-check unsloth/gemma-3-27b-it --ctx 32768 --gpu 24
  npx llm-vram-check Qwen/Qwen3-30B-A3B --ctx 65536 --runtime serving

Options:
  --ctx, -c <tokens>     Context window length (default: 8192)
  --kv <precision>       KV cache precision: fp16 | fp8 | q8 | q4 (default: fp16)
  --batch, -b <num>      Concurrent batch size (default: 1)
  --gpu, -g <gb>         Highlight fits for your specific GPU VRAM in GiB
  --runtime, -r <mode>   Overhead profile: local | serving | unified (default: local)
  --config <path>        Inspect a local config.json file offline (no network)
  --params <billions>    Override total parameter count in billions (e.g. 35)
  --json                 Output machine-readable JSON
  --version, -v          Show version
  --help, -h             Show this help

Full 11-engine multi-GPU Rig Simulator, Strata MoE streaming & VPS vs. Buy math:
  https://seeingml.com/tools/llm-rig-lab/`);
}

async function fetchJson(url) {
  const headers = { "User-Agent": `llm-vram-check/${VERSION} (https://seeingml.com)` };
  if (process.env.HF_TOKEN) headers["Authorization"] = `Bearer ${process.env.HF_TOKEN}`;
  const res = await fetch(url, { headers });
  if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${url}`);
  return res.json();
}

function parseParamsFromName(repoId) {
  if (!repoId) return null;
  const m = repoId.match(/(?<![aA])(\d+(?:\.\d+)?)\s*[bB](?:\b|[-_])/);
  return m ? parseFloat(m[1]) : null;
}

function estimateParamsFromConfig(cfg) {
  const tc = cfg.text_config || cfg;
  const h = posNum(tc.hidden_size) ?? posNum(tc.n_embd) ?? posNum(cfg.hidden_size);
  const L = posNum(tc.num_hidden_layers) ?? posNum(tc.n_layer) ?? posNum(cfg.num_hidden_layers);
  if (!h || !L) return null;

  const heads = posNum(tc.num_attention_heads) ?? posNum(tc.n_head) ?? Math.max(8, Math.round(h / 128));
  const kvHeads = posNum(tc.num_key_value_heads) ?? posNum(tc.num_kv_heads) ?? heads;
  const headDim = posNum(tc.head_dim) ?? Math.max(32, Math.floor(h / heads));
  const vocab = posNum(tc.vocab_size) ?? posNum(cfg.vocab_size) ?? 128000;
  const tie = Boolean(tc.tie_word_embeddings ?? cfg.tie_word_embeddings);
  const inter = posNum(tc.intermediate_size) ?? posNum(tc.moe_intermediate_size) ?? h * 4;
  const nExperts =
    posNum(tc.num_local_experts) ??
    posNum(tc.n_routed_experts) ??
    posNum(tc.num_experts) ??
    posNum(tc.moe_num_experts) ??
    1;

  const embed = vocab * h * (tie ? 1 : 2);
  const qDim = heads * headDim;
  const kvDim = kvHeads * headDim;
  const attnPerLayer = h * qDim + 2 * h * kvDim + qDim * h;

  let mlpPerLayer;
  if (nExperts > 1) {
    const moeInter = posNum(tc.moe_intermediate_size) ?? inter;
    const sharedExperts = posNum(tc.n_shared_experts) ?? posNum(tc.num_shared_experts) ?? 0;
    const sharedInter = posNum(tc.shared_expert_intermediate_size) ?? sharedExperts * moeInter;
    mlpPerLayer = 3 * h * moeInter * nExperts + 3 * h * sharedInter;
  } else {
    mlpPerLayer = 3 * h * inter;
  }
  return (embed + L * (attnPerLayer + mlpPerLayer)) / 1e9;
}

function detectArchitecture(cfg) {
  const tc = cfg.text_config || cfg;
  const layers = Math.trunc(posNum(tc.num_hidden_layers) ?? posNum(tc.n_layer) ?? posNum(cfg.num_hidden_layers) ?? 32);
  const hidden = Math.trunc(posNum(tc.hidden_size) ?? posNum(tc.n_embd) ?? posNum(cfg.hidden_size) ?? 4096);
  const heads = Math.trunc(
    posNum(tc.num_attention_heads) ??
      posNum(tc.n_head) ??
      posNum(tc.num_heads) ??
      posNum(cfg.num_attention_heads) ??
      Math.max(8, Math.round(hidden / 128))
  );
  const kvHeads = Math.trunc(
    posNum(tc.num_key_value_heads) ??
      posNum(tc.num_kv_heads) ??
      posNum(tc.multi_query_group_num) ??
      posNum(cfg.num_key_value_heads) ??
      heads
  );

  const qkNope = posNum(tc.qk_nope_head_dim) ?? posNum(cfg.qk_nope_head_dim);
  const qkRopePos = posNum(tc.qk_rope_head_dim) ?? posNum(cfg.qk_rope_head_dim);
  const mlaCombinedHead = qkNope && qkRopePos ? qkNope + qkRopePos : null;
  const headDim = Math.trunc(
    posNum(tc.head_dim) ??
      posNum(tc.v_head_dim) ??
      posNum(cfg.head_dim) ??
      posNum(cfg.v_head_dim) ??
      mlaCombinedHead ??
      Math.max(32, Math.round(hidden / heads))
  );
  const vocabSize = Math.trunc(posNum(tc.vocab_size) ?? posNum(cfg.vocab_size) ?? 128000);
  const tieWordEmbeddings = Boolean(tc.tie_word_embeddings ?? cfg.tie_word_embeddings);

  const numExperts = Math.trunc(
    posNum(tc.num_local_experts) ??
      posNum(tc.n_routed_experts) ??
      posNum(tc.num_experts) ??
      posNum(tc.moe_num_experts) ??
      posNum(cfg.num_local_experts) ??
      posNum(cfg.n_routed_experts) ??
      posNum(cfg.num_experts) ??
      1
  );
  const expertsPerTok = Math.trunc(
    posNum(tc.num_experts_per_tok) ??
      posNum(tc.num_experts_per_token) ??
      posNum(cfg.num_experts_per_tok) ??
      posNum(cfg.num_experts_per_token) ??
      (numExperts > 1 ? 2 : 1)
  );
  const isMoE = numExperts > 1;

  // Detect MLA (DeepSeek V2/V3/V4/R1, Kimi K2/K3, GLM-5) & CSA2 Cross-Layer Sparse KV (DeepSeek V4.1)
  const kvLoraRank = posNum(tc.kv_lora_rank) ?? posNum(cfg.kv_lora_rank);
  const explicitQkRope = finiteNum(tc.qk_rope_head_dim) ?? finiteNum(cfg.qk_rope_head_dim);
  const isNoPeMla = tc.mla_use_nope === true || cfg.mla_use_nope === true || explicitQkRope === 0;
  const qkRopeHeadDim = isNoPeMla ? 0 : Math.trunc(qkRopePos ?? 64);

  const kvSourceIds = Array.isArray(tc.kv_source_layer_ids)
    ? tc.kv_source_layer_ids.filter((x) => typeof x === "number")
    : Array.isArray(cfg.kv_source_layer_ids)
      ? cfg.kv_source_layer_ids.filter((x) => typeof x === "number")
      : null;
  const compressRatios = Array.isArray(tc.compress_ratios)
    ? tc.compress_ratios.filter((x) => typeof x === "number")
    : Array.isArray(cfg.compress_ratios)
      ? cfg.compress_ratios.filter((x) => typeof x === "number")
      : null;
  const numKvSharedLayers = posNum(tc.num_kv_shared_layers) ?? posNum(cfg.num_kv_shared_layers);
  const isCsa2 = Boolean(kvSourceIds && kvSourceIds.length > 0 && kvHeads === 1 && headDim >= 256);

  // Detect Sparse Attention Indexer (DeepSeek DSA / Qwen4 QSA)
  const sparseAttnTopK =
    posNum(tc.index_topk) ?? posNum(tc.indexer_budget) ?? posNum(cfg.index_topk) ?? posNum(cfg.indexer_budget);
  const sparseAttnIndexerPool =
    posNum(tc.index_kpool) ??
    posNum(tc.indexer_compress_ratio) ??
    posNum(cfg.index_kpool) ??
    posNum(cfg.indexer_compress_ratio);
  const sparseAttnIndexerDim =
    posNum(tc.index_head_dim) ??
    posNum(tc.indexer_head_dim) ??
    posNum(cfg.index_head_dim) ??
    posNum(cfg.indexer_head_dim) ??
    128;

  // Detect Hybrid SSM / Mamba-2 / Gated DeltaNet / KDA / ShortConv
  let attentionLayerRatio = null;
  const rawLayerTypes = Array.isArray(tc.layer_types)
    ? tc.layer_types
    : Array.isArray(cfg.layer_types)
      ? cfg.layer_types
      : null;
  const hybridPattern =
    typeof tc.hybrid_override_pattern === "string"
      ? tc.hybrid_override_pattern
      : typeof cfg.hybrid_override_pattern === "string"
        ? cfg.hybrid_override_pattern
        : null;
  const linearAttnCfg =
    tc.linear_attn_config && typeof tc.linear_attn_config === "object"
      ? tc.linear_attn_config
      : cfg.linear_attn_config && typeof cfg.linear_attn_config === "object"
        ? cfg.linear_attn_config
        : null;
  const modelTypeStr = `${String(tc.model_type || "")} ${String(cfg.model_type || "")}`.toLowerCase();

  if (rawLayerTypes && rawLayerTypes.length > 0) {
    const strTypes = rawLayerTypes.map((t) => String(t).toLowerCase());
    const hasRecurrent = strTypes.some(
      (t) =>
        t.includes("mamba") ||
        t.includes("linear") ||
        t.includes("conv") ||
        t.includes("delta") ||
        t.includes("ssm") ||
        t.includes("kda")
    );
    if (hasRecurrent) {
      const attnCount = strTypes.filter(
        (t) => (t.includes("attention") && !t.includes("linear")) || t === "attn" || t === "local" || t === "global"
      ).length;
      if (attnCount > 0 && attnCount < strTypes.length) {
        attentionLayerRatio = round3(attnCount / strTypes.length);
      }
    }
  } else if (linearAttnCfg && Array.isArray(linearAttnCfg.full_attn_layers)) {
    const fullCount = linearAttnCfg.full_attn_layers.length;
    if (fullCount > 0 && fullCount < layers) {
      attentionLayerRatio = round3(fullCount / layers);
    }
  } else if (hybridPattern && hybridPattern.length >= 4) {
    const starCount = (hybridPattern.match(/\*/g) || []).length;
    const attnLetterCount = (hybridPattern.match(/A/g) || []).length;
    const attnCount = starCount > 0 ? starCount : attnLetterCount;
    if (attnCount > 0 && attnCount < hybridPattern.length) {
      attentionLayerRatio = round3(attnCount / hybridPattern.length);
    }
  } else {
    const attnPeriod =
      posNum(tc.full_attention_interval) ??
      posNum(tc.attn_layer_period) ??
      posNum(cfg.full_attention_interval) ??
      posNum(cfg.attn_layer_period);
    const looksHybrid =
      modelTypeStr.includes("mamba") ||
      modelTypeStr.includes("jamba") ||
      modelTypeStr.includes("hybrid") ||
      modelTypeStr.includes("qwen3_next") ||
      modelTypeStr.includes("qwen3_5") ||
      modelTypeStr.includes("lfm") ||
      modelTypeStr.includes("kimi_linear") ||
      modelTypeStr.includes("falcon_h1");
    if (attnPeriod && attnPeriod > 1 && looksHybrid) {
      attentionLayerRatio = round3(1 / attnPeriod);
    }
  }

  const attnLayers =
    attentionLayerRatio && attentionLayerRatio > 0 && attentionLayerRatio < 1
      ? Math.max(1, Math.round(layers * attentionLayerRatio))
      : layers;
  const recurrentLayers = Math.max(0, layers - attnLayers);

  // Detect Sliding Window Attention (Gemma 3/4, Mistral), Cross-Layer KV Sharing, & Llama-4 iRoPE
  const rawGlobalHeadDim = posNum(tc.global_head_dim) ?? posNum(cfg.global_head_dim);
  const globalHeadDim = rawGlobalHeadDim && rawGlobalHeadDim !== headDim ? Math.trunc(rawGlobalHeadDim) : null;
  const rawGlobalKvHeads = posNum(tc.num_global_key_value_heads) ?? posNum(cfg.num_global_key_value_heads);
  const globalKvHeads = rawGlobalKvHeads && rawGlobalKvHeads !== kvHeads ? Math.trunc(rawGlobalKvHeads) : null;

  const attentionChunkSize = posNum(tc.attention_chunk_size) ?? posNum(cfg.attention_chunk_size);
  const slidingWindow = posNum(tc.sliding_window) ?? attentionChunkSize ?? posNum(cfg.sliding_window);
  const swaPattern =
    posNum(tc.sliding_window_pattern) ?? posNum(tc.no_rope_layer_interval) ?? posNum(cfg.sliding_window_pattern);
  const rawNoRopeLayers = Array.isArray(tc.no_rope_layers)
    ? tc.no_rope_layers
    : Array.isArray(cfg.no_rope_layers)
      ? cfg.no_rope_layers
      : null;

  let kvGlobalLayers = null;
  let kvLocalLayers = null;
  let swaLocalRatio = null;
  let swaWindow = null;

  if (rawLayerTypes && rawLayerTypes.length > 0 && slidingWindow) {
    const strTypes = rawLayerTypes.map((t) => String(t).toLowerCase());
    const ownedCount =
      numKvSharedLayers && numKvSharedLayers < strTypes.length
        ? Math.max(1, strTypes.length - Math.trunc(numKvSharedLayers))
        : strTypes.length;
    const ownedTypes = strTypes.slice(0, ownedCount);
    const localCount = ownedTypes.filter((t) => t === "sliding_attention" || t === "local").length;
    const attnPool = ownedTypes.filter(
      (t) => (t.includes("attention") && !t.includes("linear")) || t === "local" || t === "global"
    ).length;
    const globalCount = Math.max(0, (attnPool || ownedTypes.length) - localCount);
    if (localCount > 0) {
      swaLocalRatio = round3(localCount / Math.max(localCount, attnPool || ownedTypes.length));
      swaWindow = Math.trunc(slidingWindow);
      if (!isCsa2) {
        kvGlobalLayers = globalCount;
        kvLocalLayers = localCount;
      }
    }
  } else if (rawNoRopeLayers && rawNoRopeLayers.length > 0 && attentionChunkSize) {
    const localCount = rawNoRopeLayers.filter((v) => v === 1 || v === true).length;
    const globalCount = rawNoRopeLayers.filter((v) => v === 0 || v === false).length;
    if (localCount > 0 && localCount + globalCount === rawNoRopeLayers.length) {
      swaLocalRatio = round3(localCount / rawNoRopeLayers.length);
      swaWindow = Math.trunc(attentionChunkSize);
      if (!isCsa2) {
        kvGlobalLayers = globalCount;
        kvLocalLayers = localCount;
      }
    }
  } else if (slidingWindow && swaPattern && swaPattern > 1) {
    swaLocalRatio = round3((swaPattern - 1) / swaPattern);
    swaWindow = Math.trunc(slidingWindow);
  } else if (slidingWindow && (cfg.model_type === "gemma3" || tc.model_type === "gemma3_text")) {
    swaLocalRatio = round3(5 / 6);
    swaWindow = Math.trunc(slidingWindow);
  } else if (slidingWindow && slidingWindow < 16384 && tc.use_sliding_window === true) {
    swaLocalRatio = 1.0;
    swaWindow = Math.trunc(slidingWindow);
  }

  let attnType;
  let mlaLatentDim = null;
  let kvEffectiveLayers = null;
  let kvNativeBytes = null;
  let kvSourceCount = null;

  if (isCsa2 && kvSourceIds) {
    attnType = "CSA2";
    mlaLatentDim = headDim + qkRopeHeadDim;
    let eff = 0;
    for (const id of kvSourceIds) {
      const ratio = compressRatios && compressRatios[id] && compressRatios[id] > 0 ? compressRatios[id] : 1;
      eff += 1 / ratio;
    }
    kvEffectiveLayers = round2(Math.max(0.5, eff));
    kvNativeBytes = 0.618;
    kvSourceCount = kvSourceIds.length;
    if (!swaWindow && slidingWindow) swaWindow = Math.trunc(slidingWindow);
  } else if (kvLoraRank) {
    attnType = isNoPeMla ? "MLA (NoPE)" : "MLA";
    mlaLatentDim = Math.trunc(kvLoraRank) + qkRopeHeadDim;
  } else if (kvGlobalLayers !== null && kvLocalLayers !== null) {
    attnType = rawNoRopeLayers && attentionChunkSize ? "Chunked iRoPE" : "Hybrid SWA";
  } else if (swaWindow) {
    attnType = "Hybrid SWA";
  } else if (recurrentLayers > 0) {
    const baseAttn = kvHeads === 1 ? "MQA" : kvHeads < heads ? "GQA" : "MHA";
    attnType = `Hybrid SSM+${baseAttn}`;
  } else {
    attnType = kvHeads === 1 ? "MQA" : kvHeads < heads ? "GQA" : "MHA";
  }

  if (!kvEffectiveLayers && kvGlobalLayers === null && numKvSharedLayers && numKvSharedLayers < layers) {
    kvEffectiveLayers = Math.max(1, layers - Math.trunc(numKvSharedLayers));
  }

  const globalLayersSummary =
    kvGlobalLayers !== null
      ? kvGlobalLayers
      : kvSourceCount !== null
        ? kvSourceCount
        : swaLocalRatio !== null
          ? swaLocalRatio >= 0.99
            ? 0
            : Math.max(1, attnLayers - Math.round(attnLayers * swaLocalRatio))
          : attnLayers;

  return {
    attn_type: attnType,
    layers,
    hidden_size: hidden,
    num_heads: heads,
    kv_heads: kvLoraRank || isCsa2 ? 1 : kvHeads,
    head_dim: mlaLatentDim ?? headDim,
    mla_latent_dim: mlaLatentDim,
    global_head_dim: globalHeadDim,
    global_kv_heads: globalKvHeads,
    attn_layers: attnLayers,
    recurrent_layers: recurrentLayers,
    kv_global_layers: kvGlobalLayers,
    kv_local_layers: kvLocalLayers,
    kv_effective_layers: kvEffectiveLayers,
    kv_native_bytes: kvNativeBytes,
    kv_source_count: kvSourceCount,
    kv_shared_layers: numKvSharedLayers ? Math.trunc(numKvSharedLayers) : 0,
    swa_window: swaWindow,
    swa_local_ratio: swaLocalRatio,
    global_layers: globalLayersSummary,
    sparse_attn_topk: sparseAttnTopK ? Math.trunc(sparseAttnTopK) : null,
    sparse_attn_indexer_pool: sparseAttnIndexerPool ? Math.trunc(sparseAttnIndexerPool) : null,
    sparse_attn_indexer_dim: sparseAttnTopK ? Math.trunc(sparseAttnIndexerDim) : null,
    vocab_size: vocabSize,
    tie_word_embeddings: tieWordEmbeddings,
    is_moe: isMoE,
    num_experts: numExperts,
    experts_per_tok: expertsPerTok,
  };
}

function calcKvGiB(arch, ctx, kvPrecision, batch) {
  const b = KV_BYTES[kvPrecision] ?? 2.0;
  const ssmStateGiB = arch.recurrent_layers * 0.002 * batch;

  // 1. Explicit Global + Local SWA KV-owning layer split (Gemma 4 / Gemma 3 / Llama 4 iRoPE)
  if (arch.kv_global_layers !== null && arch.kv_local_layers !== null) {
    const globalElems = 2 * (arch.global_kv_heads ?? arch.kv_heads) * (arch.global_head_dim ?? arch.head_dim);
    const localElems = 2 * arch.kv_heads * arch.head_dim;
    const cappedLocalCtx = arch.swa_window ? Math.min(ctx, arch.swa_window) : ctx;
    const globalBytes = arch.kv_global_layers * ctx * globalElems * b * batch;
    const localBytes = arch.kv_local_layers * cappedLocalCtx * localElems * b * batch;
    return { kvGiB: (globalBytes + localBytes) / GIB + ssmStateGiB, ssmStateGiB };
  }

  // 2. Cross-layer sparse / pooled KV (DeepSeek-V4.1 CSA2 or shared KV layers)
  if (arch.kv_effective_layers !== null && arch.kv_effective_layers > 0) {
    const elems = arch.mla_latent_dim ?? 2 * arch.kv_heads * arch.head_dim;
    const nativeBytes = arch.kv_native_bytes
      ? kvPrecision === "fp16"
        ? arch.kv_native_bytes
        : Math.min(arch.kv_native_bytes, b)
      : b;
    const globalBytes = arch.kv_effective_layers * ctx * elems * nativeBytes * batch;
    const sourceCount = arch.kv_source_count ?? Math.ceil(arch.kv_effective_layers);
    const localReuserLayers = Math.max(0, arch.layers - sourceCount);
    const localBytes = arch.swa_window
      ? localReuserLayers * Math.min(ctx, arch.swa_window) * elems * nativeBytes * batch
      : 0;
    return { kvGiB: (globalBytes + localBytes) / GIB, ssmStateGiB: 0 };
  }

  // 3. Standard MHA / GQA / MQA / MLA / Hybrid SSM / SWA ratio + optional DSA/QSA indexer
  const elems = arch.mla_latent_dim ?? 2 * arch.kv_heads * arch.head_dim;
  let totalLayerTokens = arch.attn_layers * ctx;
  if (arch.swa_local_ratio && arch.swa_window && arch.swa_local_ratio > 0) {
    const localLayers = Math.round(arch.attn_layers * arch.swa_local_ratio);
    const globalLayers = arch.swa_local_ratio >= 0.99 ? 0 : Math.max(1, arch.attn_layers - localLayers);
    totalLayerTokens = globalLayers * ctx + localLayers * Math.min(ctx, arch.swa_window);
  }
  const kvBytes = totalLayerTokens * elems * b * batch;
  const dsaIndexerBytes =
    arch.sparse_attn_topk && arch.sparse_attn_indexer_pool && arch.sparse_attn_indexer_pool > 0
      ? arch.attn_layers * (ctx / arch.sparse_attn_indexer_pool) * (arch.sparse_attn_indexer_dim || 128) * 1 * batch
      : 0;
  return { kvGiB: (kvBytes + dsaIndexerBytes) / GIB + ssmStateGiB, ssmStateGiB };
}

function computeWeightsGiB(paramsB, bpw, quantName, arch) {
  const totalParams = paramsB * 1e9;
  if (LOW_BIT_GGUF.has(quantName)) {
    const embedParams = Math.min(
      totalParams * 0.5,
      arch.vocab_size * arch.hidden_size * (arch.tie_word_embeddings ? 1 : 2)
    );
    const embedFraction = embedParams / Math.max(1, totalParams);
    if (embedFraction > 0.14) {
      const nonEmbedParams = Math.max(0, totalParams - embedParams);
      const embedBytes = embedParams * (6.6 / 8.0);
      const bodyBytes = nonEmbedParams * (bpw / 8.0);
      const weightsGiB = (embedBytes + bodyBytes) / GIB;
      const effectiveBpw = (weightsGiB * GIB * 8.0) / Math.max(1, totalParams);
      return { weightsGiB, effectiveBpw };
    }
  }
  return { weightsGiB: (totalParams * (bpw / 8.0)) / GIB, effectiveBpw: bpw };
}

function estimateOverheadGiB(arch, ctx, batch, runtime) {
  const profile = RUNTIMES[runtime] || RUNTIMES.local;
  const effectiveChunk = Math.min(ctx, 8192);
  const effectiveBatch = Math.min(batch, 16);
  const computeScratch =
    ((effectiveBatch * effectiveChunk * arch.hidden_size * 4 * 2) / GIB) * 0.32 + arch.layers * profile.perLayer;
  return profile.baseContext + computeScratch;
}

function recommendGpu(totalGiB) {
  const hit = GPUS.find((g) => totalGiB <= g.vram * 0.94);
  return hit ? hit.name : `Multi-GPU (${Math.ceil(totalGiB / 80)}x 80GB+)`;
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (args.version) {
    console.log(`llm-vram-check ${VERSION}`);
    process.exit(0);
  }
  if (args.help || (!args.repo && !args.config)) {
    usage();
    process.exit(args.help ? 0 : 1);
  }
  if (!KV_BYTES[args.kv]) {
    console.error(`Invalid --kv precision "${args.kv}". Use: fp16, fp8, q8, q4`);
    process.exit(1);
  }
  if (!RUNTIMES[args.runtime]) {
    console.error(`Invalid --runtime "${args.runtime}". Use: local, serving, unified`);
    process.exit(1);
  }
  if (!Number.isFinite(args.ctx) || args.ctx <= 0) {
    console.error("Invalid --ctx value. Provide a positive integer token count.");
    process.exit(1);
  }
  if (!Number.isFinite(args.batch) || args.batch <= 0) {
    console.error("Invalid --batch value. Provide a positive integer batch size.");
    process.exit(1);
  }

  let cfg;
  let meta = null;
  let label;

  if (args.config) {
    try {
      cfg = JSON.parse(fs.readFileSync(args.config, "utf8"));
    } catch (err) {
      console.error(`Failed to read local config "${args.config}": ${err.message}`);
      process.exit(1);
    }
    label = args.repo ? normalizeRepoId(args.repo) : args.config;
  } else {
    label = normalizeRepoId(args.repo);
    try {
      cfg = await fetchJson(`https://huggingface.co/${label}/raw/main/config.json`);
    } catch (err) {
      console.error(`Failed to load config.json for "${label}": ${err.message}`);
      console.error("Tip: For gated repos (e.g. Llama), set HF_TOKEN=... or pass --config ./config.json.");
      process.exit(1);
    }
    try {
      meta = await fetchJson(`https://huggingface.co/api/models/${label}`);
    } catch {}
  }

  const arch = detectArchitecture(cfg);
  let paramsB = Number.isFinite(args.params) && args.params > 0 ? args.params : null;
  if (!paramsB && meta?.safetensors?.total) paramsB = meta.safetensors.total / 1e9;
  if (!paramsB) paramsB = parseParamsFromName(label) || estimateParamsFromConfig(cfg);
  if (!paramsB) {
    console.error("Could not determine total parameter count. Pass --params <billions> to specify it.");
    process.exit(1);
  }

  const { kvGiB, ssmStateGiB } = calcKvGiB(arch, args.ctx, args.kv, args.batch);
  const overheadGiB = estimateOverheadGiB(arch, args.ctx, args.batch, args.runtime);

  const rows = QUANT_BPW.map(([quant, bpw]) => {
    const { weightsGiB, effectiveBpw } = computeWeightsGiB(paramsB, bpw, quant, arch);
    const totalGiB = weightsGiB + kvGiB + overheadGiB;
    const fitsUser = args.gpu ? (totalGiB <= args.gpu * 0.94 ? "FITS" : "SPILL") : null;
    return {
      quant,
      bpw: round2(effectiveBpw),
      weights_gb: round2(weightsGiB),
      kv_cache_gb: round2(kvGiB),
      overhead_gb: round2(overheadGiB),
      total_vram_gb: round2(totalGiB),
      min_hardware: recommendGpu(totalGiB),
      ...(fitsUser ? { user_gpu_status: fitsUser } : {}),
    };
  });

  if (args.json) {
    console.log(
      JSON.stringify(
        {
          version: VERSION,
          units: "GiB",
          repo: label,
          params_b: round2(paramsB),
          runtime: args.runtime,
          architecture: arch,
          context: args.ctx,
          kv_precision: args.kv,
          batch: args.batch,
          ssm_state_gb: round2(ssmStateGiB),
          results: rows,
          simulator_url: "https://seeingml.com/tools/llm-rig-lab/",
        },
        null,
        2
      )
    );
    return;
  }

  const moeTag = arch.is_moe ? ` | MoE ${arch.num_experts}x (top-${arch.experts_per_tok})` : "";
  const hybridTag = arch.recurrent_layers > 0 ? `, ${arch.attn_layers}/${arch.layers} attn` : "";
  const swaTag = arch.swa_window ? `, SWA=${arch.swa_window}` : "";
  const sharedTag = arch.kv_shared_layers > 0 ? `, ${arch.kv_shared_layers} shared KV` : "";
  const csaTag = arch.kv_effective_layers && arch.attn_type === "CSA2" ? `, ${arch.kv_effective_layers} eff. layers` : "";

  console.log(`\nModel:   ${label} (~${paramsB.toFixed(1)}B params${moeTag})`);
  console.log(
    `Attn:    ${arch.attn_type} (${arch.layers} layers${hybridTag}, ${arch.kv_heads} KV heads, head_dim=${arch.head_dim}${swaTag}${sharedTag}${csaTag})`
  );
  console.log(
    `Config:  context=${args.ctx.toLocaleString()} tokens | KV=${args.kv.toUpperCase()} | batch=${args.batch} | runtime=${args.runtime}${args.gpu ? ` | target GPU=${args.gpu} GiB` : ""}\n`
  );

  const hdr = `${"Quant".padEnd(8)} ${"Weights".padStart(10)} ${"KV Cache".padStart(10)} ${"Overhead".padStart(10)} ${"Total VRAM".padStart(12)}  ${args.gpu ? `${`${args.gpu}GB?`.padEnd(7)} ` : ""}Recommended Hardware`;
  console.log(hdr);
  console.log("-".repeat(hdr.length + 14));
  for (const r of rows) {
    const fitCol = args.gpu ? `${(r.user_gpu_status === "FITS" ? "YES" : "NO").padEnd(7)} ` : "";
    console.log(
      `${r.quant.padEnd(8)} ${(r.weights_gb.toFixed(2) + " GiB").padStart(10)} ${(r.kv_cache_gb.toFixed(2) + " GiB").padStart(10)} ${(r.overhead_gb.toFixed(2) + " GiB").padStart(10)} ${(r.total_vram_gb.toFixed(2) + " GiB").padStart(12)}  ${fitCol}${r.min_hardware}`
    );
  }
  if (arch.is_moe && args.gpu && rows.some((r) => r.user_gpu_status === "SPILL")) {
    console.log(
      `\nMoE Tip: Even when full weights exceed ${args.gpu} GiB VRAM, Strata or llama.cpp ClassLRU can stream cold experts from Host RAM.`
    );
  }
  console.log(
    `\nInteractive 11-engine multi-GPU Rig Lab, Strata/DFlash2 speed math & VPS vs. Buy payback:\n  https://seeingml.com/tools/llm-rig-lab/\n`
  );
}

main();
