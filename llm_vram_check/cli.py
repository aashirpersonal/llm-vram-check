#!/usr/bin/env python3
"""
llm-vram-check - Zero-dependency Python CLI to inspect any Hugging Face model's
calibrated VRAM & KV-cache requirements (GQA, Hybrid SWA, Gemma 4 KV Sharing,
Llama 4 iRoPE, Hybrid SSM/DeltaNet, DeepSeek MLA/DSA, and CSA2 Sparse KV).

MIT License - Built by SeeingML (https://seeingml.com)
Full 11-engine multi-GPU Rig Simulator: https://seeingml.com/tools/llm-rig-lab/
"""

import argparse
import json
import math
import os
import re
import ssl
import sys
import urllib.error
import urllib.request

from . import __version__

GIB = 1024 ** 3

# Calibrated quantization table synced with SeeingML (seeingml.com/tools/llm-vram-calculator/)
QUANT_BPW = [
    ("FP16", 16.0),
    ("FP8", 8.0),
    ("Q8_0", 8.5),
    ("Q6_K", 6.6),
    ("Q5_K_M", 5.7),
    ("Q4_K_M", 4.85),
    ("NVFP4", 4.5),
    ("MXFP4", 4.25),
    ("Q3_K_M", 3.9),
    ("Q2_K", 3.1),
    ("IQ2_S", 2.9),
]

LOW_BIT_GGUF = {"Q4_K_M", "Q3_K_M", "Q2_K", "IQ2_S"}
KV_BYTES = {"fp16": 2.0, "fp8": 1.0, "q8": 1.06, "q4": 0.56}
RUNTIMES = {
    "local": (0.45, 0.008),
    "serving": (0.85, 0.012),
    "unified": (0.35, 0.008),
}

# Late-2026 calibrated hardware recommendation ladder synced with SeeingML hardwareCatalog.ts
GPUS = [
    ("6GB (RTX 2060 / Entry GPU)", 6),
    ("8GB (RTX 2080 / 4060 / 5060)", 8),
    ("12GB (RTX 3060 / 4070 / 5070)", 12),
    ("16GB (RTX 4060 Ti / 5060 Ti / 5070 Ti)", 16),
    ("24GB (RTX 3090 / 4090)", 24),
    ("32GB (RTX 5090 / R9700 / Arc Pro B70)", 32),
    ("48GB (Dual 3090 / A6000 / 64GB Mac)", 48),
    ("80GB (A100 / H100)", 80),
    ("96GB (RTX PRO 6000 / 128GB Mac)", 96),
    ("120GB (DGX Spark 128GB / Strix Halo 128GB)", 120),
    ("192GB (256GB Mac Ultra / 2x RTX PRO 6000)", 192),
    ("248GB (256GB Mac M5 Ultra tuned / 2x DGX Spark)", 248),
    ("384GB (512GB Mac M5 Ultra)", 384),
]


def round2(v: float) -> float:
    return math.floor(v * 100.0 + 0.5 + 1e-9) / 100.0


def round3(v: float) -> float:
    return math.floor(v * 1000.0 + 0.5 + 1e-9) / 1000.0


def js_round(v: float) -> int:
    return math.floor(v + 0.5)


def pos_num(v):
    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0:
        return float(v)
    return None


def finite_num(v):
    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
        return float(v)
    return None


def normalize_repo_id(raw: str) -> str:
    clean = (raw or "").strip()
    if re.match(r"^(https?://)?(www\.)?huggingface\.co/", clean, re.I):
        clean = re.sub(r"[?#].*$", "", clean)
        clean = re.sub(r"^(https?://)?(www\.)?huggingface\.co/", "", clean, flags=re.I)
        clean = re.sub(r"/(blob|raw|tree|resolve)/[^/]+(/.*)?$", "", clean, flags=re.I)
        clean = re.sub(r"/(discussions|community|commits|settings)(/.*)?$", "", clean, flags=re.I)
    clean = re.sub(r"/config\.json$", "", clean, flags=re.I)
    return clean.strip("/")


def _ssl_context():
    try:
        import certifi  # type: ignore

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        pass
    for ca in ("/etc/ssl/cert.pem", "/etc/ssl/certs/ca-certificates.crt"):
        if os.path.exists(ca):
            return ssl.create_default_context(cafile=ca)
    return ssl.create_default_context()


def fetch_json(url: str) -> dict:
    headers = {"User-Agent": f"llm-vram-check/{__version__} (https://seeingml.com)"}
    token = os.environ.get("HF_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=15, context=_ssl_context()) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_params_from_name(repo_id: str):
    if not repo_id:
        return None
    m = re.search(r"(?<![aA])(\d+(?:\.\d+)?)\s*[bB](?:\b|[-_])", repo_id)
    return float(m.group(1)) if m else None


def estimate_params_from_config(cfg: dict):
    tc = cfg.get("text_config") or cfg
    h = pos_num(tc.get("hidden_size")) or pos_num(tc.get("n_embd")) or pos_num(cfg.get("hidden_size"))
    L = pos_num(tc.get("num_hidden_layers")) or pos_num(tc.get("n_layer")) or pos_num(cfg.get("num_hidden_layers"))
    if not h or not L:
        return None

    heads = pos_num(tc.get("num_attention_heads")) or pos_num(tc.get("n_head")) or max(8.0, float(js_round(h / 128.0)))
    kv_heads = pos_num(tc.get("num_key_value_heads")) or pos_num(tc.get("num_kv_heads")) or heads
    head_dim = pos_num(tc.get("head_dim")) or max(32.0, float(math.floor(h / heads)))
    vocab = pos_num(tc.get("vocab_size")) or pos_num(cfg.get("vocab_size")) or 128000.0
    tie = bool(tc.get("tie_word_embeddings") if tc.get("tie_word_embeddings") is not None else cfg.get("tie_word_embeddings"))
    inter = pos_num(tc.get("intermediate_size")) or pos_num(tc.get("moe_intermediate_size")) or (h * 4.0)
    n_experts = (
        pos_num(tc.get("num_local_experts"))
        or pos_num(tc.get("n_routed_experts"))
        or pos_num(tc.get("num_experts"))
        or pos_num(tc.get("moe_num_experts"))
        or 1.0
    )

    embed = vocab * h * (1.0 if tie else 2.0)
    q_dim = heads * head_dim
    kv_dim = kv_heads * head_dim
    attn_per_layer = h * q_dim + 2.0 * h * kv_dim + q_dim * h

    if n_experts > 1.0:
        moe_inter = pos_num(tc.get("moe_intermediate_size")) or inter
        shared_experts = pos_num(tc.get("n_shared_experts")) or pos_num(tc.get("num_shared_experts")) or 0.0
        shared_inter = pos_num(tc.get("shared_expert_intermediate_size")) or (shared_experts * moe_inter)
        mlp_per_layer = 3.0 * h * moe_inter * n_experts + 3.0 * h * shared_inter
    else:
        mlp_per_layer = 3.0 * h * inter
    return (embed + L * (attn_per_layer + mlp_per_layer)) / 1e9


def detect_architecture(cfg: dict) -> dict:
    tc = cfg.get("text_config") or cfg
    layers = int(pos_num(tc.get("num_hidden_layers")) or pos_num(tc.get("n_layer")) or pos_num(cfg.get("num_hidden_layers")) or 32)
    hidden = int(pos_num(tc.get("hidden_size")) or pos_num(tc.get("n_embd")) or pos_num(cfg.get("hidden_size")) or 4096)
    heads = int(
        pos_num(tc.get("num_attention_heads"))
        or pos_num(tc.get("n_head"))
        or pos_num(tc.get("num_heads"))
        or pos_num(cfg.get("num_attention_heads"))
        or max(8, js_round(hidden / 128.0))
    )
    kv_heads = int(
        pos_num(tc.get("num_key_value_heads"))
        or pos_num(tc.get("num_kv_heads"))
        or pos_num(tc.get("multi_query_group_num"))
        or pos_num(cfg.get("num_key_value_heads"))
        or heads
    )

    qk_nope = pos_num(tc.get("qk_nope_head_dim")) or pos_num(cfg.get("qk_nope_head_dim"))
    qk_rope_pos = pos_num(tc.get("qk_rope_head_dim")) or pos_num(cfg.get("qk_rope_head_dim"))
    mla_combined_head = (qk_nope + qk_rope_pos) if (qk_nope and qk_rope_pos) else None
    head_dim = int(
        pos_num(tc.get("head_dim"))
        or pos_num(tc.get("v_head_dim"))
        or pos_num(cfg.get("head_dim"))
        or pos_num(cfg.get("v_head_dim"))
        or mla_combined_head
        or max(32, js_round(hidden / heads))
    )
    vocab_size = int(pos_num(tc.get("vocab_size")) or pos_num(cfg.get("vocab_size")) or 128000)
    tie_word_embeddings = bool(
        tc.get("tie_word_embeddings") if tc.get("tie_word_embeddings") is not None else cfg.get("tie_word_embeddings")
    )

    num_experts = int(
        pos_num(tc.get("num_local_experts"))
        or pos_num(tc.get("n_routed_experts"))
        or pos_num(tc.get("num_experts"))
        or pos_num(tc.get("moe_num_experts"))
        or pos_num(cfg.get("num_local_experts"))
        or pos_num(cfg.get("n_routed_experts"))
        or pos_num(cfg.get("num_experts"))
        or 1
    )
    experts_per_tok = int(
        pos_num(tc.get("num_experts_per_tok"))
        or pos_num(tc.get("num_experts_per_token"))
        or pos_num(cfg.get("num_experts_per_tok"))
        or pos_num(cfg.get("num_experts_per_token"))
        or (2 if num_experts > 1 else 1)
    )
    is_moe = num_experts > 1

    # Detect MLA (DeepSeek V2/V3/V4/R1, Kimi K2/K3, GLM-5) & CSA2 Cross-Layer Sparse KV (DeepSeek V4.1)
    kv_lora_rank = pos_num(tc.get("kv_lora_rank")) or pos_num(cfg.get("kv_lora_rank"))
    explicit_qk_rope = finite_num(tc.get("qk_rope_head_dim"))
    if explicit_qk_rope is None:
        explicit_qk_rope = finite_num(cfg.get("qk_rope_head_dim"))
    is_nope_mla = (tc.get("mla_use_nope") is True) or (cfg.get("mla_use_nope") is True) or (explicit_qk_rope == 0.0)
    qk_rope_head_dim = 0 if is_nope_mla else int(qk_rope_pos if qk_rope_pos is not None else 64)

    raw_src = tc.get("kv_source_layer_ids") if isinstance(tc.get("kv_source_layer_ids"), list) else cfg.get("kv_source_layer_ids")
    kv_source_ids = [x for x in raw_src if isinstance(x, (int, float)) and not isinstance(x, bool)] if isinstance(raw_src, list) else None
    raw_cr = tc.get("compress_ratios") if isinstance(tc.get("compress_ratios"), list) else cfg.get("compress_ratios")
    compress_ratios = [x for x in raw_cr if isinstance(x, (int, float)) and not isinstance(x, bool)] if isinstance(raw_cr, list) else None
    num_kv_shared_layers = pos_num(tc.get("num_kv_shared_layers")) or pos_num(cfg.get("num_kv_shared_layers"))
    is_csa2 = bool(kv_source_ids and len(kv_source_ids) > 0 and kv_heads == 1 and head_dim >= 256)

    # Detect Sparse Attention Indexer (DeepSeek DSA / Qwen4 QSA)
    sparse_attn_topk = (
        pos_num(tc.get("index_topk"))
        or pos_num(tc.get("indexer_budget"))
        or pos_num(cfg.get("index_topk"))
        or pos_num(cfg.get("indexer_budget"))
    )
    sparse_attn_indexer_pool = (
        pos_num(tc.get("index_kpool"))
        or pos_num(tc.get("indexer_compress_ratio"))
        or pos_num(cfg.get("index_kpool"))
        or pos_num(cfg.get("indexer_compress_ratio"))
    )
    sparse_attn_indexer_dim = (
        pos_num(tc.get("index_head_dim"))
        or pos_num(tc.get("indexer_head_dim"))
        or pos_num(cfg.get("index_head_dim"))
        or pos_num(cfg.get("indexer_head_dim"))
        or 128.0
    )

    # Detect Hybrid SSM / Mamba-2 / Gated DeltaNet / KDA / ShortConv
    attention_layer_ratio = None
    raw_layer_types = tc.get("layer_types") if isinstance(tc.get("layer_types"), list) else (
        cfg.get("layer_types") if isinstance(cfg.get("layer_types"), list) else None
    )
    hybrid_pattern = tc.get("hybrid_override_pattern") if isinstance(tc.get("hybrid_override_pattern"), str) else (
        cfg.get("hybrid_override_pattern") if isinstance(cfg.get("hybrid_override_pattern"), str) else None
    )
    linear_attn_cfg = tc.get("linear_attn_config") if isinstance(tc.get("linear_attn_config"), dict) else (
        cfg.get("linear_attn_config") if isinstance(cfg.get("linear_attn_config"), dict) else None
    )
    model_type_str = f"{tc.get('model_type') or ''} {cfg.get('model_type') or ''}".lower()

    if raw_layer_types and len(raw_layer_types) > 0:
        str_types = [str(t).lower() for t in raw_layer_types]
        has_recurrent = any(
            any(k in t for k in ("mamba", "linear", "conv", "delta", "ssm", "kda")) for t in str_types
        )
        if has_recurrent:
            attn_count = sum(
                1 for t in str_types if (("attention" in t and "linear" not in t) or t in ("attn", "local", "global"))
            )
            if 0 < attn_count < len(str_types):
                attention_layer_ratio = round3(attn_count / len(str_types))
    elif linear_attn_cfg and isinstance(linear_attn_cfg.get("full_attn_layers"), list):
        full_count = len(linear_attn_cfg["full_attn_layers"])
        if 0 < full_count < layers:
            attention_layer_ratio = round3(full_count / layers)
    elif hybrid_pattern and len(hybrid_pattern) >= 4:
        star_count = hybrid_pattern.count("*")
        attn_letter_count = hybrid_pattern.count("A")
        attn_count = star_count if star_count > 0 else attn_letter_count
        if 0 < attn_count < len(hybrid_pattern):
            attention_layer_ratio = round3(attn_count / len(hybrid_pattern))
    else:
        attn_period = (
            pos_num(tc.get("full_attention_interval"))
            or pos_num(tc.get("attn_layer_period"))
            or pos_num(cfg.get("full_attention_interval"))
            or pos_num(cfg.get("attn_layer_period"))
        )
        looks_hybrid = any(
            k in model_type_str
            for k in ("mamba", "jamba", "hybrid", "qwen3_next", "qwen3_5", "lfm", "kimi_linear", "falcon_h1")
        )
        if attn_period and attn_period > 1 and looks_hybrid:
            attention_layer_ratio = round3(1.0 / attn_period)

    attn_layers = (
        max(1, js_round(layers * attention_layer_ratio))
        if (attention_layer_ratio and 0 < attention_layer_ratio < 1)
        else layers
    )
    recurrent_layers = max(0, layers - attn_layers)

    # Detect Sliding Window Attention (Gemma 3/4, Mistral), Cross-Layer KV Sharing, & Llama-4 iRoPE
    raw_global_head_dim = pos_num(tc.get("global_head_dim")) or pos_num(cfg.get("global_head_dim"))
    global_head_dim = int(raw_global_head_dim) if (raw_global_head_dim and int(raw_global_head_dim) != head_dim) else None
    raw_global_kv_heads = pos_num(tc.get("num_global_key_value_heads")) or pos_num(cfg.get("num_global_key_value_heads"))
    global_kv_heads = int(raw_global_kv_heads) if (raw_global_kv_heads and int(raw_global_kv_heads) != kv_heads) else None

    attention_chunk_size = pos_num(tc.get("attention_chunk_size")) or pos_num(cfg.get("attention_chunk_size"))
    sliding_window = pos_num(tc.get("sliding_window")) or attention_chunk_size or pos_num(cfg.get("sliding_window"))
    swa_pattern = (
        pos_num(tc.get("sliding_window_pattern"))
        or pos_num(tc.get("no_rope_layer_interval"))
        or pos_num(cfg.get("sliding_window_pattern"))
    )
    raw_no_rope_layers = tc.get("no_rope_layers") if isinstance(tc.get("no_rope_layers"), list) else (
        cfg.get("no_rope_layers") if isinstance(cfg.get("no_rope_layers"), list) else None
    )

    kv_global_layers = None
    kv_local_layers = None
    swa_local_ratio = None
    swa_window = None

    if raw_layer_types and len(raw_layer_types) > 0 and sliding_window:
        str_types = [str(t).lower() for t in raw_layer_types]
        owned_count = (
            max(1, len(str_types) - int(num_kv_shared_layers))
            if (num_kv_shared_layers and num_kv_shared_layers < len(str_types))
            else len(str_types)
        )
        owned_types = str_types[:owned_count]
        local_count = sum(1 for t in owned_types if t in ("sliding_attention", "local"))
        attn_pool = sum(
            1 for t in owned_types if (("attention" in t and "linear" not in t) or t in ("local", "global"))
        )
        global_count = max(0, (attn_pool or len(owned_types)) - local_count)
        if local_count > 0:
            swa_local_ratio = round3(local_count / max(local_count, attn_pool or len(owned_types)))
            swa_window = int(sliding_window)
            if not is_csa2:
                kv_global_layers = global_count
                kv_local_layers = local_count
    elif raw_no_rope_layers and len(raw_no_rope_layers) > 0 and attention_chunk_size:
        local_count = sum(1 for v in raw_no_rope_layers if v == 1 or v is True)
        global_count = sum(1 for v in raw_no_rope_layers if v == 0 or v is False)
        if local_count > 0 and local_count + global_count == len(raw_no_rope_layers):
            swa_local_ratio = round3(local_count / len(raw_no_rope_layers))
            swa_window = int(attention_chunk_size)
            if not is_csa2:
                kv_global_layers = global_count
                kv_local_layers = local_count
    elif sliding_window and swa_pattern and swa_pattern > 1:
        swa_local_ratio = round3((swa_pattern - 1.0) / swa_pattern)
        swa_window = int(sliding_window)
    elif sliding_window and (cfg.get("model_type") == "gemma3" or tc.get("model_type") == "gemma3_text"):
        swa_local_ratio = round3(5.0 / 6.0)
        swa_window = int(sliding_window)
    elif sliding_window and sliding_window < 16384 and tc.get("use_sliding_window") is True:
        swa_local_ratio = 1.0
        swa_window = int(sliding_window)

    mla_latent_dim = None
    kv_effective_layers = None
    kv_native_bytes = None
    kv_source_count = None

    if is_csa2 and kv_source_ids:
        attn_type = "CSA2"
        mla_latent_dim = head_dim + qk_rope_head_dim
        eff = 0.0
        for idx in kv_source_ids:
            idx_i = int(idx)
            ratio = compress_ratios[idx_i] if (compress_ratios and 0 <= idx_i < len(compress_ratios) and compress_ratios[idx_i] > 0) else 1.0
            eff += 1.0 / ratio
        kv_effective_layers = round2(max(0.5, eff))
        kv_native_bytes = 0.618
        kv_source_count = len(kv_source_ids)
        if not swa_window and sliding_window:
            swa_window = int(sliding_window)
    elif kv_lora_rank:
        attn_type = "MLA (NoPE)" if is_nope_mla else "MLA"
        mla_latent_dim = int(kv_lora_rank) + qk_rope_head_dim
    elif kv_global_layers is not None and kv_local_layers is not None:
        attn_type = "Chunked iRoPE" if (raw_no_rope_layers and attention_chunk_size) else "Hybrid SWA"
    elif swa_window:
        attn_type = "Hybrid SWA"
    elif recurrent_layers > 0:
        base_attn = "MQA" if kv_heads == 1 else ("GQA" if kv_heads < heads else "MHA")
        attn_type = f"Hybrid SSM+{base_attn}"
    else:
        attn_type = "MQA" if kv_heads == 1 else ("GQA" if kv_heads < heads else "MHA")

    if not kv_effective_layers and kv_global_layers is None and num_kv_shared_layers and num_kv_shared_layers < layers:
        kv_effective_layers = max(1, layers - int(num_kv_shared_layers))

    if kv_global_layers is not None:
        global_layers_summary = kv_global_layers
    elif kv_source_count is not None:
        global_layers_summary = kv_source_count
    elif swa_local_ratio is not None:
        global_layers_summary = 0 if swa_local_ratio >= 0.99 else max(1, attn_layers - js_round(attn_layers * swa_local_ratio))
    else:
        global_layers_summary = attn_layers

    return {
        "attn_type": attn_type,
        "layers": layers,
        "hidden_size": hidden,
        "num_heads": heads,
        "kv_heads": 1 if (kv_lora_rank or is_csa2) else kv_heads,
        "head_dim": mla_latent_dim if mla_latent_dim is not None else head_dim,
        "mla_latent_dim": mla_latent_dim,
        "global_head_dim": global_head_dim,
        "global_kv_heads": global_kv_heads,
        "attn_layers": attn_layers,
        "recurrent_layers": recurrent_layers,
        "kv_global_layers": kv_global_layers,
        "kv_local_layers": kv_local_layers,
        "kv_effective_layers": kv_effective_layers,
        "kv_native_bytes": kv_native_bytes,
        "kv_source_count": kv_source_count,
        "kv_shared_layers": int(num_kv_shared_layers) if num_kv_shared_layers else 0,
        "swa_window": swa_window,
        "swa_local_ratio": swa_local_ratio,
        "global_layers": global_layers_summary,
        "sparse_attn_topk": int(sparse_attn_topk) if sparse_attn_topk else None,
        "sparse_attn_indexer_pool": int(sparse_attn_indexer_pool) if sparse_attn_indexer_pool else None,
        "sparse_attn_indexer_dim": int(sparse_attn_indexer_dim) if sparse_attn_topk else None,
        "vocab_size": vocab_size,
        "tie_word_embeddings": tie_word_embeddings,
        "is_moe": is_moe,
        "num_experts": num_experts,
        "experts_per_tok": experts_per_tok,
    }


def calc_kv_gib(arch: dict, ctx: int, kv_prec: str, batch: int):
    b = KV_BYTES[kv_prec]
    ssm_state_gib = arch["recurrent_layers"] * 0.002 * batch

    # 1. Explicit Global + Local SWA KV-owning layer split (Gemma 4 / Gemma 3 / Llama 4 iRoPE)
    if arch["kv_global_layers"] is not None and arch["kv_local_layers"] is not None:
        g_heads = arch["global_kv_heads"] if arch["global_kv_heads"] is not None else arch["kv_heads"]
        g_dim = arch["global_head_dim"] if arch["global_head_dim"] is not None else arch["head_dim"]
        global_elems = 2 * g_heads * g_dim
        local_elems = 2 * arch["kv_heads"] * arch["head_dim"]
        capped_local_ctx = min(ctx, arch["swa_window"]) if arch["swa_window"] else ctx
        global_bytes = arch["kv_global_layers"] * ctx * global_elems * b * batch
        local_bytes = arch["kv_local_layers"] * capped_local_ctx * local_elems * b * batch
        return (global_bytes + local_bytes) / GIB + ssm_state_gib, ssm_state_gib

    # 2. Cross-layer sparse / pooled KV (DeepSeek-V4.1 CSA2 or shared KV layers)
    if arch["kv_effective_layers"] is not None and arch["kv_effective_layers"] > 0:
        elems = arch["mla_latent_dim"] if arch["mla_latent_dim"] is not None else 2 * arch["kv_heads"] * arch["head_dim"]
        if arch["kv_native_bytes"]:
            native_bytes = arch["kv_native_bytes"] if kv_prec == "fp16" else min(arch["kv_native_bytes"], b)
        else:
            native_bytes = b
        global_bytes = arch["kv_effective_layers"] * ctx * elems * native_bytes * batch
        source_count = arch["kv_source_count"] if arch["kv_source_count"] is not None else math.ceil(arch["kv_effective_layers"])
        local_reuser_layers = max(0, arch["layers"] - source_count)
        local_bytes = (
            local_reuser_layers * min(ctx, arch["swa_window"]) * elems * native_bytes * batch
            if arch["swa_window"]
            else 0.0
        )
        return (global_bytes + local_bytes) / GIB, 0.0

    # 3. Standard MHA / GQA / MQA / MLA / Hybrid SSM / SWA ratio + optional DSA/QSA indexer
    elems = arch["mla_latent_dim"] if arch["mla_latent_dim"] is not None else 2 * arch["kv_heads"] * arch["head_dim"]
    total_layer_tokens = arch["attn_layers"] * ctx
    if arch["swa_local_ratio"] and arch["swa_window"] and arch["swa_local_ratio"] > 0:
        local_layers = js_round(arch["attn_layers"] * arch["swa_local_ratio"])
        global_layers = 0 if arch["swa_local_ratio"] >= 0.99 else max(1, arch["attn_layers"] - local_layers)
        total_layer_tokens = global_layers * ctx + local_layers * min(ctx, arch["swa_window"])
    kv_bytes = total_layer_tokens * elems * b * batch
    dsa_indexer_bytes = (
        arch["attn_layers"] * (ctx / arch["sparse_attn_indexer_pool"]) * (arch["sparse_attn_indexer_dim"] or 128) * 1.0 * batch
        if (arch["sparse_attn_topk"] and arch["sparse_attn_indexer_pool"] and arch["sparse_attn_indexer_pool"] > 0)
        else 0.0
    )
    return (kv_bytes + dsa_indexer_bytes) / GIB + ssm_state_gib, ssm_state_gib


def compute_weights_gib(params_b: float, bpw: float, quant_name: str, arch: dict):
    total_params = params_b * 1e9
    if quant_name in LOW_BIT_GGUF:
        embed_params = min(
            total_params * 0.5,
            arch["vocab_size"] * arch["hidden_size"] * (1 if arch["tie_word_embeddings"] else 2),
        )
        embed_fraction = embed_params / max(1.0, total_params)
        if embed_fraction > 0.14:
            non_embed_params = max(0.0, total_params - embed_params)
            embed_bytes = embed_params * (6.6 / 8.0)
            body_bytes = non_embed_params * (bpw / 8.0)
            weights_gib = (embed_bytes + body_bytes) / GIB
            effective_bpw = (weights_gib * GIB * 8.0) / max(1.0, total_params)
            return weights_gib, effective_bpw
    return (total_params * (bpw / 8.0)) / GIB, bpw


def estimate_overhead_gib(arch: dict, ctx: int, batch: int, runtime: str) -> float:
    base_context, per_layer = RUNTIMES.get(runtime, RUNTIMES["local"])
    effective_chunk = min(ctx, 8192)
    effective_batch = min(batch, 16)
    compute_scratch = ((effective_batch * effective_chunk * arch["hidden_size"] * 4 * 2) / GIB) * 0.32 + arch["layers"] * per_layer
    return base_context + compute_scratch


def recommend_gpu(total_gib: float) -> str:
    for name, vram in GPUS:
        if total_gib <= vram * 0.94:
            return name
    return f"Multi-GPU ({math.ceil(total_gib / 80)}x 80GB+)"


def main():
    parser = argparse.ArgumentParser(
        prog="llm-vram-check",
        description="Inspect any Hugging Face LLM's calibrated VRAM & KV-cache memory (GQA, SWA, Gemma 4 KV Sharing, Llama 4 iRoPE, Hybrid SSM/DeltaNet, MLA/DSA, CSA2).",
        epilog="Full 11-engine multi-GPU Rig Simulator: https://seeingml.com/tools/llm-rig-lab/",
    )
    parser.add_argument("repo", nargs="?", help="Hugging Face repo ID or URL (e.g. Qwen/Qwen2.5-32B-Instruct)")
    parser.add_argument("--ctx", "-c", type=int, default=8192, help="Context window tokens (default: 8192)")
    parser.add_argument("--kv", choices=["fp16", "fp8", "q8", "q4"], default="fp16", help="KV cache precision")
    parser.add_argument("--batch", "-b", type=int, default=1, help="Batch size (default: 1)")
    parser.add_argument("--gpu", "-g", type=float, default=None, help="Target GPU VRAM in GiB")
    parser.add_argument("--runtime", "-r", choices=["local", "serving", "unified"], default="local", help="Overhead profile (default: local)")
    parser.add_argument("--config", default=None, help="Inspect a local config.json file offline (no network)")
    parser.add_argument("--params", type=float, default=None, help="Override total parameter count in billions")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Output JSON")
    parser.add_argument("--version", "-v", action="version", version=f"llm-vram-check {__version__}")
    args = parser.parse_args()

    if not args.repo and not args.config:
        parser.print_help()
        sys.exit(1)
    if args.ctx <= 0:
        sys.stderr.write("Invalid --ctx value. Provide a positive integer token count.\n")
        sys.exit(1)
    if args.batch <= 0:
        sys.stderr.write("Invalid --batch value. Provide a positive integer batch size.\n")
        sys.exit(1)

    meta = {}
    if args.config:
        try:
            with open(args.config, "r", encoding="utf-8") as fh:
                cfg = json.load(fh)
        except Exception as e:
            sys.stderr.write(f"Failed to read local config \"{args.config}\": {e}\n")
            sys.exit(1)
        label = normalize_repo_id(args.repo) if args.repo else args.config
    else:
        label = normalize_repo_id(args.repo)
        try:
            cfg = fetch_json(f"https://huggingface.co/{label}/raw/main/config.json")
        except urllib.error.HTTPError as e:
            sys.stderr.write(f"HTTP {e.code} fetching config.json for {label}. Set HF_TOKEN for gated repos or use --config.\n")
            sys.exit(1)
        except Exception as e:
            sys.stderr.write(f"Failed to load config.json for {label}: {e}\n")
            sys.exit(1)
        try:
            meta = fetch_json(f"https://huggingface.co/api/models/{label}")
        except Exception:
            pass

    arch = detect_architecture(cfg)
    params_b = args.params if (args.params is not None and args.params > 0) else None
    st_total = (meta.get("safetensors") or {}).get("total")
    if not params_b and st_total:
        params_b = st_total / 1e9
    if not params_b:
        params_b = parse_params_from_name(label) or estimate_params_from_config(cfg)
    if not params_b:
        sys.stderr.write("Could not determine total parameter count. Pass --params <billions> to specify it.\n")
        sys.exit(1)

    kv_gib, ssm_state_gib = calc_kv_gib(arch, args.ctx, args.kv, args.batch)
    overhead_gib = estimate_overhead_gib(arch, args.ctx, args.batch, args.runtime)

    rows = []
    for quant, bpw in QUANT_BPW:
        w_gib, eff_bpw = compute_weights_gib(params_b, bpw, quant, arch)
        tot_gib = w_gib + kv_gib + overhead_gib
        entry = {
            "quant": quant,
            "bpw": round2(eff_bpw),
            "weights_gb": round2(w_gib),
            "kv_cache_gb": round2(kv_gib),
            "overhead_gb": round2(overhead_gib),
            "total_vram_gb": round2(tot_gib),
            "min_hardware": recommend_gpu(tot_gib),
        }
        if args.gpu is not None:
            entry["user_gpu_status"] = "FITS" if tot_gib <= args.gpu * 0.94 else "SPILL"
        rows.append(entry)

    if args.as_json:
        print(
            json.dumps(
                {
                    "version": __version__,
                    "units": "GiB",
                    "repo": label,
                    "params_b": round2(params_b),
                    "runtime": args.runtime,
                    "architecture": arch,
                    "context": args.ctx,
                    "kv_precision": args.kv,
                    "batch": args.batch,
                    "ssm_state_gb": round2(ssm_state_gib),
                    "results": rows,
                    "simulator_url": "https://seeingml.com/tools/llm-rig-lab/",
                },
                indent=2,
            )
        )
        return

    moe_tag = f" | MoE {arch['num_experts']}x (top-{arch['experts_per_tok']})" if arch["is_moe"] else ""
    hybrid_tag = f", {arch['attn_layers']}/{arch['layers']} attn" if arch["recurrent_layers"] > 0 else ""
    swa_tag = f", SWA={arch['swa_window']}" if arch["swa_window"] else ""
    shared_tag = f", {arch['kv_shared_layers']} shared KV" if arch["kv_shared_layers"] > 0 else ""
    csa_tag = f", {arch['kv_effective_layers']} eff. layers" if (arch["kv_effective_layers"] and arch["attn_type"] == "CSA2") else ""

    print(f"\nModel:   {label} (~{params_b:.1f}B params{moe_tag})")
    print(f"Attn:    {arch['attn_type']} ({arch['layers']} layers{hybrid_tag}, {arch['kv_heads']} KV heads, head_dim={arch['head_dim']}{swa_tag}{shared_tag}{csa_tag})")
    gpu_str = f" | target GPU={args.gpu:g} GiB" if args.gpu is not None else ""
    print(f"Config:  context={args.ctx:,} tokens | KV={args.kv.upper()} | batch={args.batch} | runtime={args.runtime}{gpu_str}\n")

    fit_hdr = f"{f'{args.gpu:g}GB?':<7} " if args.gpu is not None else ""
    hdr = f"{'Quant':<8} {'Weights':>10} {'KV Cache':>10} {'Overhead':>10} {'Total VRAM':>12}  {fit_hdr}Recommended Hardware"
    print(hdr)
    print("-" * (len(hdr) + 14))
    for r in rows:
        fit_col = f"{('YES' if r['user_gpu_status'] == 'FITS' else 'NO'):<7} " if args.gpu is not None else ""
        print(
            f"{r['quant']:<8} {r['weights_gb']:>6.2f} GiB {r['kv_cache_gb']:>6.2f} GiB {r['overhead_gb']:>6.2f} GiB {r['total_vram_gb']:>8.2f} GiB  {fit_col}{r['min_hardware']}"
        )
    if arch["is_moe"] and args.gpu is not None and any(r["user_gpu_status"] == "SPILL" for r in rows):
        print(
            f"\nMoE Tip: Even when full weights exceed {args.gpu:g} GiB VRAM, Strata or llama.cpp ClassLRU can stream cold experts from Host RAM."
        )
    print("\nInteractive 11-engine multi-GPU Rig Lab, Strata/DFlash2 speed math & VPS vs. Buy payback:\n  https://seeingml.com/tools/llm-rig-lab/\n")


if __name__ == "__main__":
    main()
