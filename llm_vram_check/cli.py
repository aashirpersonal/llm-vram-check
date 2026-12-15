#!/usr/bin/env python3
"""
llm-vram-check — Zero-dependency Python CLI to inspect any Hugging Face model's
exact VRAM & KV-cache requirements (Full GQA, Hybrid SWA, and DeepSeek MLA).

MIT License — Built by SeeingML (https://seeingml.com)
Full 11-engine multi-GPU Rig Simulator: https://seeingml.com/tools/llm-rig-lab/
"""

import argparse
import json
import math
import os
import re
import ssl
import sys
import urllib.request
import urllib.error

QUANT_BPW = [
    ("FP16", 16.0),
    ("FP8", 8.25),
    ("Q8_0", 8.5),
    ("Q6_K", 6.56),
    ("Q5_K_M", 5.68),
    ("Q4_K_M", 4.85),
    ("Q3_K_M", 3.9),
    ("Q2_K", 3.0),
]

KV_BYTES = {"fp16": 2.0, "fp8": 1.0, "q8": 1.06, "q4": 0.56}

GPUS = [
    ("8GB GPU", 8),
    ("12GB GPU", 12),
    ("16GB (4060 Ti/5060 Ti)", 16),
    ("24GB (RTX 3090/4090)", 24),
    ("32GB (RTX 5090)", 32),
    ("48GB (Dual 3090 / A6000)", 48),
    ("80GB (A100/H100)", 80),
    ("128GB Mac / DGX Spark", 96),
    ("192GB+ Multi-GPU / Ultra", 192),
]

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
    headers = {"User-Agent": "llm-vram-check/0.1.0 (https://seeingml.com)"}
    token = os.environ.get("HF_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=15, context=_ssl_context()) as resp:
        return json.loads(resp.read().decode("utf-8"))

def parse_params_from_name(repo_id: str):
    m = re.search(r"(\d+(?:\.\d+)?)\s*[bB](?:\b|[-_])", repo_id)
    return float(m.group(1)) if m else None

def detect_architecture(cfg: dict) -> dict:
    tc = cfg.get("text_config") or cfg
    layers = int(tc.get("num_hidden_layers") or tc.get("n_layer") or 32)
    hidden = int(tc.get("hidden_size") or tc.get("n_embd") or 4096)
    heads = int(tc.get("num_attention_heads") or tc.get("n_head") or 32)
    kv_heads = int(tc.get("num_key_value_heads") or heads)
    head_dim = int(tc.get("head_dim") or (hidden // max(heads, 1)))

    if tc.get("kv_lora_rank") and tc.get("qk_rope_head_dim"):
        return {
            "attn_type": "MLA",
            "layers": layers,
            "kv_heads": 1,
            "head_dim": int(tc["kv_lora_rank"]) + int(tc["qk_rope_head_dim"]),
            "swa_window": None,
            "global_layers": layers,
        }

    swa = tc.get("sliding_window")
    layer_types = tc.get("layer_types")
    pattern = tc.get("sliding_window_pattern")
    if swa and isinstance(layer_types, list):
        g_layers = sum(1 for t in layer_types if t == "full_attention")
        if 0 < g_layers < layers:
            return {"attn_type": "Hybrid SWA", "layers": layers, "kv_heads": kv_heads, "head_dim": head_dim, "swa_window": int(swa), "global_layers": g_layers}
    elif swa and pattern and int(pattern) > 1:
        g_layers = max(1, layers // int(pattern))
        return {"attn_type": f"Hybrid SWA ({int(pattern)-1}:1)", "layers": layers, "kv_heads": kv_heads, "head_dim": head_dim, "swa_window": int(swa), "global_layers": g_layers}
    elif swa and (cfg.get("model_type") == "gemma3" or tc.get("model_type") == "gemma3_text"):
        g_layers = max(1, layers // 6)
        return {"attn_type": "Hybrid SWA (5:1)", "layers": layers, "kv_heads": kv_heads, "head_dim": head_dim, "swa_window": int(swa), "global_layers": g_layers}

    attn_type = "MQA" if kv_heads == 1 else ("GQA" if kv_heads < heads else "MHA")
    return {"attn_type": attn_type, "layers": layers, "kv_heads": kv_heads, "head_dim": head_dim, "swa_window": None, "global_layers": layers}

def calc_kv_gb(arch: dict, ctx: int, kv_prec: str, batch: int) -> float:
    b = KV_BYTES[kv_prec]
    if arch["attn_type"] == "MLA":
        num_bytes = arch["layers"] * arch["head_dim"] * ctx * batch * b
    elif arch["swa_window"]:
        local_layers = arch["layers"] - arch["global_layers"]
        local_ctx = min(ctx, arch["swa_window"])
        num_bytes = (
            2 * arch["global_layers"] * arch["kv_heads"] * arch["head_dim"] * ctx * batch * b
            + 2 * local_layers * arch["kv_heads"] * arch["head_dim"] * local_ctx * batch * b
        )
    else:
        num_bytes = 2 * arch["layers"] * arch["kv_heads"] * arch["head_dim"] * ctx * batch * b
    return num_bytes / 1e9

def recommend_gpu(total_gb: float) -> str:
    for name, vram in GPUS:
        if total_gb <= vram * 0.94:
            return name
    return f"Multi-GPU ({math.ceil(total_gb / 80)}x 80GB+)"

def main():
    parser = argparse.ArgumentParser(
        prog="llm-vram-check",
        description="Inspect any Hugging Face LLM's exact VRAM & KV-cache memory (GQA, Hybrid SWA, MLA).",
        epilog="Full 11-engine multi-GPU Rig Simulator: https://seeingml.com/tools/llm-rig-lab/",
    )
    parser.add_argument("repo", help="Hugging Face repo ID (e.g. Qwen/Qwen2.5-32B-Instruct)")
    parser.add_argument("--ctx", "-c", type=int, default=8192, help="Context window tokens (default: 8192)")
    parser.add_argument("--kv", choices=["fp16", "fp8", "q8", "q4"], default="fp16", help="KV cache precision")
    parser.add_argument("--batch", "-b", type=int, default=1, help="Batch size (default: 1)")
    parser.add_argument("--gpu", "-g", type=float, default=None, help="Target GPU VRAM in GB")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Output JSON")
    args = parser.parse_args()

    repo = re.sub(r"^https?://huggingface\.co/", "", args.repo).strip("/")
    try:
        cfg = fetch_json(f"https://huggingface.co/{repo}/raw/main/config.json")
    except urllib.error.HTTPError as e:
        sys.stderr.write(f"HTTP {e.code} fetching config.json for {repo}. Set HF_TOKEN for gated repos.\n")
        sys.exit(1)

    meta = {}
    try:
        meta = fetch_json(f"https://huggingface.co/api/models/{repo}")
    except Exception:
        pass

    arch = detect_architecture(cfg)
    st_total = (meta.get("safetensors") or {}).get("total")
    params_b = (st_total / 1e9) if st_total else parse_params_from_name(repo)
    if not params_b:
        sys.stderr.write("Could not infer total parameter count from Hugging Face metadata.\n")
        sys.exit(1)

    kv_gb = calc_kv_gb(arch, args.ctx, args.kv, args.batch)
    overhead_gb = 0.8 + 0.015 * (args.ctx / 1024.0) * args.batch

    rows = []
    for quant, bpw in QUANT_BPW:
        w_gb = (params_b * bpw) / 8.0
        tot_gb = w_gb + kv_gb + overhead_gb
        entry = {
            "quant": quant,
            "bpw": bpw,
            "weights_gb": round(w_gb, 2),
            "kv_cache_gb": round(kv_gb, 2),
            "overhead_gb": round(overhead_gb, 2),
            "total_vram_gb": round(tot_gb, 2),
            "min_hardware": recommend_gpu(tot_gb),
        }
        if args.gpu is not None:
            entry["user_gpu_status"] = "FITS" if tot_gb <= args.gpu * 0.94 else "SPILL"
        rows.append(entry)

    if args.as_json:
        print(json.dumps({"repo": repo, "params_b": round(params_b, 2), "architecture": arch, "context": args.ctx, "kv_precision": args.kv, "batch": args.batch, "results": rows, "simulator_url": "https://seeingml.com/tools/llm-rig-lab/"}, indent=2))
        return

    print(f"\nModel:   {repo} (~{params_b:.1f}B params)")
    swa_str = f", SWA={arch['swa_window']}" if arch["swa_window"] else ""
    print(f"Attn:    {arch['attn_type']} ({arch['layers']} layers, {arch['kv_heads']} KV heads, head_dim={arch['head_dim']}{swa_str})")
    gpu_str = f" | target GPU={args.gpu:g} GB" if args.gpu is not None else ""
    print(f"Config:  context={args.ctx:,} tokens | KV={args.kv.upper()} | batch={args.batch}{gpu_str}\n")

    fit_hdr = f"{f'{args.gpu:g}GB?':<7} " if args.gpu is not None else ""
    hdr = f"{'Quant':<8} {'Weights':>9} {'KV Cache':>10} {'Overhead':>10} {'Total VRAM':>12}  {fit_hdr}Recommended Hardware"
    print(hdr)
    print("-" * (len(hdr) + 12))
    for r in rows:
        fit_col = f"{('YES' if r['user_gpu_status'] == 'FITS' else 'NO'):<7} " if args.gpu is not None else ""
        print(f"{r['quant']:<8} {r['weights_gb']:>6.2f} GB {r['kv_cache_gb']:>7.2f} GB {r['overhead_gb']:>7.2f} GB {r['total_vram_gb']:>9.2f} GB  {fit_col}{r['min_hardware']}")
    print("\nInteractive 11-engine multi-GPU Rig Lab, CLI flags & VPS vs. Buy math:\n  https://seeingml.com/tools/llm-rig-lab/\n")

if __name__ == "__main__":
    main()
