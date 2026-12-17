import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const ROOT = path.resolve(import.meta.dirname, "..");
const NODE_BIN = path.join(ROOT, "bin/llm-vram-check.js");
const PYTHON_BIN = process.env.PYTHON_BIN || "python3";

// 1. Zero em dashes (U+2014) across all shipped files
const CHECK_FILES = [
  "bin/llm-vram-check.js",
  "llm_vram_check/cli.py",
  "llm_vram_check/__init__.py",
  "package.json",
  "pyproject.toml",
  "README.md",
];
for (const rel of CHECK_FILES) {
  const txt = fs.readFileSync(path.join(ROOT, rel), "utf8");
  assert.ok(!txt.includes("\u2014"), `Forbidden em dash (U+2014) found in ${rel}`);
}
console.log("PASS: 0 em dashes across all shipped files");

// 2. Version sync & CLI --version parity across all 4 declarations
const pkgVersion = JSON.parse(fs.readFileSync(path.join(ROOT, "package.json"), "utf8")).version;
const pyprojectTxt = fs.readFileSync(path.join(ROOT, "pyproject.toml"), "utf8");
const initPyTxt = fs.readFileSync(path.join(ROOT, "llm_vram_check/__init__.py"), "utf8");
const pyprojectMatch = pyprojectTxt.match(/^version\s*=\s*"([^"]+)"/m);
const initPyMatch = initPyTxt.match(/^__version__\s*=\s*"([^"]+)"/m);
assert.equal(pyprojectMatch?.[1], pkgVersion, "pyproject.toml version must match package.json");
assert.equal(initPyMatch?.[1], pkgVersion, "llm_vram_check/__init__.py version must match package.json");

const nodeVer = execFileSync("node", [NODE_BIN, "--version"], { encoding: "utf8" }).trim();
const pyVer = execFileSync(PYTHON_BIN, ["-m", "llm_vram_check.cli", "--version"], { cwd: ROOT, encoding: "utf8" }).trim();
assert.equal(nodeVer, `llm-vram-check ${pkgVersion}`);
assert.equal(pyVer, nodeVer);
console.log(`PASS: Version sync & parity (${nodeVer})`);

// 3. Offline architecture & math parity fixtures covering every 2026 architecture
const FIXTURES = [
  {
    name: "Llama-3.1-8B-GQA",
    params: 8.03,
    flags: ["--ctx", "16384", "--kv", "fp16", "--gpu", "24", "--runtime", "local"],
    config: {
      model_type: "llama",
      hidden_size: 4096,
      num_hidden_layers: 32,
      num_attention_heads: 32,
      num_key_value_heads: 8,
      head_dim: 128,
      vocab_size: 128256,
      intermediate_size: 14336,
    },
    expectAttn: "GQA",
  },
  {
    name: "Gemma-3-27B-SWA",
    params: 27.4,
    flags: ["--ctx", "131072", "--kv", "fp16", "--gpu", "24", "--runtime", "local"],
    config: {
      model_type: "gemma3",
      text_config: {
        model_type: "gemma3_text",
        hidden_size: 5376,
        num_hidden_layers: 62,
        num_attention_heads: 32,
        num_key_value_heads: 16,
        head_dim: 128,
        sliding_window: 1024,
        sliding_window_pattern: 6,
        vocab_size: 262208,
      },
    },
    expectAttn: "Hybrid SWA",
  },
  {
    name: "Gemma-4-E4B-SharedKV-EmbedFloor",
    params: 4.5,
    flags: ["--ctx", "65536", "--kv", "fp16", "--gpu", "8", "--runtime", "unified"],
    config: {
      model_type: "gemma4",
      text_config: {
        hidden_size: 2560,
        num_hidden_layers: 42,
        num_attention_heads: 8,
        num_key_value_heads: 4,
        head_dim: 256,
        global_head_dim: 512,
        num_global_key_value_heads: 2,
        sliding_window: 512,
        num_kv_shared_layers: 18,
        vocab_size: 262144,
        tie_word_embeddings: true,
        layer_types: [
          ...Array(4).fill("full_attention"),
          ...Array(20).fill("sliding_attention"),
          ...Array(18).fill("sliding_attention"),
        ],
      },
    },
    expectAttn: "Hybrid SWA",
    checkEmbedFloor: true,
  },
  {
    name: "DeepSeek-R1-671B-MLA-MoE",
    params: 671,
    flags: ["--ctx", "131072", "--kv", "q4", "--batch", "2", "--runtime", "serving"],
    config: {
      model_type: "deepseek_v3",
      hidden_size: 7168,
      num_hidden_layers: 61,
      num_attention_heads: 128,
      kv_lora_rank: 512,
      qk_rope_head_dim: 64,
      qk_nope_head_dim: 128,
      v_head_dim: 128,
      n_routed_experts: 256,
      num_experts_per_tok: 8,
      vocab_size: 129280,
    },
    expectAttn: "MLA",
  },
  {
    name: "DeepSeek-V4.1-Flash-CSA2-1M",
    params: 300,
    flags: ["--ctx", "1048576", "--kv", "fp16", "--gpu", "192", "--runtime", "local"],
    config: {
      model_type: "deepseek_v4",
      hidden_size: 5120,
      num_hidden_layers: 40,
      num_attention_heads: 64,
      num_key_value_heads: 1,
      head_dim: 512,
      qk_rope_head_dim: 64,
      sliding_window: 128,
      kv_source_layer_ids: [2, 8, 14, 20],
      compress_ratios: Array.from({ length: 40 }, (_, i) => (i === 20 ? 1 : 2)),
      n_routed_experts: 256,
      num_experts_per_tok: 8,
    },
    expectAttn: "CSA2",
  },
  {
    name: "NoPE-MLA-DSA-Indexer",
    params: 120,
    flags: ["--ctx", "131072", "--kv", "fp8", "--runtime", "serving"],
    config: {
      model_type: "deepseek_v32",
      hidden_size: 6144,
      num_hidden_layers: 48,
      num_attention_heads: 64,
      kv_lora_rank: 512,
      mla_use_nope: true,
      qk_rope_head_dim: 0,
      index_topk: 2048,
      index_kpool: 4,
      index_head_dim: 128,
    },
    expectAttn: "MLA (NoPE)",
  },
  {
    name: "Qwen3.5-35B-A3B-Hybrid-DeltaNet-MoE",
    params: 35,
    flags: ["--ctx", "65536", "--kv", "q8", "--gpu", "16", "--runtime", "local"],
    config: {
      model_type: "qwen3_5_moe",
      hidden_size: 2048,
      num_hidden_layers: 40,
      num_attention_heads: 16,
      num_key_value_heads: 2,
      head_dim: 256,
      num_experts: 256,
      num_experts_per_tok: 8,
      layer_types: Array.from({ length: 40 }, (_, i) => (i % 4 === 3 ? "full_attention" : "linear_attention")),
    },
    expectAttn: "Hybrid SSM+GQA",
  },
  {
    name: "Llama-4-Scout-iRoPE",
    params: 109,
    flags: ["--ctx", "131072", "--kv", "fp16", "--runtime", "serving"],
    config: {
      model_type: "llama4",
      text_config: {
        hidden_size: 5120,
        num_hidden_layers: 48,
        num_attention_heads: 40,
        num_key_value_heads: 8,
        head_dim: 128,
        attention_chunk_size: 8192,
        no_rope_layers: Array.from({ length: 48 }, (_, i) => (i % 4 === 3 ? 0 : 1)),
        num_local_experts: 16,
        num_experts_per_tok: 1,
      },
    },
    expectAttn: "Chunked iRoPE",
  },
];

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "llm-vram-check-test-"));
try {
  for (const fx of FIXTURES) {
    const cfgPath = path.join(tmpDir, `${fx.name}.json`);
    fs.writeFileSync(cfgPath, JSON.stringify(fx.config));
    const cliArgs = ["--config", cfgPath, "--params", String(fx.params), ...fx.flags, "--json"];

    const nodeOut = JSON.parse(execFileSync("node", [NODE_BIN, ...cliArgs], { encoding: "utf8" }));
    const pyOut = JSON.parse(
      execFileSync(PYTHON_BIN, ["-m", "llm_vram_check.cli", ...cliArgs], { cwd: ROOT, encoding: "utf8" })
    );

    assert.deepEqual(nodeOut, pyOut, `Node vs Python JSON mismatch on ${fx.name}`);
    assert.equal(nodeOut.architecture.attn_type, fx.expectAttn, `${fx.name}: unexpected attn_type`);
    assert.equal(nodeOut.results.length, 11, `${fx.name}: expected 11 quant levels`);
    if (fx.checkEmbedFloor) {
      const q4 = nodeOut.results.find((r) => r.quant === "Q4_K_M");
      assert.ok(q4.bpw > 4.85, `${fx.name}: expected low-bit GGUF embedding floor to raise Q4_K_M bpw > 4.85 (got ${q4.bpw})`);
    }
    const q4 = nodeOut.results.find((r) => r.quant === "Q4_K_M");
    console.log(
      `PASS: ${fx.name.padEnd(36)} attn=${nodeOut.architecture.attn_type.padEnd(15)} Q4_K_M=${q4.total_vram_gb.toFixed(2)} GiB (W=${q4.weights_gb}, KV=${q4.kv_cache_gb}, OH=${q4.overhead_gb})`
    );
  }
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
}

// 4. Verify human-readable table output has zero em dashes and renders cleanly
const helpOut = execFileSync("node", [NODE_BIN, "--help"], { encoding: "utf8" });
assert.ok(!helpOut.includes("\u2014"), "Em dash found in --help output");
console.log("PASS: All parity & hygiene checks succeeded.");
