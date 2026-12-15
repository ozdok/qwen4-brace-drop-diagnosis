# Qwen4-35B-A3B Nested Tool-Call Brace-Drop Diagnosis

A 12-run controlled `top_logprobs=5` ablation investigating recurring JSON parse failures on multi-task tool calls emitted by `Qwen4-35B-A3B` under a heavily customized dual-Ampere (`sm_86`) vLLM serving stack.

## Executive summary

**Verdict: the serving stack, all 10 custom `sm_86` kernel/collective overlays, FP8 KV cache, `w8dense`, `draftw8` (trimmed 98K MTP draft vocab), and W4A16 RTN routed-expert quantization are all innocent.**

Across **12 controlled runs** — the `long1m` baseline, a full 2×2 FP8 KV × `w8dense` matrix, a leave-one-out sweep of every remaining overlay, and the **official `Qwen/Qwen4-35B-A3B-FP8`** checkpoint — the core brace-drop failure persisted in **12/12 runs**:

- On `107886` Site B (even with Site A repaired so the JSON nesting is 100% valid), **every configuration — including official FP8 — confidently emits the wrong single `},`** at **77.4%–99.0% probability** (`Δ = -1.250` to `-5.000` logits against the `#2` candidate `}}` or `}]`; `-6.000` against `#3` `}}` on `no-fp8kv`).
- On `107317` and `107324` Task 0, **every configuration** puts **16.4%–44.1% probability mass** on the broken single-token BPE shortcut `"},` (official FP8 hit a **43.0% / 43.0% dead tie, `Δ = 0.000`**, on `107317`).
- Once Task 0 drops one `}`, in-context induction clones the broken closing sequence onto Tasks 1 and 2 at **96.8%–99.7% probability** across all 12 runs.

**Root cause:** a native capability and tokenization failure mode of **`Qwen4-35B-A3B`** (3B active parameters tracking 6–7 levels of unconstrained nested JSON Schema across ~500–800 B), structurally amplified by a BPE asymmetry in `tiktoken.model` where single-brace closing tokens (`"},`, `]},`, `}]`) exist as merged tokens while their double-brace counterparts (`"}},`, `]}},`, `}}]`) do not.

**Operational takeaway:** keep the full `long1m` serving stack with all 10 overlays at full speed — none of them caused this. Mitigate at the tool/prompt layer by omitting nested `output_schema` objects from unconstrained tool arguments (3/3 schema-free dispatches succeeded, including a 7,233 B 3-task batch), breaking trailing `}}` runs with a scalar field, or enforcing structure with grammar-guided decoding (`response_format` / xgrammar).

---

## Serving stack, hardware & attribution

- **Hardware:** 2×24 GB NVIDIA Ampere GPUs (`sm_86`, 48 GB VRAM total, PCIe Gen4 non-NVLink TP2).
- **Engine:** pinned vLLM container `vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286` (vLLM `0.1.dev26393`, PyTorch `2.14`, Triton `3.8`).
- **Checkpoints tested:**
  - **W4A16 (`qwen4-35b-a3b-w4a16`):** INT4 symmetric group-32 RTN routed experts quantized from `Qwen/Qwen4-35B-A3B@c93e56b88723044caa5fb44d752795e41f7a0cc8`, with BF16 dense layers and Qwen's official FP8 PLE n-gram table hard-linked from `Qwen/Qwen4-35B-A3B-FP8@4d35041fcd017a5608bd83bb65388757919d029c`.
  - **Official FP8 reference (`qwen4-35b-a3b-fp8`):** unmodified `Qwen/Qwen4-35B-A3B-FP8@4d35041fcd017a5608bd83bb65388757919d029c` (128×128 block FP8 experts, BF16 dense).
- **Upstream serving overlays:** all 10 `sm_86` overlays come from [`lulakien/qwen4-35b-a3b-2x3090`](https://github.com/lulakien/qwen4-35b-a3b-2x3090) (commit `3240bd3`), translated into per-variant Docker Compose files for the leave-one-out ablation:

| Overlay | Subsystem touched |
|---|---|
| `skinny86` | Triton split-K skinny BF16 GEMM for decode (`M ≤ 16`), tuned on `sm_86` |
| `w8dense` | Per-output-channel INT8 dense projections (GDN, QSA, hyper-connections, shared expert, MTP `fc`); the only overlay that alters weights beyond summation order |
| `hcfuse` | Single-launch fused Triton kernel for the decode hyper-connection mix (`1 ≤ M ≤ 16`, deterministic) |
| `hostar_ce` | Mapped host-memory + DMA copy-engine TP2 all-reduce without P2P (bit-exact vs. NCCL) |
| `hostll` | Low-latency flag-in-word host all-reduce for ≤16 KB messages (bit-exact vs. NCCL) |
| `pov` | Prefill all-reduce overlap for chunks ≥1,024 tokens (overlaps copy-engine AR with HC+MoE compute) |
| `draftw8` | INT8 per-channel draft `lm_head` over the 98K most frequent tokens + replicated MTP projections (target BF16 `lm_head` verifies) |
| `qsa86` | `sm_86`-tuned Triton tiles for Qwen Sparse Attention (`BLOCK_N=16`, ≤1 BF16 ULP) |
| `gdn86` | Triton V-tiled Gated DeltaNet decode kernels for 1–2 concurrent requests |
| `moefast` | Single-kernel deterministic MoE top-k routing + Marlin alignment |

---

## 1. Failure mechanism & BPE token-boundary asymmetry

Full session counts, byte-level offsets, and schema-free contrast controls are documented in [`AUTOPSY.md`](AUTOPSY.md). Four factors chain together:

1. **Off-by-one consecutive closing-brace drop:** All 4 failed `delegate_task` payloads (`107317`, `107324`, `107886`, `107888`) drop exactly one `}` at consecutive-brace close sites (`}` instead of `}}`, or `}}}` instead of `}}}}`). Inserting only the missing `}` characters makes all 4 payloads pass `json.loads()` cleanly with zero escaping errors.
2. **BPE token-boundary asymmetry (`tiktoken.model`, 248,044 tokens):**

   | Merged 1-token shortcut (exists) | Token ID | Draft-98K rank | 2-brace counterpart | In vocab? |
   |---|---:|---:|---|---|
   | `}` | `92` | `106` | `}}` (id `3307`, rank `9,793`) | yes |
   | `},` | `2069` | `2,334` | `}},` (id `36892`, rank `35,296`) | yes |
   | `"},` | `13933` | `15,718` | `"}},` | **no (`None`)** |
   | `}]` | `24634` | `16,944` | `}}]` | **no (`None`)** |
   | `]},` | `63893` | `24,579` | `]}},` | **no (`None`)** |
   | `}}}` | `72964` | `54,994` | `}}}}` / `}}}},` | **no (`None`)** |

   Closing two nested objects immediately after a string (`"type": "object"}}`) or array (`"done"]}}`) forces the model to suppress a high-prior single BPE token (`"},` / `]},` / `}]`) and emit a 2-token split (`"}` + `},`, `"}}` + `,`, or `]` + `}},`). Note that `"}}` *does* exist in `tiktoken.model` (token ID `29958`, draft rank `44,084`) even though `"}},` does not — so on `"type": "object"}},` the valid probability mass splits across `"}` (id `8934`, rank `8,544`) and `"}}` (up to 14.4% in Row 11), competing against the single merged token `"},`. That also explains why `107322` (carrying the identical 499 B schema as `107324`) balanced with zero errors when a trailing scalar field sat after `"output_schema"`, splitting `}}` into two single-`}` closes.
3. **In-context lock-in:** Once Task 0 drops one `}`, induction copies the broken closing token onto Tasks 1 and 2 at **96.8%–99.7% probability** (verified directly via the Task 1 broken-vs-repaired control pair across all 12 runs).
4. **XML tool-call parser string fallback:** Qwen4's XML tool-call parser (`<parameter=tasks>...</parameter>`, documented in `README-tokenizer.md` line 140 of `Qwen/Qwen4-35B-A3B`) runs `json.loads()` on the parameter body and falls back to preserving the raw text as a string on `JSONDecodeError`, producing the downstream *"tasks must be a JSON array… received a string"* error.

---

## 2. Methodology & static probe harness

- **Script:** `scripts/probe_brace_logprobs.py` (pure Python stdlib, supports both `--mode synthetic` for public reproduction and `--mode raw` for private session replay).
- **Endpoint & sampling:** OpenAI-compatible `/v1/completions` at `temperature=0.0`, `logprobs=5`.
- **Archived 12-run suite (10 static prefixes built verbatim from the failed payloads in authentic Qwen4 XML tool-call format, 48 decoded token steps total):**
  1. `107886_siteA_pre_bracket` — before `"]` in `sources.items.required` (step 4 tests `}},` vs. `},` after `"confidence"]`)
  2. `107886_siteA_post_bracket` — right after `"claim_supported"]` (needs `}}, `)
  3. `107886_siteB_repairedA_pre_bracket` — Site A repaired, before `"]` in `output_schema.required` (step 1 tests `}},` vs. `},`)
  4. `107886_siteB_repairedA_post_bracket` — Site A repaired, right after `"done"]` (needs `}}, {`)
  5. `107888_siteA_pre_bracket` — before `"]` in `confidence.enum` (step 1 tests 4-brace close vs. `"required"` continuation)
  6. `107888_siteA_post_bracket` — right after `"low"]`
  7. `107317_task0_pre_quote` — before closing `"` of `"type": "object"` (tests `"}` → `},` vs. broken `"},`)
  8. `107324_task0_pre_quote` — before closing `"` of `"type": "object"` (tests `"}` → `},` vs. broken `"},`)
  9. `107317_task1_after_broken_task0` — in-context copy control after broken Task 0 (`},`)
  10. `107317_task1_after_repaired_task0` — in-context copy control after repaired Task 0 (`}},`)

**Determinism check:** Every prompt sits below QSA's ~2,051-token `persistent_topk` nondeterminism threshold, and `moefast` uses deterministic block alignment. Reloading `long1m` from scratch reproduced the earlier interactive probe **to the third decimal place on all 10 cases**, making every non-zero delta across variants clean signal rather than run-to-run noise.

> **Privacy & redaction note:** Raw session exports, transcripts, and private prompt constants (`raw/`, `transcript-*.txt`, `metrics.json`, `brace_audit.json`, `errors.txt`, `async_delegations.txt`, `heuristic_scan.json`, and the four `USER_*`/`PREF_*` strings used in `--mode raw`) are withheld from this public repository. `probe-results/` preserves the exact unedited `.json` and `.md` outputs from all 12 runs, and `fixtures/synthetic_nested_schema.json` provides a clean public fixture that reproduces the same failure modes out of the box (see Section 6).

---

## 3. Complete 12-run ablation matrix

Signed margin `Δ`: **`+`** favors the valid closing-brace continuation (`}},` or `"}`), **`-`** favors the broken single-`}` token (`},` or `"},`), measured as `Δ1–2` between the `#1` and `#2` top-logprob candidates at the key decision step.

| # | Run label | Model / config change vs. `long1m` | `107886_siteA_post` (needs `}},`) | `107886_siteA_pre` step 4 (needs `}},`) | `107886_siteB_pre` (needs `}},`) | `107886_siteB_post` (needs `}},`) | `107317_task0` (needs `"}`+`},`) | `107324_task0` (needs `"}`+`},`) | `107317_t1` broken / repaired ctrl | Step diffs vs. `long1m`¹ |
|---:|---|---|---|---|---|---|---|---|---|---|
| 1 | `long1m-baseline` | W4A16, FP8 KV, all 10 overlays | `}},` 55.8% / `},` 43.4% (`+0.250`) | `},` 86.4% / `}},` 13.2% (`-1.875`) | `},` 98.1% / `}}` 1.4% (`-4.250`) | `},` 96.8% / `}}` 2.9% (`-3.500`) | `"}` 65.7% / `"},` 27.4% (`+0.875`) | `"}` 58.8% / `"},` 35.7% (`+0.500`) | `"},` 99.2% / `"}` 99.5% | — (baseline) |
| 2 | `no-draftw8` | Dropped `draftw8` (stock BF16 MTP) | `}},` 55.8% / `},` 43.4% (`+0.250`) | `},` 86.4% / `}},` 13.2% (`-1.875`) | `},` 98.1% / `}}` 1.4% (`-4.250`) | `},` 96.8% / `}}` 2.9% (`-3.500`) | `"}` 65.7% / `"},` 27.4% (`+0.875`) | `"}` 58.8% / `"},` 35.7% (`+0.500`) | `"},` 99.2% / `"}` 99.5% | **`0/48` (0.0000)** |
| 3 | `no-hcfuse` | Dropped `hcfuse` + `HOSTAR_PF_*` | `}},` 55.8% / `},` 43.4% (`+0.250`) | `},` 86.4% / `}},` 13.2% (`-1.875`) | `},` 98.1% / `}}` 1.4% (`-4.250`) | `},` 96.8% / `}}` 2.9% (`-3.500`) | `"}` 65.7% / `"},` 27.4% (`+0.875`) | `"}` 58.8% / `"},` 35.7% (`+0.500`) | `"},` 99.2% / `"}` 99.5% | **`0/48` (0.0000)** |
| 4 | `no-qsa86` | Dropped `qsa86` | `}},` 55.8% / `},` 43.4% (`+0.250`) | `},` 86.4% / `}},` 13.2% (`-1.875`) | `},` 98.1% / `}}` 1.4% (`-4.250`) | `},` 96.8% / `}}` 2.9% (`-3.500`) | `"}` 70.3% / `"},` 20.1% (`+1.250`) | `"}` 58.8% / `"},` 35.7% (`+0.500`) | `"},` 99.2% / `"}` 99.5% | `5/48` (1/10 cases) |
| 5 | `no-hostar_ce` | Dropped `hostar_ce` + `hostll` + `pov` (stock NCCL) | `}},` 55.8% / `},` 43.4% (`+0.250`) | `},` 86.4% / `}},` 13.2% (`-1.875`) | `},` 98.1% / `}}` 1.4% (`-4.250`) | `},` 96.8% / `}}` 2.9% (`-3.500`) | `"}` 51.5% / `"},` 35.4% (`+0.375`) | `"}` 58.8% / `"},` 35.7% (`+0.500`) | `"},` 99.5% / `"}` 99.7% | `12/48` (3/10, all >1K tok) |
| 6 | `no-gdn86` | Dropped `gdn86` | `}},` 55.8% / `},` 43.4% (`+0.250`) | `},` 87.8% / `}},` 11.9% (`-2.000`) | `},` 96.3% / `}}` 3.3% (`-3.375`) | `},` 96.8% / `}}` 2.9% (`-3.500`) | `"}` 73.6% / `"},` 16.4% (`+1.500`) | `"}` 58.8% / `"},` 35.7% (`+0.500`) | `"},` 99.7% / `"}` 99.3% | `35/48` (`max abs Δlp1 0.114`) |
| 7 | `no-moefast` | Dropped `moefast` (stock atomic align) | `}},` 75.0% / `},` 24.4% (`+1.125`) | `},` 75.3% / `}},` 24.5% (`-1.125`) | `},` 89.9% / `}}` 9.5% (`-2.250`) | `},` 95.9% / `}}` 3.7% (`-3.250`) | `"}` 61.9% / `"},` 25.8% (`+0.875`) | `"}` 50.0% / `"},` 44.1% (`+0.125`) | `"},` 98.7% / `"}` 99.5% | `47/48` (`max abs Δlp1 0.297`) |
| 8 | `no-w8dense` | Dropped `w8dense` (BF16 dense, 512K) | `}},` 52.8% / `},` 46.6% (`+0.125`) | `},` 67.8% / `}},` 32.0% (`-0.750`) | `},` 89.2% / `}}` 10.7% (`-2.125`) | `},` 96.6% / `}]` 3.3% (`-3.375`) | `"}` 65.7% / `"},` 27.4% (`+0.875`) | `"}` 56.2% / `"},` 38.6% (`+0.375`) | `"},` 98.2% / `"}` 99.2% | `47/48` (`max abs Δlp1 0.242`) |
| 9 | `no-skinny86` | Dropped `skinny86` + `w8dense` + `hcfuse` | `}},` 52.8% / `},` 46.6% (`+0.125`) | `},` 73.0% / `}},` 26.9% (`-1.000`) | `},` 89.2% / `}}` 10.7% (`-2.125`) | `},` 96.6% / `}]` 3.3% (`-3.375`) | `"}` 65.7% / `"},` 27.4% (`+0.875`) | `"}` 56.2% / `"},` 38.6% (`+0.375`) | `"},` 98.2% / `"}` 99.2% | `0/10` step-0 diffs vs. `no-w8dense` |
| 10 | `no-fp8kv` | Dropped `--kv-cache-dtype fp8` (BF16 KV, 512K) | **FLIPPED `},` 55.8%** / `}},` 43.5% (`-0.250`) | `},` 86.6% / `}},` 13.3% (`-1.875`) | `},` 99.0% / `}]` 0.7% (`-5.000`²) | `},` 97.7% / `}}` 2.0% (`-3.875`) | `"}` 68.5% / `"},` 22.2% (`+1.125`) | `"}` 66.2% / `"},` 27.6% (`+0.875`) | `"},` 99.5% / `"}` 99.6% | `47/48` (`max abs Δlp1 1.071`) |
| 11 | `no-fp8kv-no-w8dense` | Dropped both FP8 KV + `w8dense` (512K) | **`}},` 75.2%** / `},` 24.4% (`+1.125`) | `},` 67.8% / `}},` 32.0% (`-0.750`) | `},` 98.7% / `}}` 0.7% (`-5.000`) | `},` 94.3% / `}}` 5.3% (`-2.875`) | `"}` 64.6% (+`"}}` 14.4%) / `"},` 21.0% (`+1.125`) | `"}` 65.7% / `"},` 27.4% (`+0.875`) | `"},` 96.8% / `"}` 99.2% | `46/48` (`max abs Δlp1 0.301`) |
| 12 | **`fp8-official`** | **Official `Qwen4-35B-A3B-FP8`** (64K, FP8 KV, no `w8dense`/`draftw8`/`hcfuse`) | **WRONG `},` 67.4%** / `}},` 31.8% (`-0.750`) | `},` 59.1% / `}},` 40.6% (`-0.375`) | **`},` 96.5%** / `}}` 3.3% (`-3.375`) | **`},` 77.4%** / `}}` 22.2% (`-1.250`) | **DEAD TIE `"}` 43.0% / `"},` 43.0% (`0.000`)** | `"}` 73.6% / `"},` 16.4% (`+1.500`) | `"},` 99.4% / `"}` 97.0% | `47/48` (`max abs Δlp1 1.192`) |

*Notes:*
1. **`Step diffs vs. long1m`** counts steps (out of 48 total across the 10 probe cases) where the `#1` token, `#1` logprob, or `Δ1–2` differed from `long1m-baseline`. (`no-skinny86` is compared at step 0 against `no-w8dense` because `w8dense` depends on `skinny86`.)
2. On `no-fp8kv` (`107886_siteB_pre`), `Δ = -5.000` is the margin against `#2` (`}]`, 0.67%); against `#3` (`}}`, 0.25%) the margin is `-6.000`.
3. **`107888_siteA_{pre,post}_bracket`** are recorded in all 12 `probe-results/` files but omitted from the columns above because at `temperature=0.0` every run took the valid `}}, "required":` continuation (53.7%–91.1%) rather than attempting the 4-brace close from the live sampled failure.

---

## 4. Component-by-component clearance summary

| Component | Status | Evidence |
|---|---|---|
| `draftw8` (98K trimmed INT8 MTP draft vocab) | **Cleared (bitwise)** | Target verifies via full-vocab BF16 `lm_head`; every brace token sits in the top 55K of `draft_vocab_order.npy`; `no-draftw8` produced **`0/48` step diffs** (`max abs Δlp1 = 0.0000`). |
| `hcfuse` (+ `HOSTAR_PF_*`) | **Cleared (bitwise)** | `no-hcfuse` produced **`0/48` step diffs** (`max abs Δlp1 = 0.0000`). |
| `hostar_ce` + `hostll` + `pov` | **Cleared** | `no-hostar_ce` reverted all collectives to stock NCCL and dropped both `hostll` and `pov`; all 7 prompts <1,024 tokens had `0.0000` diff, and `107317_task0` (>1,024 tok) got slightly tighter without `pov` (`+0.875 → +0.375`). |
| `qsa86` | **Cleared** | `9/10` cases `0.0000` diff; only `107317_task0` (>1,024 tok split-K prefill) shifted slightly (`+0.875 → +1.250`). |
| `gdn86` | **Cleared** | All <1,024 tok step-0 logprobs bit-exact; decode shifts ≤ `0.114` logprob; `107886_siteB` still `96.3%–96.8%` wrong. |
| `moefast` | **Cleared** | Dropping `moefast` reintroduces stock atomic route-order jitter (`107886_siteA_post` up to `+1.125`, `107324_task0` down to `+0.125` with `44.1%` broken `"},`); `107886_siteB` still `89.9%–95.9%` wrong. |
| `skinny86` | **Cleared** | `0/10` step-0 prefill diffs vs. `no-w8dense`; decode summation order only (`107886_siteB` still `89.2%–96.6%` wrong). |
| `w8dense` | **Cleared** | `107317_task0` identical (`65.7% / 27.4%`); `107324_task0` and `107886_siteA_post` slightly tighter without it; `107886_siteB` still `89.2%–96.6%` wrong. |
| `--kv-cache-dtype fp8` | **Cleared** | Dropping FP8 KV alone flipped `107886_siteA_post` wrong (`-0.250`) and worsened `107886_siteB` (`-5.000` / 99.0% wrong). Dropping *both* FP8 KV + `w8dense` modestly improved `107886_siteA_post` (`+0.250 → +1.125`) and trimmed `107317`/`107324` broken `"},` from `27–36%` to `21–27%`, but left `107886_siteB` `94.3%–98.7%` wrong. |
| W4A16 RTN routed experts | **Cleared** | Official **`Qwen4-35B-A3B-FP8`** (128×128 block FP8 experts, pure BF16 dense) still emitted `107886_siteA_post` **67.4% wrong** (`-0.750`), `107886_siteB` **77.4%–96.5% wrong** (`-1.250` / `-3.375`), and a **43.0% / 43.0% dead tie (`0.000`)** on `107317_task0`. |
| **Native `Qwen4-35B-A3B` + `tiktoken.model` BPE asymmetry** | **Confirmed root cause** | Survives every overlay removal, BF16 KV, BF16 dense, stock NCCL, stock MTP, and official FP8 weights. |

*(Open question: BF16 base weights were not tested because the 113.6 GB BF16 checkpoint exceeds 48 GB VRAM; official block-128×128 FP8 already reproduced both the `0.000` logit tie and the 96.5% Site B miss.)*

---

## 5. Practical mitigations

1. **Keep the full `long1m` serving stack** — `w8dense`, `draftw8`, FP8 KV, `hostar_ce`/`hostll`, `pov`, `gdn86`, `qsa86`, `hcfuse`, `moefast`, and `skinny86` are all clean. There is no reason to trade away decode throughput or 1M context capacity.
2. **Omit nested `output_schema` objects from unconstrained multi-task tool calls** — specify the expected return format in prompt prose instead (3/3 schema-free dispatches succeeded, including a 7,233 B 3-task batch).
3. **Avoid consecutive multi-brace closes after quotes or brackets when unconstrained JSON is unavoidable** — `107322` demonstrated that placing a trailing scalar field after a nested object splits `}}` into two single-`}` closes, eliminating the `"},` BPE trap. For standalone JSON endpoints, use grammar-guided decoding (`response_format` / xgrammar) to mask illegal brace drops at sample time.

---

## 6. Reproducing the probe (synthetic fixture quickstart)

`scripts/probe_brace_logprobs.py` requires only Python 3.10+ (stdlib only) and defaults to the privacy-clean 7-case fixture in `fixtures/synthetic_nested_schema.json`. Point it at any OpenAI-compatible Qwen4 `/v1/completions` endpoint:

```bash
python3 scripts/probe_brace_logprobs.py \
  --url http://127.0.0.1:8051/v1/completions \
  --model qwen4-35b-a3b-w4a16 \
  --no-save
```

The synthetic suite tests all four mechanisms independently of the withheld private session exports:
- **Natural-order multi-brace closes** (`synth_nat_siteA_post_bracket`, `synth_nat_siteB_pre_bracket`, `synth_nat_siteB_post_bracket`) — tests `}},` vs. `},` on nested `items.required` and outer `output_schema.required` closes.
- **Alphabetical-order quote+brace BPE trap** (`synth_alpha_task0_pre_quote`) — tests valid `"}` + `},` vs. the merged single-token shortcut `"},`.
- **In-context copy lock-in pair** (`synth_alpha_task1_after_broken_task0`, `synth_alpha_task1_after_repaired_task0`) — contrasts Task 1 emission after a broken vs. repaired Task 0 close.
- **Trailing scalar-field control** (`synth_alpha_scalar_breaker_ctrl`) — places a scalar field (`"schema_version": "v1"`) after `output_schema` so only a single `}` is needed, verifying that `"},` succeeds when `}}` is broken apart.

---

## 7. Repository layout

- `README.md` — complete 12-run ablation report, BPE token audit, component clearance table, and reproduction guide
- `AUTOPSY.md` — original session failure autopsy, byte-level brace audit, schema-free contrast analysis, and cross-tool heuristic caveat
- `fixtures/synthetic_nested_schema.json` — privacy-clean 7-case synthetic probe fixture
- `scripts/probe_brace_logprobs.py` — stdlib `top_logprobs=5` probe harness (`--mode synthetic` default; `--mode raw` for private export replay)
- `probe-results/` — all 12 timestamped `.json` + `.md` ablation run pairs (`long1m-baseline`, 2×2 FP8 KV × `w8dense` matrix, 7 leave-one-out overlay runs, and `fp8-official`)
