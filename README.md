# AutoLoom: Self-Evolving Pretraining Harnesses and Looped Recurrent-Depth SLMs

**AutoLoom** *(named for weaving recurrent architectural loops, optimization dynamics, and systems kernels together under a self-improving memory)* is a portable, anti-cheat-verified research harness for autonomously discovering faster pretraining loops and stronger small language model (SLM) architectures on a single consumer laptop (Apple M1 Pro, 16 GB unified RAM).

- **Project Website:** [shaginhekvs.github.io/autoloom](https://shaginhekvs.github.io/autoloom/) (`docs/index.html`)
- **Hugging Face Checkpoints:** [huggingface.co/shaginhekvs/autoloom-slm-checkpoints](https://huggingface.co/shaginhekvs/autoloom-slm-checkpoints) (12 verified `.safetensors` weights incl. DAPO/GSPO/Weight-Soup + tokenizers + WSP compiler + Model Card)
- **Manuscript (17-page compiled PDF):** [`paper/AutoLoom_Pretraining_SLM_Paper.pdf`](paper/AutoLoom_Pretraining_SLM_Paper.pdf)
- **Offline HTML Paper:** [`paper/index.html`](paper/index.html)
- **Claim Provenance & Figure Manifest:** [`paper/claims.json`](paper/claims.json), [`paper/manifest.json`](paper/manifest.json)

---

## First-Principles Reading Guide (Easy → Holistic)

If you are opening this repository for the first time, read it in **six progressive layers** — starting from the simplest foundational concepts (data and evaluation) and building up to the complete self-evolving harness and public benchmarks.

```mermaid
flowchart TD
    L1["Layer 1: Frozen Data & Anti-Cheat Evaluator<br/>(evaluator/, data/)"]
    L2["Layer 2: Pinned PyTorch Baselines<br/>(baselines/, reference/)"]
    L3["Layer 3: Model & Optimizer Building Blocks<br/>(candidates/)"]
    L4["Layer 4: Self-Evolving Harness & SIM Memory<br/>(harness/)"]
    L5["Layer 5: Public Hugging Face Benchmarks<br/>(benchmarks/)"]
    L6["Layer 6: Raw Evidence Ledger & Paper Pipeline<br/>(research/, paper/)"]

    L1 --> L2 --> L3 --> L4 --> L5 --> L6
```

---

### Layer 1: Frozen Data & Immutable Anti-Cheat Evaluator (`evaluator/`, `data/`)
*Start here to understand what is being measured and why results cannot be gamed.*

1. **Why Bits-Per-Byte (BPB) instead of raw per-token cross-entropy?**
   - Models train using standard per-token cross-entropy loss ($\mathcal{L}_{\text{CE}}$), which minimizes BPB identically for any fixed tokenizer.
   - Across *different* tokenizers (`V = 256` bytes vs. `BPE-4096`/`8192` vs. `50k` GPT-2), raw per-token loss is invalid because shorter tokens are artificially easier to predict.
   - BPB converts total negative log-likelihood from nats to bits ($\div \ln 2$) and divides by **raw UTF-8 bytes**: `8.0 BPB` = random bytes, `1.0 BPB` = 8× lossless compression, `0.50 BPB` = 16× compression, and byte perplexity $= 2^{\text{BPB}}$.
2. **Files to read first:**
   - [`evaluator/prepare_data.py`](evaluator/prepare_data.py): Creates immutable contiguous `enwik8` splits (`90M` train / `5M` val / `5M` sealed test) and records SHA-256 digests in `data/splits_manifest.json`.
   - [`evaluator/prepare_tinystories.py`](evaluator/prepare_tinystories.py): Prepares contiguous local `TinyStories` splits (`80M` train / `4M` val / `4M` sealed test).
   - [`evaluator/eval_frozen.py`](evaluator/eval_frozen.py): The **non-bypassable acceptance evaluator** (SHA-256 pinned in `paper/claims.json`). Enforces three hard anti-cheat guards on every candidate:
     1. **Step-0 Random-Init Provenance:** untrained BPB must sit near uniform entropy ($\approx 8.0$ for $V=256$), blocking pretrained weight smuggling.
     2. **Causal Perturbation Integrity:** mutating a single token at $t_{\text{cut}} = T/2$ must leave all prefix logits unchanged ($\max_{t < t_{\text{cut}}} |\Delta z_t| \le 10^{-3}$) while changing suffix logits ($\max_{t \ge t_{\text{cut}}} |\Delta z_t| > 10^{-6}$), verified both **before and after** training.
     3. **Sealed Holdout Isolation:** training scripts only read the train split; the sealed test split is opened solely for reserved confirmation runs.

---

### Layer 2: Pinned Reference Baselines (`baselines/`, `reference/`)
*Next, see what AutoLoom is measured against so speedup ratios (`10×–37×`) are grounded in real wall-clock runtimes.*

- [`reference/`](reference/): Original upstream `alexcpn/tinytransformer` reference repository.
- [`baselines/run_tinytransformer_orig.py`](baselines/run_tinytransformer_orig.py): Minimalist educational baseline (1-layer Post-LN Transformer, `1.31M` params, PyTorch MPS fp32 → `3.5684` val BPB in `180 s`).
- [`baselines/run_gpt2_clean_baseline.py`](baselines/run_gpt2_clean_baseline.py): Clean, bug-free 6-layer Pre-LN GPT-2 (`10.94M` params, `d=384`, SDPA, AdamW + cosine, MPS fp32 → `3.4169` val BPB in `180.1 s`, `1.6366` sealed test BPB in `1,800 s`).
- [`baselines/run_gpt2_strong_baseline.py`](baselines/run_gpt2_strong_baseline.py): BF16 autocast GPT-2 control on MPS (exposes M1 Pro's lack of native hardware BF16 in PyTorch MPS: `3.6703` val BPB at `12.0k tok/s`).

---

### Layer 3: Core Model, Optimizer & Single-Trial Engine (`candidates/`)
*This is the heart of the neural architecture and training loop — only three self-contained files.*

1. **[`candidates/mlx_architectures.py`](candidates/mlx_architectures.py)** — `ByteLM` & `ModelConfig`:
   - **Standard Hybrid Transformer:** Pre-RMSNorm blocks with strict-causal elementwise depthwise `Conv1d(k=4)` (local n-grams in $O(T)$), RoPE, QK-Norm, $\mathrm{ReLU}^2$ / SwiGLU / xIELU MLPs, Value Residuals ($v \leftarrow (1-\lambda)v + \lambda v_0$), $x_0$ residual mixing, U-Net encoder–decoder skips, untied output head ($\sigma = 0.01$), logit softcapping ($c = 30$), optional residual dropout, and a `causal: bool` switch (for MLM / GPT-BERT experiments).
   - **Looped Recurrent-Depth Transformer (Prelude–Core–Coda):** `Prelude (1L) → Shared Core (1L × 4 fixed loops) → Coda (1L)` = **6 effective layers** in `2.50M` bytes-level parameters (`8.46M` at $d=384$), stabilized with learnable prelude input injection $\alpha_r$ and per-loop step embeddings $e_r$.
2. **[`candidates/mlx_optimizers.py`](candidates/mlx_optimizers.py)** — `HybridMuonAdamW`:
   - Applies $K$-step quintic **Newton-Schulz Muon** orthogonalization (with optional momentum warmup `0.85 → 0.95`) to 2D hidden projection matrices, and decoupled **AdamW** (or **AdEMAMix** for Apertus-style controls) to embeddings, output head, norms, and conv weights.
3. **[`candidates/run_mlx_trial.py`](candidates/run_mlx_trial.py)** — Single-Trial Runner (`TrainConfig`):
   - Runs one bounded wall-clock trial with Warmup–Stable–Decay (`wsd`, `wsd_1sqrt`) or cosine LR schedules, $z$-loss ($10^{-4}$), sequence-length curricula (`128 → 256 → 512`), `compile_split_opt=True` (compiling forward+backward while running Muon eagerly to avoid a 6.7× looped-Muon graph fusion slowdown), and all anti-cheat guards.

---

### Layer 4: The Self-Evolving Harness & Long-Horizon Scaling (`harness/`)
*Now zoom out to see how AutoLoom explores, remembers, evolves, and scales across horizons.*

- **Memory & Search Orchestration:**
  - [`harness/sim_memory.py`](harness/sim_memory.py): Mechanism-grouped **Self-Improvement Memory (SIM)** storing verified working principles and diagnosed dead ends across 6 mechanism families (*systems-throughput*, *optimizer-dynamics*, *architecture-inductive-bias*, *looping-architectures*, *curriculum-scheduling*, *crossover-evolution*).
  - [`harness/evolve_campaign.py`](harness/evolve_campaign.py): Append-only trial ledger and campaign controller.
- **Byte-Level Discovery → Confirmation → Transfer (`enwik8` & `TinyStories`):**
  - [`harness/run_stage1_discovery.py`](harness/run_stage1_discovery.py): Controlled 45 s single-factor ablations isolating untied `lm_head`, Muon + WSD, QK-Norm, and causal Conv1d.
  - [`harness/run_stage2_evolution.py`](harness/run_stage2_evolution.py) & [`harness/run_stage3_evolution.py`](harness/run_stage3_evolution.py): SIM-guided 60 s crossovers, Looped recurrent-depth discovery, FP16 underflow negative finding, split compilation, and fixed vs. progressive loop depth.
  - [`harness/run_confirmation.py`](harness/run_confirmation.py): Reserved **3-seed (`1337, 2026, 4242`) 180 s sealed-test confirmation** (`36.91×` Standard Hybrid, `31.83×` Looped Recurrent-Depth at `1.9235 BPB`).
  - [`harness/run_tinystories_transfer.py`](harness/run_tinystories_transfer.py): Zero-tuning 60 s transfer to `TinyStories` (`29.72×` speedup, `1.4273` sealed test BPB, PPL `2.69` vs. GPT-2 `10.08`).
- **Long-Horizon & Lossless BPE Scaling (30 min → 2 hours):**
  - [`harness/run_long_horizon_apertus.py`](harness/run_long_horizon_apertus.py): 30-minute (`1,800 s`) Apertus-style high token-to-parameter ($D/N > 30\times$) verification comparing Apertus-Style Dense (GQA, xIELU, AdEMAMix, WSD), Clean GPT-2, AutoLoom Standard, and AutoLoom Looped.
  - [`harness/run_stage4_horizon_harness.py`](harness/run_stage4_horizon_harness.py) → [`harness/run_stage7_harness_v23.py`](harness/run_stage7_harness_v23.py): Horizon-generalization ablations (SWA cooldown negative finding, `wsd_1sqrt`, Muon momentum warmup, 2-step Newton-Schulz, async Metal pipelining).
  - [`harness/run_bpe_horizon.py`](harness/run_bpe_horizon.py): **AutoLoom Harness v3** — train-only 100% lossless Byte-Level `BPE-4096` (verified exact byte-for-byte on full 5 MB val & test) achieving `13.99×` (Std) / `11.99×` (Looped) speedup over 30-min Clean GPT-2 and `1.3452` sealed test BPB in 30 min.
  - [`harness/run_2hr_scale.py`](harness/run_2hr_scale.py): 2-hour (`2 × 3,600 s`) scaled verification reaching **`1.2836` sealed test BPB** (PPL `2.43`) with an `8.46M` Looped model (matching the `13.78M` Standard model's `1.2838` with 38.6% fewer parameters).

---

### Layer 5: Public Hugging Face Benchmarks (`benchmarks/`)
*Head-to-head evaluation against published Hugging Face checkpoints, showing the full iterative evolution.*

- **`roneneldan/TinyStories-3M` Track** (512 official `roneneldan/TinyStories` validation stories, exact BPB; HF baseline = `0.6066 BPB`, `8.28M` total params):
  - [`benchmarks/bench_tinystories3m.py`](benchmarks/bench_tinystories3m.py) → [`evolve_tinystories3m.py`](benchmarks/evolve_tinystories3m.py): Fixed `\n\n` formatting mismatch and beat HF with a 17.5% smaller `6.83M` model (`0.6050 BPB` in 40 min).
  - [`evolve_tinystories_v5_20pct.py`](benchmarks/evolve_tinystories_v5_20pct.py) → [`evolve_tinystories_v8_20pct.py`](benchmarks/evolve_tinystories_v8_20pct.py): Scaled to 1M official train stories, lossless `BPE-8192` + `<|endoftext|>`, wide `4L/512d` (`20.99M`, `eff_bs=64` via 2× grad accum, synchronous `mx.eval` to avoid 16 GB swap thrashing, cosine decay, 4.5h) → **`0.5035 BPB`** (**`-17.00%` BPB** vs. HF `TinyStories-3M`, PPL `1.42`).
- **`BabyLM Strict-Small (10M words) → BLiMP` Track** (67 subtasks, 13,400 minimal pairs; HF baseline `BabyLM-community/babylm-baseline-10m-gpt2` = `63.14%`, `98.43M` params):
  - [`benchmarks/bench_babylm_strict_small.py`](benchmarks/bench_babylm_strict_small.py) → [`evolve_babylm_strict_small.py`](benchmarks/evolve_babylm_strict_small.py): `11.61M` Looped causal model (8.5× smaller) beat HF GPT-2 (`63.52%` in 40 min).
  - [`screen_babylm_v5.py`](benchmarks/screen_babylm_v5.py) / [`evolve_babylm_v5_20pct.py`](benchmarks/evolve_babylm_v5_20pct.py): `V=16k` + residual dropout + WSD clean-sentence quality annealing → `64.66%` (`17.90M` Looped causal).
  - [`screen_babylm_v6_gptbert.py`](benchmarks/screen_babylm_v6_gptbert.py) → [`evolve_babylm_v8_25ep_mlm.py`](benchmarks/evolve_babylm_v8_25ep_mlm.py) → [`evolve_babylm_v9_wide_mlm.py`](benchmarks/evolve_babylm_v9_wide_mlm.py): Evolved to 30%-masked MLM with AdamW (`9.02M` params — **10.9× smaller** than HF GPT-2, 35.6 epochs → **`65.41%`**) and a 4-model diverse MLM+Causal ensemble (`67.05M` total — **1.47× smaller** than HF GPT-2 → **`67.61%`**, **`+4.47 pp`**, **`+34.03%`** above random chance).

---

### Layer 6: Immutable Evidence Ledger & Publication Pipeline (`research/`, `paper/`)
*Every number in the paper traces back to raw JSON outputs stored on disk.*

- [`research/enwik8-10x-campaign/`](research/enwik8-10x-campaign/): All raw trial JSONs (`trials/`), SIM memory (`sim_memory.json`), baseline logs (`baselines/`), confirmation summaries, 30-min Apertus runs (`long_horizon_1800s/`), Harness v3 (`harness_v3_bpe4096/`), and 2-hour scaled runs (`scale_3600s/`).
- [`research/hf-benchmarks/`](research/hf-benchmarks/): All raw JSON evaluations, curves, and saved safetensors checkpoints for `tinystories-3m/` and `babylm-strict-small/`.
- [`paper/`](paper/):
  - [`paper/generate_figures.py`](paper/generate_figures.py), [`paper/generate_fig6_posttrain.py`](paper/generate_fig6_posttrain.py), & [`paper/generate_fig7_v4_frontier.py`](paper/generate_fig7_v4_frontier.py): Generates all 7 publication figures directly from verified JSON logs and records `paper/manifest.json`.
  - [`paper/main.tex`](paper/main.tex) & [`paper/references.bib`](paper/references.bib): Two-column conference-style LaTeX manuscript (44 primary citations).
  - [`paper/AutoLoom_Pretraining_SLM_Paper.pdf`](paper/AutoLoom_Pretraining_SLM_Paper.pdf) & [`paper/index.html`](paper/index.html): Compiled 17-page PDF and offline HTML export verified to 0 CRITICAL / 0 MAJOR parity findings.
  - [`paper/claims.json`](paper/claims.json) & [`paper/pdf-build.json`](paper/pdf-build.json): Machine-readable claim-to-artifact provenance ledger and PDF build digest.

---

## Quickstart Commands

```bash
# Activate environment (Python 3.12 + MLX + PyTorch + tokenizers + datasets + transformers)
source .venv/bin/activate

# 1. Prepare frozen enwik8 splits (with SHA-256 manifest)
python evaluator/prepare_data.py

# 2. Run the pinned Clean GPT-2 baseline (180s)
python baselines/run_gpt2_clean_baseline.py

# 3. Run reserved 3-seed sealed-test confirmation on enwik8 (180s)
python harness/run_confirmation.py

# 4. Run 2-hour scaled Harness v3 verification on enwik8 (2 x 3,600s)
python harness/run_2hr_scale.py

# 5. Run public Hugging Face pretraining benchmarks
python benchmarks/evolve_tinystories_v8_20pct.py
python benchmarks/evolve_babylm_v8_25ep_mlm.py

# 6. Run end-to-end from-scratch post-training (SFT + SimPO + Verifiable GRPO)
python posttrain/eval_hf_baselines.py
python posttrain/evolve_tinystories_instruct_grpo.py
python posttrain/evolve_ultrafeedback_simpo_v3.py
python posttrain/evolve_ultrafeedback_simpo_v4.py

# 7. Regenerate all 7 figures and compile the 17-page PDF
cd paper && python generate_figures.py && python generate_fig6_posttrain.py && python generate_fig7_v4_frontier.py && tectonic -X compile main.tex
```

### End-to-End Post-Training (`posttrain/`)
- `posttrain/eval_hf_baselines.py` — Evaluates public `roneneldan/TinyStories-Instruct-3M` (`33.0%` exact all-words, `69.3%` recall, `0.5023` response BPB) and `HuggingFaceTB/SmolLM2-135M-Instruct` (`53.20%` sealed UltraFeedback preference accuracy) on frozen held-out splits.
- `posttrain/evolve_tinystories_instruct_grpo.py` — Full 3-stage from-scratch pipeline (`Base Pretrain → Assistant-Only SFT → Verifiable GRPO/RLVR`) on a `6.83M` model (17.5% smaller than HF), reaching **`62.0%`** exact all-words (`+87.9%` relative), **`83.7%`** recall, and **`0.4951`** response BPB in 31 min.
- `posttrain/evolve_ultrafeedback_simpo_v3.py` & `v4.py` — End-to-end reference-free Label-Smoothed SimPO + weight EMA from our saved `17.90M` Looped BabyLM base (7.5× smaller than `SmolLM2-135M-Instruct`), reaching **`63.20%`** sealed test preference accuracy (`+10.00 pp`, `+18.80%` relative, `+21.37%` error reduction) at **`11.8×–17.3×`** `SmolLM2-135M` PyTorch MPS DPO throughput.

### AutoLoom v4 Frontier Extensions (`candidates/weight_space_compiler.py`, `posttrain/rlhf_algorithms.py`)
- **2025–2026 Novel Architectures (`harness/bench_novel_archs_v4.py`):** Differential Attention (`1.7721` sealed 180 s `enwik8` test BPB, `-0.207 BPB` vs. Standard Hybrid), Manifold-Constrained Hyper-Connections `mHC-2` (`1.8336`), Gated DeltaNet 3:1 (`1.8714` at `51.0k tok/s`), and Looped+DiffAttn (`1.8903`, `43.3×` interp speedup).
- **Nathan Lambert 4-Way RLVR Suite (`posttrain/bench_lambert_rlvr_suite.py`):** Controlled 360 s comparison of GRPO (`56%`), Dr. GRPO (`48%`, best `0.4931` BPB / `0.062` rep), GSPO (`69%`), **DAPO** (**`73.0%`** exact all-words = `2.21×` HF, `90.0%` recall, `0.4991` BPB), and **Top-3 Weight-Space Model Souping** (**`72.0%`**, `0.4947` BPB, zero extra inference cost).
- **Direct Weight-Space Programming (`candidates/weight_space_compiler.py`, `benchmarks/bench_wsp_vs_hf_slms.py`):** Analytically compiles `522–1,099`-param pure neural Looped Transformers in `<9 ms` (`0` grad steps) scoring **`100.0%`** on 16-digit addition, 64-bit parity, and Dyck-1 (`L≤32`) vs. `0% / 49% / 51%` for `134.5M` `SmolLM2-135M-Instruct` (`122k×–258k×` smaller, `444×–844×` faster).

### Official Public Leaderboard Standings (`research/leaderboards/`)

#### 1. Official RewardBench (`allenai/reward-bench`, all 2,985 pairs across 23 subsets)
| Model | Params | Overall | Chat | Chat Hard | Safety | Reasoning |
|---|---:|---:|---:|---:|---:|---:|
| `HuggingFaceTB/SmolLM2-135M-Instruct` (HF, 2T tok) | 134.5M | 51.02 | 55.59 | **43.86** | **46.02** | 58.63 |
| AutoLoom Std LS-SimPO (from-scratch, 5.8× sm.) | 23.22M | 51.48 | 79.05 | 35.31 | 33.98 | 57.58 |
| AutoLoom Looped LS-SimPO (from-scratch, 7.5× sm.) | **17.90M** | 51.83 | 75.14 | 37.28 | 35.12 | 59.78 |
| **AutoLoom 2-Model Ensemble (3.27× sm.)** | **41.12M** | **52.68** | **80.17** | 35.96 | 34.55 | **60.05** |

#### 2. Official Full BLiMP (`nyu-mll/blimp`, all 67 subtasks × 1,000 = 67,000 minimal pairs, BabyLM Strict-Small 10M words)
| Model | Params | Ratio vs. HF | Full 67k BLiMP Macro Acc |
|---|---:|---:|---:|
| `BabyLM-community/babylm-baseline-10m-gpt2` (HF) | 98.43M | 1.00× | 65.96% |
| AutoLoom Looped Causal (`teacher_looped`) | 17.90M | 5.5× smaller | 64.97% |
| AutoLoom MLM (`v8_mlm_6L256_V8k`) | **9.02M** | **10.9× smaller** | 65.24% |
| **AutoLoom 4-Model Ensemble (2 MLM + 2 Causal)** | **67.05M** | **1.47× smaller** | **67.78%** (**+1.82 pp**) |

#### 3. Official EWoK-core (`ewok-core/ewok-core-1.0`, 4,374 items = 8,748 minimal pairs across 11 world-knowledge domains)
| Model | Params | Ratio vs. HF | Macro Acc | Micro Acc |
|---|---:|---:|---:|---:|
| `BabyLM-community/babylm-baseline-10m-gpt2` (HF) | 98.43M | 1.00× | 49.13% | 49.31% |
| AutoLoom MLM (`v8_mlm_6L256_V8k`) | **9.02M** | **10.9× smaller** | 50.56% | 50.75% |
| AutoLoom Std Causal (`teacher_std`) | 23.22M | 4.2× smaller | 51.15% | 50.85% |
| **AutoLoom Looped Causal (`teacher_looped`)** | **17.90M** | **5.5× smaller** | **51.80%** (**+2.67 pp**) | 51.42% |
| AutoLoom 4-Model Ensemble (2 MLM + 2 Causal) | 67.05M | 1.47× smaller | 50.36% | **51.58%** (**+2.27 pp**) |

#### 4. Official BabyLM 2026 Strict-Small Zero-Shot Suite (`babylm-org/babylm-eval` Validated Submission)
Evaluated with the official `babylm-org/babylm-eval` data loaders and validated with `evaluation_pipeline.collate_preds` (AutoLoom Causal 2-Model Ensemble, `41.12M` params = `2.39×` smaller than HF GPT-2):
- **BLiMP Filtered** (`59,875` pairs, 67 subtasks): **`66.45%`** macro (`66.38%` micro)
- **BLiMP Supplement Filtered** (`5,218` pairs, 5 subtasks): **`57.10%`** macro (`74.28%` micro)
- **EWoK Filtered** (`7,618` pairs, 11 domains): **`51.62%`** macro (`50.89%` micro)
- **COMPS** (`91,028` pairs, 4 subsets): **`52.15%`** macro (`52.91%` micro)
- **Entity Tracking** (`6,780` items, 18 subsets): `18.59%` macro (`18.35%` micro)
- **Global PIQA** (`eng_latn`): `24.27%` parallel (4-way) / `41.00%` nonparallel (2-way)
- **Ready-to-upload 15-Task Strict-Small submission JSON (`16.69 MB`, 7 Zero-Shot + Reading + all 7 SuperGLUE, 100% `10M` words ONLY):** [`autoloom_babylm2026_strict_small_full15_submission.json`](https://huggingface.co/shaginhekvs/autoloom-slm-checkpoints/blob/main/leaderboards/autoloom_babylm2026_strict_small_full15_submission.json) → upload to [BabyLM-Leaderboard-2026](https://huggingface.co/spaces/BabyLM-community/BabyLM-Leaderboard-2026) (`Strict-Small` track):
  - **Zero-Shot (4-Arch Strictly-10M Ensemble, `72.41M`):** EWoK **`52.57%`** (`+3.44 pp` vs. `98.43M` HF GPT-2), BLiMP `65.34%`, Supplement `57.20%` (**`80.41%`** micro), COMPS `52.08%`, Entity Tracking `19.22%`, Global PIQA `26.21%` / `44.00%`
  - **Human Reading Time (`1,726` items):** Eye-Tracking R² gain **`rt = 3.18%`** | Self-Paced Reading **`spr = 1.91%`**
  - **(Super)GLUE Fine-Tuning (Strictly-10M Bidirectional AMLM `17.31M`, `61.15%` 7-task macro acc):** MRPC **`70.59%`** (`82.14%` F1), QQP **`70.23%`**, WSC **`65.38%`**, BoolQ **`64.04%`** (`78.06%` F1), RTE **`60.43%`**, MultiRC **`59.45%`**, MNLI `37.92%`

#### 5. Official BabyLM 2026 Strict (`100M`-Word Track) Zero-Shot Suite & 7-Stage EWoK Scaling Study
Continuing our `41.12M` AutoLoom Causal 2-Model Ensemble (`strict100m_looped18m` + `strict100m_std23m`) for 40 min (`+43M` prose tokens) on `BabyLM-2026-Strict` (`100M` words) lifts nearly every official zero-shot metric simultaneously (validated via `collate_preds.py --track strict`):
- **BLiMP Filtered** (`59,875` pairs): **`68.14%`** macro (`+1.69 pp` over Strict-Small)
- **BLiMP Supplement Filtered** (`5,218` pairs): `55.59%` macro / **`78.23%`** micro (`+3.95 pp` micro)
- **EWoK Filtered** (`7,618` pairs): **`53.48%`** macro (`+1.86 pp` over Strict-Small; `53.51%` after `+86M` `Cosmopedia-v2 + FineWeb-Edu` tokens)
- **COMPS** (`91,028` pairs): **`52.53%`** macro / `53.53%` micro (`+0.38 pp`)
- **Entity Tracking** (`6,780` items): **`20.43%`** macro (`+1.84 pp`)
- **Global PIQA** (`eng_latn`): `22.33%` parallel / **`45.00%`** nonparallel (`+4.00 pp`)
- **Ready-to-upload Strict (100M) submission JSON (`15.63 MB`):** [`autoloom_babylm2026_strict_100m_submission.json`](https://huggingface.co/shaginhekvs/autoloom-slm-checkpoints/blob/main/leaderboards/autoloom_babylm2026_strict_100m_submission.json) → upload to [BabyLM-Leaderboard-2026](https://huggingface.co/spaces/BabyLM-community/BabyLM-Leaderboard-2026) (`Strict` track).
