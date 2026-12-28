# Self-Evolving SLM Pretraining Campaign Handoff (`enwik8-10x-campaign`)

- **Status**: `verified` (`goal_achieved_and_confirmed`)
- **Hardware**: Apple M1 Pro (8-core CPU, 14-core GPU, 16 GB unified RAM, Metal 4)
- **Budget**: 49 / 120 trials used (43 discovery + 6 reserved multi-seed sealed-test confirmation) + 2 cross-domain transfer checks; ~1.5 hours wall-clock used out of 72-hour (3-day) ceiling.
- **Frozen Evaluator**: `evaluator/eval_frozen.py` (`eval-v1`, SHA-256 `964d22a6d9dce38ff75208ab1af8b2c967c819b0920bd28509a62d5d3a087f14`)
- **Primary Benchmark**: `enwik8` raw UTF-8 bytes (`vocab=256`, tokenizer-invariant exact Bits-Per-Byte):
  - `train`: `0..90,000,000` (`sha256: f8978bd9ca51fbea387d5145d310652ab39904bcbc8ab2647932c8c2e0539e64`)
  - `val`: `90,000,000..95,000,000` (`sha256: 16b8b889f05ebeb5684d497d49383e8e55eb3634cee2f9a023dcab68cbf64f17`)
  - `test` (sealed until confirmation `C044`–`C049`): `95,000,000..100,000,000` (`sha256: 86f62c0adeb6c27763f308b8913bec743626421a4d2b4010f1e177a40eef7750`)

## Verified Final Outcome (180s Head-to-Head, 3 Seeds, Sealed `enwik8_test.bin`)

All 6 confirmation runs passed every anti-cheat guard:
1. **Random-init guard**: step-0 BPB in `[7.5, 9.5]` (zero pretrained weights).
2. **Pre- and post-training causality guard**: future-byte perturbation at `t = 256` leaves all logits `< 256` unchanged (`max_abs_diff <= 1e-3`) while changing logits `>= 256`.
3. **Sealed test isolation**: `enwik8_test.bin` (1,024 windows = 524,288 bytes) opened only in `C044`–`C049`.

| Model | Params | 180s `val_bpb` (mean ± std) | 180s Sealed `test_bpb` (mean ± std) | Wall-Clock Speedup vs Clean GPT-2 (`3.4169`) | Wall-Clock Speedup vs `tinytrans` (`3.5684`) | Token-Efficiency Speedup vs Clean GPT-2 |
|---|---:|---:|---:|---:|---:|---:|
| Baseline A (`tinytransformer_orig`, MPS fp32) | 1.31M | `3.5684` | — | 0.9× | 1.0× | — |
| Baseline B (`gpt2_clean`, MPS fp32) | 10.94M | `3.4169` | — | 1.0× | ~1.5× | 1.0× |
| Baseline C (`gpt2_strong_bf16`, MPS bf16) | 10.94M | `3.6703` | — | <1.0× | <1.0× | — |
| **Finalist 1: Standard Hybrid (`std_hybrid_finalist`)** | 3.29M | **`2.0147 ± 0.0119`** | **`1.9812 ± 0.0095`** | **36.91× ± 11.28×** (interp **44.51×**) | **40.99×** | **34.02× fewer tokens** |
| **Finalist 2: Looped Recurrent-Depth (`looped_plc_finalist`)** | **2.50M** | **`1.9586 ± 0.0325`** | **`1.9235 ± 0.0320`** (best: **`1.8963`**) | **31.83× ± 5.68×** (interp **36.55×**) | **35.89×** | **37.53× fewer tokens** |

## Zero-Tuning Cross-Domain Transfer Check (`TinyStories`, 60s)

Using `reference/tinytransformer/data/train.zip` (80M train / 4M val / 4M sealed test) with **zero hyperparameter changes**:
- **Clean GPT-2 (`gpt2_clean_ts`, 10.94M params)**: 60.4s -> `val_bpb = 3.3208`, sealed `test_bpb = 3.3331` (perplexity `10.08`).
- **Looped Recurrent-Depth Finalist (`looped_plc_finalist_ts`, 2.50M params)**: crossed `3.3208` in **`2.019s`** (**`29.72×`** conservative speedup, **20.15× fewer tokens**), reaching 60.2s `val_bpb = 1.4038` and **sealed `test_bpb = 1.4273`** (CI `[1.412, 1.442]`, perplexity **`2.69`** — 3.75× lower perplexity with 4.4× fewer parameters!).

## Key Self-Improvement Memory (SIM) Principles Discovered

### Working Principles (Verified)
1. **Untied `lm_head` ($\text{std}=0.01$)**: Eliminated a 19.6× output gradient bottleneck caused by $1/\sqrt{d}$ scaling on tied embeddings (`T018`/`T026` jumped from `3.98` to `2.27 bpb` in 60s).
2. **Looped Recurrent-Depth Architecture (Prelude 1L conv + Shared Core 1L conv × 4 + Coda 1L = 6 effective layers in 2.50M params)**: With `loop_input_inject=True` and `loop_step_emb=True`, beat the 3.29M unrolled 4L Standard Hybrid on final 180s sealed `test_bpb` (`1.9235` vs `1.9812`) and token efficiency (`37.53×` vs `34.02×` fewer tokens than GPT-2).
3. **Split Compilation for Looped + Muon (`compile_split_opt=True`)**: Compiling `loss_and_grad` separately from Newton-Schulz Muon fixed a 6.7× MLX graph-fusion slowdown on weight-shared recurrent blocks.
4. **Native Compiled Muon (`ns_steps=3`) + WSD + QK-Norm + Logit Softcapping**: Delivered massive early descent (`-1.38 bpb` over AdamW in Stage 1) and high-LR stability (`lr_muon=0.035`).
5. **Strict-Causal Elementwise Depthwise Conv1d + SiLU (`k=4`)**: Added strong byte-level n-gram inductive bias (`-0.23 bpb` in Stage 1) and ran ~1.7× faster than MLX's general grouped `mx.conv1d(..., groups=d_model)` on M1 Pro.
6. **Sequence-Length Curriculum (`128 -> 256 -> 512`) + Compute-Optimal Width (`d=256`)**: Enabled ~50 steps/s in the opening seconds to learn byte statistics rapidly before transitioning to 512-byte context.

### Dead Ends / Negative Findings (Recorded in `sim_memory.json`)
1. **FP16 on M1 Pro (`T028`)**: Underflowed gradients under high LR (`3.2349 bpb` vs `2.0861` in `bfloat16`).
2. **PyTorch MPS `bfloat16` autocast (`Baseline C`)**: 2.4× slower than PyTorch MPS `fp32` on M1 Pro (`12.0k` vs `29.2k tok/s`).
3. **Progressive Loop Unrolling (`1 -> 2 -> 4`, `T038`) vs Fixed `L=4` (`T041`)**: Fixed `L=4` beat progressive unrolling by 2.5× on wall-clock (`44.89×` vs `17.86×`) because mid-run loop changes triggered recompilation and representation shift.
4. **Zero-init `lm_head`**: Caused zero step-0 logits, failing the causality sensitivity guard (`suffix_diff == 0`).

## Reproduction Commands
```bash
cd /Users/keshavsingh/Documents/CodingStuff/self-evolving-slm
# 1. Verify frozen data splits
.venv/bin/python evaluator/prepare_data.py
# 2. Reproduce Baselines A & B
.venv/bin/python baselines/run_tinytransformer_orig.py
.venv/bin/python baselines/run_gpt2_clean_baseline.py
# 3. Reproduce 3-seed 180s sealed-test confirmation (Standard + Looped finalists)
.venv/bin/python harness/run_confirmation.py
# 4. Reproduce zero-tuning TinyStories cross-domain transfer check
.venv/bin/python evaluator/prepare_tinystories.py
.venv/bin/python harness/run_tinystories_transfer.py
```
