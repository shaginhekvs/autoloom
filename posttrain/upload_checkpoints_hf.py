"""
Upload verified AutoLoom checkpoints, tokenizers, configs, and Model Card to Hugging Face Hub.

Prerequisites:
  1. Authenticate once with a Write token (https://huggingface.co/settings/tokens):
       source .venv/bin/activate
       hf auth login
  2. Run:
       python posttrain/upload_checkpoints_hf.py --repo-name autoloom-slm-checkpoints
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent

CHECKPOINTS = [
    # BabyLM Strict-Small 4-Model Ensemble (67.61% BLiMP, 67.05M total vs HF GPT-2 98.43M @ 63.14%)
    ("babylm/v8_mlm_6L256_V8k_21ep_12600s.safetensors", "research/hf-benchmarks/babylm-strict-small/checkpoints_v8/v8_mlm_6L256_V8k_21ep_12600s.safetensors"),
    ("babylm/v9_mlm_6L384_V8k_6000s.safetensors", "research/hf-benchmarks/babylm-strict-small/checkpoints_v9/v9_mlm_6L384_V8k_6000s.safetensors"),
    ("babylm/teacher_looped.safetensors", "research/hf-benchmarks/babylm-strict-small/checkpoints_v5/teacher_looped.safetensors"),
    ("babylm/teacher_std.safetensors", "research/hf-benchmarks/babylm-strict-small/checkpoints_v5/teacher_std.safetensors"),
    ("babylm/tokenizers/babylm_bpe8192.json", "data/babylm_10m/babylm_bpe8192.json"),
    ("babylm/tokenizers/babylm_bpe16384.json", "data/babylm_10m/babylm_bpe16384.json"),

    # Track 1: End-to-End TinyStoriesInstruct (Pretrain -> SFT -> GRPO / DAPO / GSPO / Weight Soup)
    ("tinystories_instruct/stage1_base.safetensors", "research/posttrain-benchmarks/tinystories_instruct/stage1_base.safetensors"),
    ("tinystories_instruct/stage2_sft.safetensors", "research/posttrain-benchmarks/tinystories_instruct/stage2_sft.safetensors"),
    ("tinystories_instruct/stage3_grpo_best.safetensors", "research/posttrain-benchmarks/tinystories_instruct/stage3_grpo_best.safetensors"),
    ("tinystories_instruct/lambert_rlvr/ts_dapo_best.safetensors", "research/posttrain-benchmarks/lambert_rlvr_suite/ts_dapo_best.safetensors"),
    ("tinystories_instruct/lambert_rlvr/ts_gspo_best.safetensors", "research/posttrain-benchmarks/lambert_rlvr_suite/ts_gspo_best.safetensors"),
    ("tinystories_instruct/lambert_rlvr/ts_rlvr_weight_soup.safetensors", "research/posttrain-benchmarks/lambert_rlvr_suite/ts_rlvr_weight_soup.safetensors"),
    ("tinystories_instruct/tokenizer/ts_hf_bpe4096.json", "data/tinystories_hf/ts_hf_bpe4096.json"),

    # Track 2: End-to-End UltraFeedback (BabyLM Looped 17.90M -> LS-SimPO + EMA, 63.20% vs SmolLM2-135M-Instruct 53.20%)
    ("ultrafeedback/v4_looped_18M_L384_ema_1200s_best.safetensors", "research/posttrain-benchmarks/ultrafeedback/v4_looped_18M_L384_ema_1200s_best.safetensors"),
    ("ultrafeedback/v3_looped_18M_ls_simpo_600s_best.safetensors", "research/posttrain-benchmarks/ultrafeedback/v3_looped_18M_ls_simpo_600s_best.safetensors"),

    # Architecture & Direct Weight-Space Programming source + provenance
    ("code/mlx_architectures.py", "candidates/mlx_architectures.py"),
    ("code/weight_space_compiler.py", "candidates/weight_space_compiler.py"),
    ("code/rlhf_algorithms.py", "posttrain/rlhf_algorithms.py"),
    ("paper/claims.json", "paper/claims.json"),
]

MODEL_CARD = """---
license: mit
library_name: mlx
tags:
  - small-language-models
  - looped-transformer
  - recurrent-depth
  - pretraining
  - simpo
  - grpo
  - babylm
  - tinystories
  - ultrafeedback
---

# AutoLoom — From-Scratch Pretrained & Post-Trained SLM Checkpoints

Official MLX `.safetensors` checkpoints from **AutoLoom** (*Self-Evolving Pretraining Harnesses and Looped Recurrent-Depth Architectures for Order-of-Magnitude Faster Small Language Models*).

- **Code & Reproducibility:** [github.com/shaginhekvs/autoloom](https://github.com/shaginhekvs/autoloom)
- **Project Website:** [shaginhekvs.github.io/autoloom](https://shaginhekvs.github.io/autoloom/)
- **15-Page Research Paper (PDF):** [AutoLoom_Pretraining_SLM_Paper.pdf](https://github.com/shaginhekvs/autoloom/blob/main/paper/AutoLoom_Pretraining_SLM_Paper.pdf)

All models in this repository were trained **100% from random initialization on a single Apple M1 Pro (16 GB RAM)** with zero external pretrained weights, verified pre-/post-training causal perturbation guards, and strict holdout isolation.

## Included Checkpoints

| Folder / Checkpoint | Params | Objective / Stage | Benchmark & Verified Result |
|---|---:|---|---|
| `babylm/v8_mlm_6L256_V8k_21ep_12600s.safetensors` | 9.02M | 30%-masked MLM (35.6 ep) | **65.41%** BLiMP macro acc (10.9× smaller than HF GPT-2 @ 63.14%) |
| `babylm/v9_mlm_6L384_V8k_6000s.safetensors` | 16.91M | 30%-masked MLM | Member of 4-model ensemble (**67.61%** BLiMP, +34.0% above chance) |
| `babylm/teacher_looped.safetensors` | 17.90M | Looped Causal (`1+1×4+1`, `d=384`) | **64.66%** BLiMP (5.5× smaller than HF GPT-2); base for Track 2 SimPO |
| `babylm/teacher_std.safetensors` | 23.22M | Standard Hybrid Causal (`6L/384d`) | Member of 4-model BabyLM ensemble (**67.61%** BLiMP) |
| `tinystories_instruct/stage1_base.safetensors` | 6.83M | Stage 1: Base Pretrain (`6L/256d`) | 0.7820 response BPB, 0.0% exact all-words |
| `tinystories_instruct/stage2_sft.safetensors` | 6.83M | Stage 2: Assistant-Only SFT | **0.4895** response BPB (beats HF 0.5023), 24.0% (30% peak) all-words |
| `tinystories_instruct/stage3_grpo_best.safetensors` | 6.83M | Stage 3: Verifiable GRPO / RLVR | **62.0%** exact all-words (+87.9% rel. vs HF 33.0%), **83.7%** recall, **0.4951** BPB |
| `ultrafeedback/v4_looped_18M_L384_ema_1200s_best.safetensors` | 17.90M | Reference-Free LS-SimPO + EMA (`L=384`) | **63.20%** sealed UltraFeedback (+10.0 pp / +21.4% err red. vs SmolLM2-135M-Instruct @ 53.20%) |

## Loading Example (MLX)

```python
from code.mlx_architectures import ByteLM, ModelConfig, get_mx_dtype

# Example: Load Track 1 Stage 3 GRPO model (6.83M, 62.0% exact all-words)
cfg = ModelConfig(
    arch_type="standard", vocab_size=4096, d_model=256, n_layer=6, n_head=4, n_kv_head=4,
    mlp_ratio=4.0, mlp_act="relu2", qk_norm=True, rope_theta=10000.0,
    tie_embeddings=False, logit_cap=30.0, use_conv=True, conv_kernel=4,
    value_residual=True, x0_residual=True, dtype="bfloat16",
)
model = ByteLM(cfg)
model.set_dtype(get_mx_dtype("bfloat16"))
model.load_weights("tinystories_instruct/stage3_grpo_best.safetensors")
```
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-name", default="autoloom-slm-checkpoints")
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()

    api = HfApi()
    user = api.whoami()["name"]
    repo_id = f"{user}/{args.repo_name}"
    print(f"Creating / updating HF model repo: https://huggingface.co/{repo_id}", flush=True)
    api.create_repo(repo_id=repo_id, repo_type="model", private=args.private, exist_ok=True)

    # Upload Model Card
    api.upload_file(
        path_or_fileobj=MODEL_CARD.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
        commit_message="Add AutoLoom Model Card",
    )

    for repo_path, local_rel in CHECKPOINTS:
        local_path = ROOT / local_rel
        assert local_path.exists(), f"Missing file: {local_path}"
        size_mb = local_path.stat().st_size / (1024 * 1024)
        print(f"Uploading {repo_path} ({size_mb:.1f} MB)...", flush=True)
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=repo_path,
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Upload {repo_path}",
        )

    print(f"\nDONE! All checkpoints uploaded to: https://huggingface.co/{repo_id}", flush=True)


if __name__ == "__main__":
    main()
