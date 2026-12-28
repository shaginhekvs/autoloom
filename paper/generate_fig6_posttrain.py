"""Generate Figure 6: End-to-End Post-Training (Track 1: TinyStoriesInstruct SFT+GRPO & Track 2: UltraFeedback LS-SimPO)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper"

hf_base = json.loads((ROOT / "research/posttrain-benchmarks/hf_posttrain_baselines.json").read_text())
t1 = json.loads((ROOT / "research/posttrain-benchmarks/tinystories_instruct/summary_track1.json").read_text())
t2_v1 = json.loads((ROOT / "research/posttrain-benchmarks/ultrafeedback/summary_track2.json").read_text())
t2_v3 = json.loads((ROOT / "research/posttrain-benchmarks/ultrafeedback/summary_track2_v3.json").read_text())
t2_v4 = json.loads((ROOT / "research/posttrain-benchmarks/ultrafeedback/summary_track2_v4.json").read_text())

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.7,
    "font.size": 9.5,
})

fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.1), dpi=300)
fig.patch.set_facecolor("white")

# -------------------------------------------------------------------------
# Panel A: Track 1 Stage-by-Stage Progression (TinyStoriesInstruct)
# -------------------------------------------------------------------------
ax = axes[0]
al = t1["autoloom_e2e_6L256_6.8M"]
hf = t1["hf_tinystories_instruct_3m"]

stages = ["HF Baseline\n(8.28M)", "Stage 1\nBase (6.83M)", "Stage 2\nSFT (6.83M)", "Stage 3\nGRPO (6.83M)"]
all_w = [
    hf["exact_all_words_acc"] * 100.0,
    al["stage1_base_pretrain"]["eval"]["exact_all_words_acc"] * 100.0,
    al["stage2_sft"]["eval"]["exact_all_words_acc"] * 100.0,
    al["stage3_grpo"]["eval"]["exact_all_words_acc"] * 100.0,
]
rec = [
    hf["per_word_recall"] * 100.0,
    al["stage1_base_pretrain"]["eval"]["per_word_recall"] * 100.0,
    al["stage2_sft"]["eval"]["per_word_recall"] * 100.0,
    al["stage3_grpo"]["eval"]["per_word_recall"] * 100.0,
]
x = np.arange(len(stages))
w = 0.36
b1 = ax.bar(x - w / 2, all_w, width=w, color=["#94A3B8", "#CBD5E1", "#60A5FA", "#0D9488"], edgecolor="#1E293B", linewidth=0.6, label="Exact All-Words (%)")
b2 = ax.bar(x + w / 2, rec, width=w, color=["#CBD5E1", "#E2E8F0", "#BFDBFE", "#99F6E4"], edgecolor="#1E293B", linewidth=0.6, hatch="//", label="Per-Word Recall (%)")
ax.axhline(hf["exact_all_words_acc"] * 100.0, color="#64748B", linestyle="--", linewidth=1.0, alpha=0.8)
for rect in b1:
    h = rect.get_height()
    ax.text(rect.get_x() + rect.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#0F172A")
for rect in b2:
    h = rect.get_height()
    ax.text(rect.get_x() + rect.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5, color="#334155")
ax.set_xticks(x)
ax.set_xticklabels(stages, fontsize=8.2)
ax.set_ylim(0, 102)
ax.set_ylabel("Verifiable Constraint Accuracy (%)")
ax.set_title("(A) Track 1: TinyStoriesInstruct (Pretrain -> SFT -> GRPO)", fontsize=9.5, fontweight="bold", pad=8)
ax.grid(axis="y", linestyle=":", alpha=0.7)
ax.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white", edgecolor="#E2E8F0")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# -------------------------------------------------------------------------
# Panel B: Track 2 UltraFeedback Sealed Test Preference Accuracy
# -------------------------------------------------------------------------
ax = axes[1]
hf_uf = t2_v4["hf_smollm2_135m_instruct"]["pref_acc_length_norm"] * 100.0
models_t2 = [
    "SmolLM2\nBase\n(135M)",
    "SmolLM2\nInstruct\n(135M)",
    "AutoLoom\nBase\n(17.9M)",
    "AutoLoom\nL=256\n(17.9M)",
    "AutoLoom\nL=384\n(17.9M)",
]
accs_t2 = [
    hf_base["ultrafeedback_500"]["smollm2_135m_base"]["pref_acc_length_norm"] * 100.0,
    hf_uf,
    t2_v1["autoloom_simpo"]["base_eval"]["pref_acc_length_norm"] * 100.0,
    t2_v3["v3_looped_18M"]["sealed_test_eval"]["pref_acc_length_norm"] * 100.0,
    t2_v4["v4_looped_18M"]["sealed_test_eval"]["pref_acc_length_norm"] * 100.0,
]
colors_t2 = ["#CBD5E1", "#94A3B8", "#E2E8F0", "#3B82F6", "#0D9488"]
x2 = np.arange(len(models_t2))
bars2 = ax.bar(x2, accs_t2, width=0.58, color=colors_t2, edgecolor="#1E293B", linewidth=0.6)
ax.axhline(50.0, color="#94A3B8", linestyle=":", linewidth=1.0, label="Random Chance (50%)")
ax.axhline(hf_uf, color="#DC2626", linestyle="--", linewidth=1.1, label=f"SmolLM2-Instruct ({hf_uf:.1f}%)")
for rect in bars2:
    h = rect.get_height()
    offset = 0.6 if abs(h - 51.8) > 0.5 else -2.2
    color = "#0F172A"
    ax.text(rect.get_x() + rect.get_width() / 2, h + offset, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=color)
ax.set_xticks(x2)
ax.set_xticklabels(models_t2, fontsize=8.0)
ax.set_ylim(38, 71)
ax.set_ylabel("Sealed Test Preference Accuracy (%)")
ax.set_title("(B) Track 2: UltraFeedback (7.5x Smaller AutoLoom)", fontsize=9.5, fontweight="bold", pad=8)
ax.grid(axis="y", linestyle=":", alpha=0.7)
ax.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="white", edgecolor="#E2E8F0")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# -------------------------------------------------------------------------
# Panel C: Post-Training Throughput Speedup on M1 Pro (pairs/s)
# -------------------------------------------------------------------------
ax = axes[2]
sys_labels = [
    "SmolLM2-135M\nPyTorch MPS DPO",
    "AutoLoom 17.9M\nLS-SimPO (L=384)",
    "Iso-Size 23.3M\nPyTorch MPS DPO",
    "AutoLoom 17.9M\nLS-SimPO (L=256)",
]
pps_vals = [
    t2_v3["pytorch_mps_smollm2_135m_dpo_speed"]["pairs_per_sec"],
    t2_v4["v4_looped_18M"]["pairs_per_sec_L384"],
    t2_v3["pytorch_mps_iso_dpo_speed"]["pairs_per_sec"],
    t2_v3["v3_looped_18M"]["pairs_per_sec"],
]
c3 = ["#94A3B8", "#3B82F6", "#CBD5E1", "#0D9488"]
y3 = np.arange(len(sys_labels))
bars3 = ax.barh(y3, pps_vals, height=0.55, color=c3, edgecolor="#1E293B", linewidth=0.6)
for rect, val in zip(bars3, pps_vals):
    mult = val / pps_vals[0]
    val_disp = math.floor(val * 10.0 + 0.5) / 10.0
    ax.text(val + 0.8, rect.get_y() + rect.get_height() / 2, f"{val_disp:.1f} p/s ({mult:.1f}x)", va="center", ha="left", fontsize=8, fontweight="bold", color="#0F172A")
ax.set_yticks(y3)
ax.set_yticklabels(sys_labels, fontsize=8.0)
ax.set_xlim(0, 56)
ax.set_xlabel("Preference Pairs / Second (M1 Pro)")
ax.set_title("(C) Post-Training Throughput (Reference-Free SimPO)", fontsize=9.5, fontweight="bold", pad=8)
ax.grid(axis="x", linestyle=":", alpha=0.7)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout(w_pad=2.0)
fig.savefig(PAPER / "fig6_posttrain_sft_rl.pdf", bbox_inches="tight")
fig.savefig(PAPER / "fig6_posttrain_sft_rl.png", bbox_inches="tight", dpi=300)
print("Saved fig6_posttrain_sft_rl.pdf and .png")
