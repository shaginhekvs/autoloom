"""Generate Figure 7: AutoLoom v4 Frontier — (A) 2025-2026 Novel Architectures on enwik8, (B) Nathan Lambert RLVR Suite + Weight Soup, (C) Direct Weight-Space Programming vs. SmolLM2-135M-Instruct."""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper"

arch = json.loads((ROOT / "research/enwik8-10x-campaign/novel_archs_v4/summary_novel_archs_v4.json").read_text())
rlvr = json.loads((ROOT / "research/posttrain-benchmarks/lambert_rlvr_suite/summary_lambert_rlvr.json").read_text())
wsp = json.loads((ROOT / "research/wsp-benchmarks/summary_wsp_vs_hf.json").read_text())
hf_pt = json.loads((ROOT / "research/posttrain-benchmarks/hf_posttrain_baselines.json").read_text())
c_std = json.loads((ROOT / "research/enwik8-10x-campaign/trials/C044_std_hybrid_finalist_s1337/raw_results.json").read_text())
c_loop = json.loads((ROOT / "research/enwik8-10x-campaign/trials/C047_looped_plc_finalist_s1337/raw_results.json").read_text())

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.7,
    "font.size": 9.2,
})

fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.2), dpi=300)
fig.patch.set_facecolor("white")

# -------------------------------------------------------------------------
# Panel A: 180s enwik8 (V=256, seed 1337) 2025-2026 Novel Architectures
# -------------------------------------------------------------------------
ax = axes[0]
a_labels = [
    "Std Hybrid\n(3.29M)",
    "Looped\n(2.50M)",
    "Looped+\nDiffAttn",
    "Gated\nDeltaNet",
    "Std +\nmHC-2",
    "Std +\nDiffAttn",
]
a_vals = [
    c_std["sealed_test_eval"]["bpb"],
    c_loop["sealed_test_eval"]["bpb"],
    arch["v4_looped_diffattn"]["sealed_test_bpb"],
    arch["v4_std_deltanet31"]["sealed_test_bpb"],
    arch["v4_std_mhc2"]["sealed_test_bpb"],
    arch["v4_std_diffattn"]["sealed_test_bpb"],
]
a_cols = ["#94A3B8", "#CBD5E1", "#60A5FA", "#38BDF8", "#3B82F6", "#0D9488"]
x = np.arange(len(a_labels))
bars = ax.bar(x, a_vals, width=0.58, color=a_cols, edgecolor="#1E293B", linewidth=0.6)
ax.axhline(a_vals[1], color="#64748B", linestyle="--", linewidth=0.9, alpha=0.8)
for rect, v in zip(bars, a_vals):
    ax.text(rect.get_x() + rect.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0F172A")
ax.set_xticks(x)
ax.set_xticklabels(a_labels, fontsize=7.6)
ax.set_ylim(1.65, 2.08)
ax.set_ylabel("Sealed enwik8 Test BPB (lower is better)")
ax.set_title("(A) 2025-2026 Architectures (180s Byte-Level)", fontsize=9.5, fontweight="bold", pad=8)
ax.grid(axis="y", linestyle=":", alpha=0.7)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# -------------------------------------------------------------------------
# Panel B: Nathan Lambert RLVR Suite + Weight-Space Soup (TinyStoriesInstruct)
# -------------------------------------------------------------------------
ax = axes[1]
hf_acc = hf_pt["tinystories_instruct_256"]["tinystories_instruct_3m"]["exact_all_words_acc"] * 100.0
r_labels = ["HF 3M\n(8.28M)", "Dr. GRPO\n(6.83M)", "GRPO\n(6.83M)", "GSPO\n(6.83M)", "Weight\nSoup", "DAPO\n(6.83M)"]
r_vals = [
    hf_acc,
    rlvr["track1_lambert_rlvr"]["dr_grpo"]["best_eval"]["exact_all_words_acc"] * 100.0,
    rlvr["track1_lambert_rlvr"]["grpo"]["best_eval"]["exact_all_words_acc"] * 100.0,
    rlvr["track1_lambert_rlvr"]["gspo"]["best_eval"]["exact_all_words_acc"] * 100.0,
    rlvr["track1_weight_soup"]["eval"]["exact_all_words_acc"] * 100.0,
    rlvr["track1_lambert_rlvr"]["dapo"]["best_eval"]["exact_all_words_acc"] * 100.0,
]
r_bpb = [
    hf_pt["tinystories_instruct_256"]["tinystories_instruct_3m"]["response_bpb"],
    rlvr["track1_lambert_rlvr"]["dr_grpo"]["best_eval"]["response_bpb"],
    rlvr["track1_lambert_rlvr"]["grpo"]["best_eval"]["response_bpb"],
    rlvr["track1_lambert_rlvr"]["gspo"]["best_eval"]["response_bpb"],
    rlvr["track1_weight_soup"]["eval"]["response_bpb"],
    rlvr["track1_lambert_rlvr"]["dapo"]["best_eval"]["response_bpb"],
]
r_cols = ["#94A3B8", "#93C5FD", "#60A5FA", "#3B82F6", "#14B8A6", "#0D9488"]
x2 = np.arange(len(r_labels))
bars2 = ax.bar(x2, r_vals, width=0.58, color=r_cols, edgecolor="#1E293B", linewidth=0.6)
ax.axhline(hf_acc, color="#DC2626", linestyle="--", linewidth=1.0, label=f"HF Baseline ({hf_acc:.0f}%)")
for rect, v, bp in zip(bars2, r_vals, r_bpb):
    ax.text(rect.get_x() + rect.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0F172A")
    ax.text(rect.get_x() + rect.get_width() / 2, v - 6.0, f"{bp:.3f}", ha="center", va="top", fontsize=6.8, color="white" if v > 40 else "#1E293B", fontweight="bold")
ax.set_xticks(x2)
ax.set_xticklabels(r_labels, fontsize=7.8)
ax.set_ylim(0, 88)
ax.set_ylabel("Exact All-Words Inclusion Accuracy (%)")
ax.set_title("(B) RLVR Algorithms & Soup (BPB inside bars)", fontsize=9.5, fontweight="bold", pad=8)
ax.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white", edgecolor="#E2E8F0")
ax.grid(axis="y", linestyle=":", alpha=0.7)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# -------------------------------------------------------------------------
# Panel C: Direct Weight-Space Programming (WSP) vs SmolLM2-135M-Instruct
# -------------------------------------------------------------------------
ax = axes[2]
tasks = ["16-Digit Add\n(1,099 params)", "64-Bit Parity\n(522 params)", "Dyck-1 L<=32\n(833 params)"]
hf_w = [
    wsp["hf_smollm2_135m_instruct"]["addition_16digit"]["accuracy"] * 100.0,
    wsp["hf_smollm2_135m_instruct"]["parity_64bit"]["accuracy"] * 100.0,
    wsp["hf_smollm2_135m_instruct"]["dyck1_len32"]["accuracy"] * 100.0,
]
al_w = [
    wsp["wsp_compiled_looped"]["addition_16digit"]["accuracy"] * 100.0,
    wsp["wsp_compiled_looped"]["parity_64bit"]["accuracy"] * 100.0,
    wsp["wsp_compiled_looped"]["dyck1_len32"]["accuracy"] * 100.0,
]
x3 = np.arange(len(tasks))
w = 0.35
b_hf = ax.bar(x3 - w / 2, hf_w, width=w, color="#94A3B8", edgecolor="#1E293B", linewidth=0.6, label="SmolLM2-135M-Instruct (134.5M)")
b_al = ax.bar(x3 + w / 2, al_w, width=w, color="#0D9488", edgecolor="#1E293B", linewidth=0.6, label="AutoLoom WSP Looped (<1.1K)")
for rect, v in zip(b_hf, hf_w):
    ax.text(rect.get_x() + rect.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#334155")
for rect, v in zip(b_al, al_w):
    ax.text(rect.get_x() + rect.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0F172A")
ax.set_xticks(x3)
ax.set_xticklabels(tasks, fontsize=8.0)
ax.set_ylim(0, 128)
ax.set_ylabel("Exact Algorithmic Accuracy (%)")
ax.set_title("(C) Direct Weight-Space Programming (0 Grad Steps)", fontsize=9.5, fontweight="bold", pad=8)
ax.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="white", edgecolor="#E2E8F0")
ax.grid(axis="y", linestyle=":", alpha=0.7)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout(w_pad=2.0)
fig.savefig(PAPER / "fig7_v4_frontier.pdf", bbox_inches="tight")
fig.savefig(PAPER / "fig7_v4_frontier.png", bbox_inches="tight", dpi=300)
fig.savefig(ROOT / "docs/assets/fig7_v4_frontier.png", bbox_inches="tight", dpi=300)
print("Saved fig7_v4_frontier.pdf, .png, and docs/assets/fig7_v4_frontier.png")
