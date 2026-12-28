"""
Evaluate Public Hugging Face Post-Training Baselines (Track 1 & Track 2):
  - Track 2 (Alignment / Preference): `HuggingFaceTB/SmolLM2-135M` (base) and
    `HuggingFaceTB/SmolLM2-135M-Instruct` (published HF SFT+DPO checkpoint) on 500
    deterministic held-out pairs from `HuggingFaceH4/ultrafeedback_binarized` (`test_prefs`).
    Metric: length-normalized preference accuracy (`avg_logp(chosen|prompt) > avg_logp(rejected|prompt)`)
    and raw-sum preference accuracy, plus mean log-prob margin.
  - Track 1 (Instruct Following): `roneneldan/TinyStories-Instruct-3M` on 256 held-out
    `roneneldan/TinyStoriesInstruct` validation examples:
    (a) Exact assistant-only Response BPB conditioned on instruction prompt.
    (b) Deterministic verifiable word-inclusion accuracy over 100 generated stories.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "research" / "posttrain-benchmarks"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR = ROOT / "data" / "posttrain"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def prepare_ultrafeedback_eval(n_pairs: int = 500) -> List[Dict[str, str]]:
    cache = DATA_DIR / f"ultrafeedback_test_{n_pairs}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="test_prefs")
    rows = []
    for r in ds:
        chosen_msgs = r["chosen"]
        rejected_msgs = r["rejected"]
        if len(chosen_msgs) >= 2 and len(rejected_msgs) >= 2:
            prompt = chosen_msgs[0]["content"].strip()
            c_resp = chosen_msgs[-1]["content"].strip()
            r_resp = rejected_msgs[-1]["content"].strip()
            # Filter to clean single-turn pairs that fit cleanly in 512 tokens
            if 10 <= len(prompt) <= 800 and 10 <= len(c_resp) <= 1200 and 10 <= len(r_resp) <= 1200:
                rows.append({"prompt": prompt, "chosen": c_resp, "rejected": r_resp})
    step = max(1, len(rows) // n_pairs)
    selected = [rows[i * step] for i in range(min(n_pairs, len(rows)))]
    cache.write_text(json.dumps(selected, indent=2) + "\n")
    print(f"[UltraFeedback] Cached {len(selected)} held-out test_prefs pairs", flush=True)
    return selected


def format_chat_prompt(prompt: str) -> str:
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"


def eval_smollm_ultrafeedback(model_id: str, pairs: List[Dict[str, str]], max_len: int = 512) -> Dict[str, Any]:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(device)
    model.eval()
    params = sum(p.numel() for p in model.parameters())
    cfg = model.config

    def avg_and_sum_logp(prompt: str, response: str) -> Tuple[float, float, int]:
        p_ids = tok.encode(format_chat_prompt(prompt), add_special_tokens=False)
        r_ids = tok.encode(response + "<|im_end|>", add_special_tokens=False)
        if len(p_ids) + len(r_ids) > max_len:
            r_ids = r_ids[: max(8, max_len - len(p_ids))]
            if len(p_ids) + len(r_ids) > max_len:
                p_ids = p_ids[-(max_len - len(r_ids)) :]
        ids = p_ids + r_ids
        p_len = len(p_ids)
        if len(r_ids) < 1 or p_len < 1:
            return -10.0, -100.0, 1
        x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
        y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
        with torch.no_grad():
            logits = model(x).logits.float()
            # Only score assistant response tokens: positions [p_len - 1 : len(ids) - 1]
            resp_logits = logits[:, p_len - 1 :, :]
            resp_y = y[:, p_len - 1 :]
            nll_sum = F.cross_entropy(resp_logits.reshape(-1, resp_logits.size(-1)), resp_y.reshape(-1), reduction="sum").item()
        n_tok = resp_y.numel()
        return -nll_sum / max(1, n_tok), -nll_sum, n_tok

    correct_norm, correct_sum = 0, 0
    margins_norm = []
    for pair in pairs:
        c_avg, c_sum, _ = avg_and_sum_logp(pair["prompt"], pair["chosen"])
        r_avg, r_sum, _ = avg_and_sum_logp(pair["prompt"], pair["rejected"])
        if c_avg > r_avg:
            correct_norm += 1
        if c_sum > r_sum:
            correct_sum += 1
        margins_norm.append(c_avg - r_avg)

    res = {
        "model_id": model_id,
        "params": int(params),
        "arch": {
            "n_layer": cfg.num_hidden_layers,
            "d_model": cfg.hidden_size,
            "n_head": cfg.num_attention_heads,
            "n_kv_head": cfg.num_key_value_heads,
            "intermediate_size": cfg.intermediate_size,
            "vocab_size": cfg.vocab_size,
            "rope_theta": getattr(cfg, "rope_theta", 10000.0),
            "tie_word_embeddings": cfg.tie_word_embeddings,
        },
        "num_pairs": len(pairs),
        "pref_acc_length_norm": round(correct_norm / len(pairs), 4),
        "pref_acc_raw_sum": round(correct_sum / len(pairs), 4),
        "mean_logp_margin": round(float(np.mean(margins_norm)), 4),
    }
    print(f"[HF-ULTRAFEEDBACK] {model_id} | params={params:,} | "
          f"pref_acc(len_norm)={res['pref_acc_length_norm']*100:.2f}% | "
          f"pref_acc(sum)={res['pref_acc_raw_sum']*100:.2f}% | margin={res['mean_logp_margin']:+.4f}", flush=True)
    return res


def prepare_ts_instruct_eval(n_examples: int = 256) -> List[Dict[str, Any]]:
    cache = DATA_DIR / f"ts_instruct_val_{n_examples}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    ds = load_dataset("roneneldan/TinyStoriesInstruct", split="validation")
    # TinyStoriesInstruct is line-oriented; blocks separated by <|endoftext|>
    blocks = []
    cur = []
    for row in ds:
        line = row["text"]
        if "<|endoftext|>" in line:
            part = line.replace("<|endoftext|>", "").strip()
            if part:
                cur.append(part)
            txt = "\n".join(cur).strip()
            if "Words:" in txt and "\nStory:" in txt:
                p, s = txt.split("\nStory:", 1)
                prompt = p.strip() + "\nStory:\n"
                story = s.strip()
                m = re.search(r"Words:\s*(.+)", p)
                words = [w.strip().lower() for w in m.group(1).split(",") if w.strip()] if m else []
                if len(words) >= 2 and 80 <= len(story.encode("utf-8")) <= 1200:
                    blocks.append({"prompt": prompt, "story": story, "words": words})
            cur = []
            if len(blocks) >= n_examples * 4:
                break
        else:
            if line.strip():
                cur.append(line.strip())
    step = max(1, len(blocks) // n_examples)
    selected = [blocks[i * step] for i in range(min(n_examples, len(blocks)))]
    cache.write_text(json.dumps(selected, indent=2) + "\n")
    print(f"[TinyStoriesInstruct] Cached {len(selected)} held-out validation prompt/story pairs", flush=True)
    return selected


def eval_ts_instruct_3m(examples: List[Dict[str, Any]], n_gen: int = 100) -> Dict[str, Any]:
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model_id = "roneneldan/TinyStories-Instruct-3M"
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id).to(device)
    model.eval()
    params = sum(p.numel() for p in model.parameters())

    inv_ln2 = 1.0 / math.log(2.0)
    total_bits, total_bytes = 0.0, 0
    with torch.no_grad():
        for ex in examples:
            p_ids = tok.encode(ex["prompt"], add_special_tokens=False)
            s_ids = tok.encode(ex["story"], add_special_tokens=False)
            ids = (p_ids + s_ids)[:512]
            p_len = len(p_ids)
            if len(ids) <= p_len + 1:
                continue
            pred_s_ids = ids[p_len:]
            pred_bytes = len(tok.decode(pred_s_ids).encode("utf-8"))
            if pred_bytes == 0:
                continue
            x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
            logits = model(x).logits.float()
            # Response tokens start at index p_len - 1 in y
            nll = F.cross_entropy(logits[:, p_len - 1 :, :].reshape(-1, logits.size(-1)),
                                  y[:, p_len - 1 :].reshape(-1), reduction="sum").item()
            total_bits += nll * inv_ln2
            total_bytes += pred_bytes

    bpb = total_bits / total_bytes

    # Verifiable constraint-following accuracy: greedy generation on first n_gen prompts
    all_hit, word_hits, word_total = 0, 0, 0
    with torch.no_grad():
        for ex in examples[:n_gen]:
            p_ids = tok.encode(ex["prompt"], add_special_tokens=False)
            x = torch.tensor([p_ids], dtype=torch.long, device=device)
            out = model.generate(
                x, max_new_tokens=160, do_sample=False,
                pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id,
            )
            gen_txt = tok.decode(out[0][len(p_ids) :], skip_special_tokens=True).lower()
            hits = sum(1 for w in ex["words"] if re.search(r"\b" + re.escape(w), gen_txt))
            word_hits += hits
            word_total += len(ex["words"])
            if hits == len(ex["words"]):
                all_hit += 1

    res = {
        "model_id": model_id,
        "params": int(params),
        "num_eval_stories": len(examples),
        "response_bpb": round(bpb, 4),
        "response_ppl": round(2.0 ** bpb, 4),
        "n_gen": n_gen,
        "exact_all_words_acc": round(all_hit / n_gen, 4),
        "per_word_recall": round(word_hits / max(1, word_total), 4),
    }
    print(f"[HF-TS-INSTRUCT] {model_id} | params={params:,} | response_bpb={res['response_bpb']:.4f} | "
          f"all_words_acc={res['exact_all_words_acc']*100:.1f}% | word_recall={res['per_word_recall']*100:.1f}%", flush=True)
    return res


def main():
    uf_pairs = prepare_ultrafeedback_eval(n_pairs=500)
    smol_base = eval_smollm_ultrafeedback("HuggingFaceTB/SmolLM2-135M", uf_pairs)
    smol_inst = eval_smollm_ultrafeedback("HuggingFaceTB/SmolLM2-135M-Instruct", uf_pairs)

    ts_examples = prepare_ts_instruct_eval(n_examples=256)
    ts_inst = eval_ts_instruct_3m(ts_examples, n_gen=100)

    out = {
        "ultrafeedback_500": {"smollm2_135m_base": smol_base, "smollm2_135m_instruct": smol_inst},
        "tinystories_instruct_256": {"tinystories_instruct_3m": ts_inst},
    }
    (OUT_DIR / "hf_posttrain_baselines.json").write_text(json.dumps(out, indent=2) + "\n")
    print("\n=== ALL HF POST-TRAINING BASELINES EVALUATED ===", flush=True)


if __name__ == "__main__":
    main()
