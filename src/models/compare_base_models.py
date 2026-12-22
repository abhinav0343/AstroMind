"""
Stage 3: Candidate Base SLM Comparison.

Compares Qwen/Qwen2.5-1.5B-Instruct vs HuggingFaceTB/SmolLM2-1.7B-Instruct
on a held-out sample of astronomy test questions (accuracy, VRAM, latency, tokens/sec)
to empirically justify our base model selection (Spec Section 8).
"""

import json
import re
import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

from src.utils import load_config, resolve_path, read_jsonl


def extract_choice_letter(text: str) -> str:
    m = re.search(r"\b([A-D])\b", text.upper())
    return m.group(1) if m else ""


def evaluate_candidate(model_id: str, questions: list[dict]) -> dict:
    print(f"\nEvaluating candidate SLM: {model_id}")
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        try:
            bnb = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_id, quantization_config=bnb, device_map="auto"
            )
        except Exception:
            model = AutoModelForCausalLM.from_pretrained(
                model_id, torch_dtype=torch.float16
            ).to(device)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id)

    model.eval()
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    correct = 0
    total_toks = 0
    total_sec = 0.0

    for item in questions:
        prompt = (
            f"Answer this astronomy multiple-choice question. "
            f"Reply with the single best option letter (A, B, C, or D) first, then a brief 1-sentence reason.\n\n"
            f"Question: {item['question']}\n{item['choices_formatted']}"
        )
        msgs = [{"role": "user", "content": prompt}]
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tok(txt, return_tensors="pt").to(model.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=48, do_sample=False, pad_token_id=tok.pad_token_id)
        dt = time.perf_counter() - t0
        gen = out[0][inp["input_ids"].shape[1]:]
        ans = tok.decode(gen, skip_special_tokens=True).strip()
        if extract_choice_letter(ans) == item["answer_letter"]:
            correct += 1
        total_toks += len(gen)
        total_sec += dt

    vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model_id": model_id,
        "params_millions": round(params_m, 1),
        "sample_size": len(questions),
        "astronomy_mcq_accuracy": round(correct / max(1, len(questions)), 4),
        "avg_latency_sec": round(total_sec / max(1, len(questions)), 3),
        "tokens_per_sec": round(total_toks / max(1e-4, total_sec), 2),
        "peak_vram_mb": round(vram_mb, 1),
    }


def main():
    cfg = load_config()
    eval_items = [
        x for x in read_jsonl(resolve_path(cfg["paths"]["eval_data_dir"]) / "eval_test.jsonl")
        if x["eval_type"] == "mmlu_mcq"
    ][:25]

    candidates = [
        cfg["models"]["primary_candidate"],
        cfg["models"]["secondary_candidate"],
    ]
    results = []
    for cid in candidates:
        try:
            results.append(evaluate_candidate(cid, eval_items))
        except Exception as e:
            results.append({"model_id": cid, "error": str(e)})

    out_path = resolve_path(cfg["paths"]["benchmarks_dir"]) / "base_model_comparison.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\nBase Model Comparison Results:")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
