"""
Stage 4: Supervised Fine-Tuning (SFT) using QLoRA (4-bit NF4 + LoRA).

Trains Qwen2.5-1.5B-Instruct on the AstroMind astronomy dataset (including
multi-level tutor explanations, factual astronomy QA, and uncertainty handling)
with zero test-set leakage, optimized for 6GB VRAM GPUs.
"""

import os
import json
import time
import math
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from src.utils import load_config, resolve_path, set_seed, read_jsonl


SYSTEM_PROMPT = (
    "You are AstroMind, an astronomy-specialized Small Language Model. "
    "Provide scientifically accurate, clear, and evidence-grounded explanations. "
    "Adapt your depth to the requested Difficulty Level (Beginner, Intermediate, or Advanced). "
    "If you lack verified information or live observation parameters, explicitly state your uncertainty rather than guessing."
)


class AstronomySFTDataset(Dataset):
    def __init__(self, records: list[dict], tokenizer, max_len: int = 640):
        self.samples = []
        for r in records:
            user_content = r["instruction"]
            if r.get("input"):
                user_content = f"[{r['input']}]\n{user_content}"

            messages_prompt = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ]
            messages_full = messages_prompt + [
                {"role": "assistant", "content": r["output"]},
            ]

            prompt_ids = tokenizer.apply_chat_template(
                messages_prompt, tokenize=True, add_generation_prompt=True, return_dict=False
            )
            full_ids = tokenizer.apply_chat_template(
                messages_full, tokenize=True, add_generation_prompt=False, return_dict=False
            )

            if len(full_ids) > max_len:
                full_ids = full_ids[:max_len]

            labels = [-100] * min(len(prompt_ids), len(full_ids)) + full_ids[len(prompt_ids):]
            if len(labels) < len(full_ids):
                labels += [-100] * (len(full_ids) - len(labels))
            # Skip examples where assistant tokens were completely truncated
            if all(l == -100 for l in labels):
                continue

            self.samples.append({
                "input_ids": torch.tensor(full_ids, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def collate_fn(batch, pad_id: int):
    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)

    for i, item in enumerate(batch):
        l = len(item["input_ids"])
        input_ids[i, :l] = item["input_ids"]
        attention_mask[i, :l] = 1
        labels[i, :l] = item["labels"]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def download_and_cache_base_model(model_id: str, cache_dir: Path) -> Path:
    local_dir = cache_dir / model_id.replace("/", "__")
    if local_dir.exists() and any(local_dir.iterdir()):
        return local_dir
    print(f"Downloading and caching base model {model_id} -> {local_dir}")
    local_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.save_pretrained(str(local_dir))
    mdl = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    mdl.save_pretrained(str(local_dir))
    del mdl
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return local_dir


def evaluate_loss(model, val_loader, device) -> float:
    model.eval()
    total_loss = 0.0
    steps = 0
    with torch.no_grad():
        for batch in val_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            total_loss += float(outputs.loss.item())
            steps += 1
    model.train()
    return total_loss / max(1, steps)


def main():
    cfg = load_config()
    set_seed(cfg["project"]["seed"])

    model_id = cfg["models"]["primary_candidate"]
    base_dir = resolve_path(cfg["paths"]["base_models_dir"])
    adapter_dir = resolve_path(cfg["paths"]["lora_adapter_dir"])
    proc_dir = resolve_path(cfg["paths"]["processed_data_dir"])
    bench_dir = resolve_path(cfg["paths"]["benchmarks_dir"])
    bench_dir.mkdir(parents=True, exist_ok=True)

    local_base_path = download_and_cache_base_model(model_id, base_dir)
    tokenizer = AutoTokenizer.from_pretrained(str(local_base_path))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_records = read_jsonl(proc_dir / "sft_train.jsonl")
    val_records = read_jsonl(proc_dir / "sft_val.jsonl")

    # Cap max_len at 512 for fast, low-VRAM QLoRA convergence on 6GB RTX 3050
    train_ds = AstronomySFTDataset(train_records, tokenizer, max_len=512)
    val_ds = AstronomySFTDataset(val_records, tokenizer, max_len=512)
    print(f"Prepared tokenized SFT datasets: train={len(train_ds)}, val={len(val_ds)}")

    ft_cfg = cfg["fine_tuning"]
    batch_size = int(ft_cfg["per_device_train_batch_size"])
    grad_accum = int(ft_cfg["gradient_accumulation_steps"])
    epochs = int(ft_cfg["num_train_epochs"])
    lr = float(ft_cfg["learning_rate"])

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, tokenizer.pad_token_id),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, tokenizer.pad_token_id),
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    used_4bit = False
    model = None

    if device == "cuda":
        try:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=ft_cfg["bnb_4bit_quant_type"],
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            model = AutoModelForCausalLM.from_pretrained(
                str(local_base_path),
                quantization_config=bnb_config,
                device_map="auto",
            )
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
            used_4bit = True
            print("Loaded base model in 4-bit NF4 QLoRA mode on CUDA.")
        except Exception as e:
            print(f"4-bit QLoRA unavailable ({e}), falling back to FP16 LoRA on CUDA...")
            model = AutoModelForCausalLM.from_pretrained(
                str(local_base_path),
                torch_dtype=torch.float16,
            ).to(device)
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
    else:
        print("CUDA not detected; training FP32 LoRA on CPU (slower)...")
        model = AutoModelForCausalLM.from_pretrained(str(local_base_path))

    lora_cfg = LoraConfig(
        r=int(ft_cfg["lora_r"]),
        lora_alpha=int(ft_cfg["lora_alpha"]),
        lora_dropout=float(ft_cfg["lora_dropout"]),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=ft_cfg["target_modules"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=float(ft_cfg["weight_decay"]),
    )
    total_opt_steps = math.ceil(len(train_loader) / grad_accum) * epochs
    warmup_steps = max(5, int(float(ft_cfg["warmup_ratio"]) * total_opt_steps))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    history = []
    init_val_loss = evaluate_loss(model, val_loader, device)
    print(f"Initial Val Loss (before SFT): {init_val_loss:.4f}")
    history.append({"epoch": 0, "train_loss": None, "val_loss": init_val_loss})

    model.train()
    for epoch in range(1, epochs + 1):
        ep_loss = 0.0
        opt_steps = 0
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss / grad_accum
            loss.backward()
            ep_loss += float(outputs.loss.item())

            if (step + 1) % grad_accum == 0 or (step + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                opt_steps += 1

        avg_train_loss = ep_loss / max(1, len(train_loader))
        val_loss = evaluate_loss(model, val_loader, device)
        history.append({
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 4),
            "val_loss": round(val_loss, 4),
        })
        print(f"Epoch {epoch}/{epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f}")

    elapsed = time.time() - t0
    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024 ** 2)
        if torch.cuda.is_available()
        else 0.0
    )

    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    training_summary = {
        "base_model": model_id,
        "method": "QLoRA (4-bit NF4)" if used_4bit else "LoRA (FP16)",
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_pct": round(100.0 * trainable_params / total_params, 3),
        "epochs": epochs,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "training_seconds": round(elapsed, 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "history": history,
    }
    with open(bench_dir / "sft_training_log.json", "w", encoding="utf-8") as f:
        json.dump(training_summary, f, indent=2)

    print(f"Saved AstroMind LoRA adapter -> {adapter_dir}")
    print(f"Training completed in {elapsed:.1f}s | Peak VRAM: {peak_vram_mb:.1f} MB")


if __name__ == "__main__":
    main()
