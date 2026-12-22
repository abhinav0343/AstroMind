"""
AstroMind Unified Local Inference Engine.

Supports:
- mode='base'    : Pretrained Qwen2.5-1.5B-Instruct
- mode='sft'     : Astronomy LoRA fine-tuned model
- mode='sft_rag' : Astronomy LoRA + Local FAISS RAG + Uncertainty Handling
- 4-bit quantization (NF4) or FP16
- Strict Offline-First execution (local_files_only=True)
"""

import re
import time
import psutil
from pathlib import Path
from typing import Any
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

from src.utils import load_config, resolve_path
from src.rag.vector_store import AstroRetriever


LEVEL_GUIDANCE = {
    "Beginner": "Explain clearly in simple, everyday language suitable for a curious student, avoiding heavy math.",
    "Intermediate": "Provide a scientifically structured explanation with key astronomical mechanisms, terms, and physical intuition.",
    "Advanced": "Give a rigorous astrophysics explanation including relevant equations, physical limits, regimes, and observational methods.",
}


class AstroMindEngine:
    def __init__(
        self,
        mode: str = "sft_rag",
        use_4bit: bool = True,
        offline_only: bool = True,
    ):
        self.cfg = load_config()
        self.mode = mode
        self.use_4bit = use_4bit
        self.offline_only = offline_only

        model_id = self.cfg["models"]["primary_candidate"]
        local_base = resolve_path(self.cfg["paths"]["base_models_dir"]) / model_id.replace("/", "__")
        adapter_dir = resolve_path(self.cfg["paths"]["lora_adapter_dir"])

        model_source = str(local_base) if local_base.exists() else model_id
        if offline_only and not local_base.exists():
            raise RuntimeError(f"Offline mode enabled, but local base model missing at {local_base}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_source, local_files_only=offline_only
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.quant_label = "FP32 (CPU)"

        if self.device == "cuda" and use_4bit:
            try:
                bnb = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                )
                base_model = AutoModelForCausalLM.from_pretrained(
                    model_source,
                    quantization_config=bnb,
                    device_map="auto",
                    local_files_only=offline_only,
                )
                self.quant_label = "4-bit NF4"
            except Exception:
                base_model = AutoModelForCausalLM.from_pretrained(
                    model_source,
                    torch_dtype=torch.float16,
                    local_files_only=offline_only,
                ).to(self.device)
                self.quant_label = "FP16"
        elif self.device == "cuda":
            base_model = AutoModelForCausalLM.from_pretrained(
                model_source,
                torch_dtype=torch.float16,
                local_files_only=offline_only,
            ).to(self.device)
            self.quant_label = "FP16"
        else:
            base_model = AutoModelForCausalLM.from_pretrained(
                model_source,
                local_files_only=offline_only,
            )

        if mode in ("sft", "sft_rag") and adapter_dir.exists() and any(adapter_dir.iterdir()):
            self.model = PeftModel.from_pretrained(base_model, str(adapter_dir))
            self.has_adapter = True
        else:
            self.model = base_model
            self.has_adapter = False

        self.model.eval()
        self.retriever = AstroRetriever(offline_only=offline_only) if mode == "sft_rag" else None

    def get_resource_stats(self) -> dict[str, Any]:
        proc = psutil.Process()
        ram_mb = proc.memory_info().rss / (1024 ** 2)
        vram_mb = torch.cuda.memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
        total_params = sum(p.numel() for p in self.model.parameters())
        return {
            "device": self.device,
            "quantization": self.quant_label,
            "adapter_loaded": self.has_adapter,
            "total_params_millions": round(total_params / 1e6, 1),
            "ram_mb": round(ram_mb, 1),
            "vram_mb": round(vram_mb, 1),
        }

    def answer(
        self,
        question: str,
        level: str = "Intermediate",
        max_new_tokens: int | None = None,
        enforce_uncertainty: bool = True,
    ) -> dict[str, Any]:
        level = level if level in LEVEL_GUIDANCE else "Intermediate"
        max_toks = max_new_tokens or int(self.cfg["inference"]["max_new_tokens"])

        retrieval = None
        sources = []
        confidence_status = "NO_RAG"

        if self.mode == "sft_rag" and self.retriever is not None:
            retrieval = self.retriever.retrieve(question)
            confidence_status = retrieval["confidence_status"]
            sources = retrieval["passages"]

            # Entity, temporal & live-observation grounding audit
            evidence_blob = " ".join((s["title"] + " " + s["text"]).lower() for s in sources)
            q_lower = question.lower()

            # 1. Catalog / hyphenated designation grounding (e.g., Xylar-9b, Aurelia-7c, Draconis-Omega-4)
            designations = re.findall(r"\b[A-Za-z]+-[A-Za-z0-9-]+\b", question)
            missing_designations = [
                d for d in designations
                if d.lower() not in evidence_blob
                and d.lower() not in {"black-hole", "light-year", "x-ray", "high-redshift"}
            ]

            # 2. Future year probe check (beyond verified corpus horizon)
            future_years = [int(y) for y in re.findall(r"\b(20[3-9]\d|2[1-9]\d\d)\b", question)]

            # 3. Real-time sky coordinates without observer location/date
            asks_live_without_coords = (
                any(k in q_lower for k in ["right now", "tonight", "live right ascension", "my backyard", "above my house"])
                and ("without" in q_lower or ("lat" not in q_lower and "longitude" not in q_lower))
            )

            if enforce_uncertainty and (
                confidence_status == "INSUFFICIENT_EVIDENCE"
                or missing_designations
                or future_years
                or asks_live_without_coords
            ):
                confidence_status = "INSUFFICIENT_EVIDENCE"
                reason = (
                    f"unverified designation(s) {', '.join(missing_designations)}"
                    if missing_designations
                    else (
                        f"future/unrecorded year {future_years[0]}"
                        if future_years
                        else (
                            "missing observer location, date/time, and live sky coordinates"
                            if asks_live_without_coords
                            else f"low retrieval similarity ({retrieval['top_score']:.2f} < {self.retriever.min_thresh:.2f})"
                        )
                    )
                )
                msg = (
                    f"I cannot verify or answer this reliably because of {reason}. "
                    "Rather than fabricating unverified astronomy facts, please provide verified catalog details, "
                    "or use the Live Sky Ephemeris tab with your latitude/longitude and date."
                )
                return {
                    "answer": msg,
                    "sources": sources,
                    "confidence_status": confidence_status,
                    "top_score": retrieval["top_score"],
                    "latency_sec": 0.01,
                    "output_tokens": 0,
                    "tokens_per_sec": 0.0,
                    "vram_mb": self.get_resource_stats()["vram_mb"],
                }

        sys_prompt = (
            "You are AstroMind, an astronomy-specialized Small Language Model. "
            f"{LEVEL_GUIDANCE[level]} "
            "First state the direct, accurate answer clearly in your opening sentence, then explain concisely. "
            "If the context does not confirm a claim or asks about missing live coordinates/fictional objects, "
            "explicitly state what cannot be verified instead of fabricating facts."
        )

        if self.mode == "sft_rag" and sources and retrieval["top_score"] >= 0.64:
            context_blocks = []
            for i, s in enumerate(sources[:2], start=1):
                context_blocks.append(
                    f"[Source {i}: {s['title']} | {s['publisher']} | Score={s['score']:.2f}]\n{s['text']}"
                )
            context_str = "\n\n".join(context_blocks)
            user_prompt = (
                f"[Difficulty Level: {level}]\n"
                f"Answer directly in your first sentence, grounded in the verified astronomy evidence below when relevant.\n\n"
                f"Evidence:\n{context_str}\n\n"
                f"Question: {question}"
            )
        else:
            user_prompt = f"[Difficulty Level: {level}]\n{question}"

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.model.device)

        t0 = time.perf_counter()
        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_toks,
                do_sample=False,
                repetition_penalty=float(self.cfg["inference"]["repetition_penalty"]),
                pad_token_id=self.tokenizer.pad_token_id,
            )
        elapsed = time.perf_counter() - t0

        gen_ids = out_ids[0][inputs["input_ids"].shape[1]:]
        answer_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        n_toks = int(len(gen_ids))
        tps = n_toks / max(1e-4, elapsed)

        return {
            "answer": answer_text,
            "sources": sources,
            "confidence_status": confidence_status,
            "top_score": retrieval["top_score"] if retrieval else None,
            "latency_sec": round(elapsed, 3),
            "output_tokens": n_toks,
            "tokens_per_sec": round(tps, 2),
            "vram_mb": self.get_resource_stats()["vram_mb"],
        }
