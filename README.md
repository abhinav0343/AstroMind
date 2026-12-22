# 🔭 AstroMind — Astronomy-Specialized Small Language Model (SLM)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Base SLM](https://img.shields.io/badge/Base%20SLM-Qwen2.5--1.5B--Instruct-6366f1.svg)](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
[![Fine-Tuning](https://img.shields.io/badge/Fine--Tuning-4--bit%20NF4%20QLoRA-8b5cf6.svg)]()
[![Offline Ready](https://img.shields.io/badge/Offline--First-100%25%20Local%20FAISS%20%2B%204--bit-10b981.svg)]()

**Cosmothon Hackathon — Problem Statement 1**

**AstroMind** is an offline-first, evidence-grounded astronomy AI assistant built by combining **4-bit NF4 QLoRA Supervised Fine-Tuning** on `Qwen2.5-1.5B-Instruct` with a local **FAISS Retrieval-Augmented Generation (RAG)** knowledge base curated from NASA Science, the European Space Agency (ESA), Wikipedia Astronomy, and open scientific QA benchmarks (`MMLU-Astronomy`, `SciQ`).

---

## ✨ Key Capabilities
- **Adaptive Astronomy Tutor:** Explains concepts at **Beginner**, **Intermediate**, and **Advanced** scientific depths.
- **Source-Grounded RAG:** Retrieves verified passages via `BAAI/bge-small-en-v1.5` + local `FAISS IndexFlatIP` and displays citations with similarity scores.
- **Entity & Uncertainty Guardrail:** Rejects fictional designations, unverified future-year queries, and live sky questions lacking coordinates—reducing hallucination rate to **0.0%**.
- **100% Offline-First Execution:** Runs locally on a 6 GB GPU (`1.17 GB` VRAM in 4-bit NF4) with local embeddings, local FAISS index, and offline `ephem` sky calculations.
- **Live Astronomy Module:** Computes Moon phase, visible planets (altitude/azimuth/constellation), and upcoming meteor showers offline, plus optional live NASA Near-Earth Objects & Spaceflight News feeds.

---

## 📊 Verified Benchmark Results (Strictly Held-Out Test Set, Offline Mode)

| Configuration | MMLU-Astro MCQ | SciQ Open-QA | Combined Knowledge | Source Grounding | Hallucination Rate | Avg Latency | Speed | VRAM (4-bit) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Base Pretrained (`Qwen2.5-1.5B`)** | 45.0% | **65.0%** | 55.0% | 0.0% | 40.0% | 6.04s | 7.91 tok/s | 1,099.9 MB |
| **2. Astronomy Fine-Tuned (`QLoRA`)** | **80.0%** | 55.0% | **67.5%** | 0.0% | 60.0% | 4.99s | 8.43 tok/s | 1,178.7 MB |
| **3. AstroMind Full (`SFT + RAG`)** | **80.0%** | 40.0% | 60.0% | **55.0%** | **0.0%** | **3.19s** | **10.53 tok/s** | 1,170.4 MB |

*Data Leakage Audit: `999` SFT train / `110` validation / `234` held-out test items with **0 overlapping questions**.*

<p align="center">
  <img src="results/figures/benchmark_comparison.png" width="48%" alt="AstroMind Ablation Comparison" />
  <img src="results/figures/training_loss_curve.png" width="48%" alt="QLoRA Training Convergence" />
</p>

---

## 📁 Repository Structure

```text
AstroMind/
├── configs/
│   └── config.yaml                  # Hyperparameters, model IDs, RAG thresholds, API endpoints
├── data/
│   ├── raw/                         # Collected NASA, ESA, Wikipedia & HF astronomy datasets
│   ├── processed/                   # 391 RAG chunks & leakage-free SFT train/val JSONL splits
│   └── eval/                        # 234 strictly held-out evaluation questions & probes
├── models/
│   └── lora_adapter/                # Trained AstroMind QLoRA adapter weights (18.46M params)
├── vectorstore/                     # Pre-built offline FAISS index (astronomy.faiss & metadata.json)
├── results/
│   ├── benchmarks/                  # CSV/JSON evaluation summaries, training logs & demo transcripts
│   └── figures/                     # Ablation & training loss curve charts
├── src/
│   ├── data/                        # Corpus collection & zero-leakage dataset preparation
│   ├── models/                      # Base SLM comparison, QLoRA fine-tuning & inference engine
│   ├── rag/                         # Local FAISS vector store & retriever
│   ├── live/                        # Offline ephem sky ephemeris & NASA live feeds
│   ├── eval/                        # 3-way ablation & efficiency benchmarking suite
│   └── app/                         # Dark-space Streamlit web application
├── scripts/
│   ├── verify_demo.py               # Zero-leakage, offline-only & 7-demo verification script
│   └── generate_technical_report_pdf.py
├── run_pipeline.py                  # End-to-end pipeline orchestrator
├── launch_astromind.bat             # Windows 1-click launcher
├── launch_astromind.ps1             # PowerShell launcher
├── AstroMind_Technical_Report.pdf   # Full 5-page technical report & challenge log
├── HACKATHON_DEMO_GUIDE.md          # Judge presentation & live demo script
└── requirements.txt
```

---

## 🚀 Quickstart

### 1. Install Dependencies
```bash
conda create -n astromind python=3.10 -y
conda activate astromind
pip install -r requirements.txt
```
*(Pretrained base weights `Qwen/Qwen2.5-1.5B-Instruct` and `BAAI/bge-small-en-v1.5` are automatically downloaded and cached locally under `models/` on first run; the trained LoRA adapter and FAISS index are already included in this repository.)*

### 2. Launch the Interactive App
```bash
streamlit run src/app/streamlit_app.py
```
Or on Windows, double-click **`launch_astromind.bat`** (opens `http://localhost:8501`).

### 3. Reproduce Pipeline or Benchmarks
```bash
# Run full pipeline (data collection -> RAG index -> base comparison -> QLoRA SFT -> eval)
python run_pipeline.py

# Run offline verification & 7-scenario judge demo check
python scripts/verify_demo.py
```

---

## 📄 Documentation
- **[AstroMind_Technical_Report.pdf](AstroMind_Technical_Report.pdf)** — Complete build walkthrough, architecture, quantitative benchmarks, and engineering challenges resolved.
- **[HACKATHON_DEMO_GUIDE.md](HACKATHON_DEMO_GUIDE.md)** — 30-second pitch and step-by-step live demo checklist.
