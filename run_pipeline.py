"""
Master End-to-End Pipeline Runner for AstroMind.
Executes Data Collection -> Preparation -> FAISS RAG Index -> Base Model Comparison
-> QLoRA Fine-Tuning -> Held-Out Scientific Evaluation.
"""

import argparse
from src.data import collect_corpus, prepare_datasets
from src.rag import vector_store
from src.models import compare_base_models, finetune_lora
from src.eval import evaluate_astromind


def main():
    parser = argparse.ArgumentParser(description="Run AstroMind end-to-end pipeline.")
    parser.add_argument("--skip-collect", action="store_true", help="Skip downloading raw data.")
    parser.add_argument("--skip-compare", action="store_true", help="Skip comparing candidate base models.")
    parser.add_argument("--skip-train", action="store_true", help="Skip QLoRA fine-tuning.")
    args = parser.parse_args()

    if not args.skip_collect:
        print("\n>>> PHASE 1: Collecting NASA, ESA, Wikipedia & HF Astronomy Corpus <<<")
        collect_corpus.main()

    print("\n>>> PHASE 2: Cleaning, Chunking, SFT & Zero-Leakage Held-Out Splits <<<")
    prepare_datasets.main()

    print("\n>>> PHASE 3: Building Local Offline FAISS Astronomy Vector Store <<<")
    vector_store.main()

    if not args.skip_compare:
        print("\n>>> PHASE 4: Comparing Candidate Base SLMs (Qwen2.5-1.5B vs SmolLM2-1.7B) <<<")
        compare_base_models.main()

    if not args.skip_train:
        print("\n>>> PHASE 5: QLoRA Supervised Fine-Tuning on GPU <<<")
        finetune_lora.main()

    print("\n>>> PHASE 6: Running Scientific Evaluation (Base vs SFT vs SFT+RAG + Offline Verification) <<<")
    evaluate_astromind.main()

    print("\nAstroMind pipeline finished successfully!")


if __name__ == "__main__":
    main()
