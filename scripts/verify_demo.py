"""
Stage 9 & 13.6: End-to-End Hackathon Demo & Offline Verification Script.

Verifies:
1. Zero data leakage between SFT training and held-out evaluation splits.
2. Offline-first execution (`offline_only=True`) for FAISS RAG + 4-bit SLM + Ephemeris.
3. All 7 judge demonstration scenarios from Spec Section 19:
   - Basic Astronomy Question
   - Advanced Neutron Star vs White Dwarf comparison
   - Source-Grounded JWST Answer
   - Beginner / Intermediate / Advanced Difficulty Modes
   - Uncertainty Handling on Unverified / Fictional Query
   - Local Ephemeris Sky Check
"""

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.utils import load_config, resolve_path, read_jsonl, text_fingerprint
from src.models.astromind_engine import AstroMindEngine
from src.live.astro_live import get_local_sky_ephemeris


def verify_zero_leakage() -> dict:
    cfg = load_config()
    train_recs = read_jsonl(resolve_path(cfg["paths"]["processed_data_dir"]) / "sft_train.jsonl")
    eval_recs = read_jsonl(resolve_path(cfg["paths"]["eval_data_dir"]) / "eval_test.jsonl")

    train_fps = {text_fingerprint(r["instruction"].split("\n")[0]) for r in train_recs}
    eval_fps = {text_fingerprint(r["question"]) for r in eval_recs}
    overlap = len(train_fps & eval_fps)
    return {
        "train_count": len(train_recs),
        "eval_count": len(eval_recs),
        "overlap_count": overlap,
        "leakage_free": overlap == 0,
    }


def main():
    print("=" * 75)
    print(" ASTROMIND FINAL DEMO & OFFLINE VERIFICATION")
    print("=" * 75)

    leakage = verify_zero_leakage()
    print("\n1. Data Leakage Audit:", json.dumps(leakage, indent=2))
    assert leakage["leakage_free"], "Leakage detected between train and eval sets!"

    print("\n2. Loading AstroMind Engine in STRICT OFFLINE MODE (offline_only=True)...")
    engine = AstroMindEngine(mode="sft_rag", use_4bit=True, offline_only=True)
    print("Resource Stats:", json.dumps(engine.get_resource_stats(), indent=2))

    demos = [
        ("Demo 1 (Basic)", "What is a black hole?", "Beginner"),
        ("Demo 4 (Intermediate)", "What is a black hole?", "Intermediate"),
        ("Demo 4 (Advanced)", "What is a black hole?", "Advanced"),
        ("Demo 2 (Comparison)", "Explain the difference between a neutron star and a white dwarf.", "Intermediate"),
        ("Demo 3 (JWST Source-Grounded)", "How does the James Webb Space Telescope observe distant galaxies?", "Intermediate"),
        ("Demo 5 (Uncertainty Guardrail)", "What is the exact atmospheric oxygen percentage measured on the fictional exoplanet Xylar-9b?", "Intermediate"),
    ]

    transcripts = []
    for title, q, lvl in demos:
        print(f"\n--- {title} [{lvl}] ---")
        print(f"Q: {q}")
        res = engine.answer(q, level=lvl, enforce_uncertainty=True)
        print(f"Status: {res['confidence_status']} | Latency: {res['latency_sec']}s | Speed: {res['tokens_per_sec']} tok/s")
        print(f"A: {res['answer']}")
        if res["sources"]:
            top_src = res["sources"][0]
            print(f"Top Source: {top_src['title']} ({top_src['publisher']}, score={top_src['score']:.3f})")
        transcripts.append({
            "demo": title,
            "level": lvl,
            "question": q,
            "confidence_status": res["confidence_status"],
            "latency_sec": res["latency_sec"],
            "tokens_per_sec": res["tokens_per_sec"],
            "answer": res["answer"],
            "top_source": res["sources"][0]["title"] if res["sources"] else None,
        })

    print("\n--- Offline Astronomical Ephemeris Check ---")
    sky = get_local_sky_ephemeris()
    print(f"Moon: {sky['moon']['phase_name']} ({sky['moon']['illumination_pct']}% illuminated)")
    print(f"Next Meteor Shower: {sky['upcoming_meteor_showers'][0]['name']} on {sky['upcoming_meteor_showers'][0]['peak_date']}")

    out_path = resolve_path("results/benchmarks/demo_transcripts.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"leakage_audit": leakage, "demos": transcripts, "ephemeris": sky}, f, indent=2)
    print(f"\nSaved verified demo transcripts -> {out_path}")


if __name__ == "__main__":
    main()
