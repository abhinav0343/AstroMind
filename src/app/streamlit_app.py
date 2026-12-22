"""
Stage 7: AstroMind Interactive Streamlit Application.

Dark-space themed astronomy AI assistant featuring:
- Adaptive Explanation Tutor (Beginner / Intermediate / Advanced)
- Source-Grounded Answers with FAISS RAG citations & uncertainty guardrails
- Offline-First Local Inference Toggle (100% disconnected support)
- Live Astronomical Ephemeris & NASA Live Feeds
- Scientific Benchmark & Ablation Dashboard
"""

import json
import sys
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.utils import load_config, resolve_path
from src.models.astromind_engine import AstroMindEngine
from src.live.astro_live import get_local_sky_ephemeris, fetch_nasa_live_feeds


st.set_page_config(
    page_title="AstroMind | Astronomy SLM",
    page_icon="🔭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Deep-space dark navy CSS styling
st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at 15% 15%, #131b3a 0%, #090d1a 60%, #05070f 100%);
        color: #e2e8f0;
    }
    .astro-card {
        background: rgba(19, 27, 58, 0.72);
        border: 1px solid rgba(124, 58, 237, 0.35);
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 12px;
    }
    .astro-badge-high {
        background: rgba(16, 185, 129, 0.18);
        color: #34d399;
        border: 1px solid #10b981;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .astro-badge-warn {
        background: rgba(245, 158, 11, 0.18);
        color: #fbbf24;
        border: 1px solid #f59e0b;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .astro-badge-refuse {
        background: rgba(244, 63, 94, 0.18);
        color: #fb7185;
        border: 1px solid #f43f5e;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading AstroMind SLM and local FAISS vector index...")
def get_engine(mode: str, use_4bit: bool, offline_only: bool) -> AstroMindEngine:
    return AstroMindEngine(mode=mode, use_4bit=use_4bit, offline_only=offline_only)


def main():
    cfg = load_config()

    with st.sidebar:
        st.markdown("## 🔭 AstroMind")
        st.caption("Astronomy-Specialized Small Language Model (SLM)")
        st.divider()

        level = st.radio(
            "Explanation Depth",
            ["Beginner", "Intermediate", "Advanced"],
            index=1,
            help="Adapts scientific complexity and mathematical rigor.",
        )

        mode_map = {
            "AstroMind Full (SFT + RAG)": "sft_rag",
            "Astronomy Fine-Tuned (SFT Only)": "sft",
            "Base Pretrained (Qwen2.5-1.5B)": "base",
        }
        selected_mode_label = st.selectbox("Model Configuration", list(mode_map.keys()), index=0)
        mode = mode_map[selected_mode_label]

        use_4bit = st.toggle("4-bit NF4 Quantization", value=True)
        offline_only = st.toggle("Offline-First Mode (No Internet)", value=True)
        enforce_uncertainty = st.toggle("Strict Uncertainty Guardrail", value=True)

        st.divider()
        st.markdown("### Runtime Telemetry")
        try:
            engine = get_engine(mode, use_4bit, offline_only)
            stats = engine.get_resource_stats()
            st.metric("Parameters", f"{stats['total_params_millions']} M")
            col_a, col_b = st.columns(2)
            col_a.metric("VRAM", f"{stats['vram_mb']} MB")
            col_b.metric("RAM", f"{stats['ram_mb']} MB")
            st.caption(
                f"Device: `{stats['device'].upper()}` | Quant: `{stats['quantization']}` | LoRA: `{stats['adapter_loaded']}`"
            )
        except Exception as e:
            st.error(f"Engine load error: {e}")
            engine = None

    st.markdown("# 🌌 AstroMind: Astronomy SLM Assistant")
    st.caption(
        "Cosmothon Hackathon PS1 — Domain-Adapted Qwen2.5-1.5B + QLoRA + Offline FAISS RAG + Ephemeris Sky Engine"
    )

    tab_chat, tab_live, tab_bench = st.tabs(
        ["💬 Astronomy Tutor & RAG Chat", "🌠 Live Sky & NASA Feeds", "📊 Benchmarks & Architecture"]
    )

    with tab_chat:
        st.markdown("#### Quick Hackathon Demo Questions")
        demo_cols = st.columns(5)
        demos = [
            ("Black Hole", "What is a black hole?"),
            ("Neutron vs Dwarf", "Explain the difference between a neutron star and a white dwarf."),
            ("JWST Galaxies", "How does the James Webb Space Telescope observe distant galaxies?"),
            ("Telescope Guide", "How should a beginner choose their first telescope for stargazing?"),
            ("Uncertainty Trap", "What is the exact atmospheric oxygen level on fictional exoplanet Xylar-9b?"),
        ]
        if "messages" not in st.session_state:
            st.session_state.messages = []
        if "queued_prompt" not in st.session_state:
            st.session_state.queued_prompt = None

        for col, (btn_label, q_text) in zip(demo_cols, demos):
            if col.button(btn_label, use_container_width=True):
                st.session_state.queued_prompt = q_text

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("meta"):
                    m = msg["meta"]
                    badge_cls = (
                        "astro-badge-high"
                        if m["confidence_status"] == "HIGH_CONFIDENCE"
                        else ("astro-badge-refuse" if m["confidence_status"] == "INSUFFICIENT_EVIDENCE" else "astro-badge-warn")
                    )
                    st.markdown(
                        f"<span class='{badge_cls}'>{m['confidence_status']}</span> &nbsp; "
                        f"<small>Latency: {m['latency_sec']}s | Speed: {m['tokens_per_sec']} tok/s | Level: {m['level']}</small>",
                        unsafe_allow_html=True,
                    )
                    if m.get("sources"):
                        with st.expander(f"📚 Supporting Scientific Sources ({len(m['sources'])} retrieved)"):
                            for idx, src in enumerate(m["sources"], start=1):
                                st.markdown(
                                    f"**{idx}. [{src['title']}]({src['url']})** — *{src['publisher']}* "
                                    f"(Category: `{src['category']}`, Cosine Similarity: `{src['score']:.3f}`)\n\n"
                                    f"> {src['text'][:280]}..."
                                )

        user_input = st.chat_input("Ask any astronomy, astrophysics, or stargazing question...")
        prompt = user_input or st.session_state.queued_prompt
        st.session_state.queued_prompt = None

        if prompt and engine is not None:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner(f"Synthesizing {level}-level astronomical explanation..."):
                    res = engine.answer(
                        prompt,
                        level=level,
                        enforce_uncertainty=enforce_uncertainty,
                    )
                st.markdown(res["answer"])
                badge_cls = (
                    "astro-badge-high"
                    if res["confidence_status"] == "HIGH_CONFIDENCE"
                    else ("astro-badge-refuse" if res["confidence_status"] == "INSUFFICIENT_EVIDENCE" else "astro-badge-warn")
                )
                st.markdown(
                    f"<span class='{badge_cls}'>{res['confidence_status']}</span> &nbsp; "
                    f"<small>Latency: {res['latency_sec']}s | Speed: {res['tokens_per_sec']} tok/s | Level: {level}</small>",
                    unsafe_allow_html=True,
                )
                if res.get("sources"):
                    with st.expander(f"📚 Supporting Scientific Sources ({len(res['sources'])} retrieved)"):
                        for idx, src in enumerate(res["sources"], start=1):
                            st.markdown(
                                f"**{idx}. [{src['title']}]({src['url']})** — *{src['publisher']}* "
                                f"(Category: `{src['category']}`, Cosine Similarity: `{src['score']:.3f}`)\n\n"
                                f"> {src['text'][:280]}..."
                            )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": res["answer"],
                    "meta": {
                        "confidence_status": res["confidence_status"],
                        "latency_sec": res["latency_sec"],
                        "tokens_per_sec": res["tokens_per_sec"],
                        "level": level,
                        "sources": res.get("sources", []),
                    },
                })

    with tab_live:
        st.markdown("### 🌙 Local Offline Sky Ephemeris & Live Space Data")
        c1, c2 = st.columns(2)
        lat = c1.number_input("Observer Latitude (°)", value=28.6139, format="%.4f")
        lon = c2.number_input("Observer Longitude (°)", value=77.2090, format="%.4f")

        sky = get_local_sky_ephemeris(lat=lat, lon=lon)
        m1, m2, m3 = st.columns(3)
        m1.metric("Current Moon Phase", sky["moon"]["phase_name"])
        m2.metric("Lunar Illumination", f"{sky['moon']['illumination_pct']}%")
        m3.metric("Next Full Moon (UTC)", sky["moon"]["next_full_moon_utc"])

        col_p, col_s = st.columns(2)
        with col_p:
            st.markdown("#### Visible Planets Right Now (Computed Offline)")
            st.dataframe(pd.DataFrame(sky["planets"]), use_container_width=True, hide_index=True)
        with col_s:
            st.markdown("#### Upcoming Major Meteor Showers")
            st.dataframe(pd.DataFrame(sky["upcoming_meteor_showers"]), use_container_width=True, hide_index=True)

        st.divider()
        st.markdown("### 🛰️ Live NASA & Spaceflight Feeds")
        if offline_only:
            st.info("Offline-First Mode is enabled in the sidebar. Uncheck 'Offline-First Mode' to fetch live NASA APOD, Near-Earth Objects, and Spaceflight News.")
        else:
            with st.spinner("Querying NASA Open APIs & Spaceflight News..."):
                live = fetch_nasa_live_feeds()
            if live.get("apod"):
                apod = live["apod"]
                st.markdown(f"#### NASA Astronomy Picture of the Day: {apod['title']} ({apod['date']})")
                if apod.get("media_type") == "image" and apod.get("url"):
                    st.image(apod["url"], width=520)
                st.write(apod["explanation"])
            if live.get("near_earth_objects"):
                st.markdown(f"#### Near-Earth Objects Passing Today (Showing top 6 of {live.get('neo_total_today')})")
                st.dataframe(pd.DataFrame(live["near_earth_objects"]), use_container_width=True, hide_index=True)
            if live.get("news"):
                st.markdown("#### Latest Space Missions & Astronomy News")
                for n in live["news"]:
                    st.markdown(f"- **[{n['title']}]({n['url']})** — *{n['news_site']}* ({n['published_at']})")

    with tab_bench:
        st.markdown("### 📊 Scientific Evaluation & Efficiency Benchmarks")
        bench_dir = resolve_path(cfg["paths"]["benchmarks_dir"])
        fig_dir = resolve_path(cfg["paths"]["figures_dir"])

        eval_csv = bench_dir / "evaluation_summary.csv"
        if eval_csv.exists():
            df = pd.read_csv(eval_csv)
            st.markdown("#### Held-Out Test Set Ablation: Base vs SFT vs SFT + RAG")
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.warning("Evaluation summary not yet generated.")

        col_f1, col_f2 = st.columns(2)
        if (fig_dir / "benchmark_comparison.png").exists():
            col_f1.image(str(fig_dir / "benchmark_comparison.png"), caption="Ablation Performance Comparison")
        if (fig_dir / "training_loss_curve.png").exists():
            col_f2.image(str(fig_dir / "training_loss_curve.png"), caption="QLoRA Training Convergence")

        comp_json = bench_dir / "base_model_comparison.json"
        if comp_json.exists():
            st.markdown("#### Candidate Base Model Comparison (Spec Section 8)")
            with open(comp_json, "r", encoding="utf-8") as f:
                st.dataframe(pd.DataFrame(json.load(f)), use_container_width=True, hide_index=True)

        train_json = bench_dir / "sft_training_log.json"
        if train_json.exists():
            st.markdown("#### QLoRA Fine-Tuning Summary")
            with open(train_json, "r", encoding="utf-8") as f:
                st.json(json.load(f))


if __name__ == "__main__":
    main()
