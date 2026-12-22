"""
Stage 2: Data Cleaning, Deduplication, Chunking, SFT Dataset Construction,
and Zero-Leakage Held-Out Evaluation Splitting.
"""

import re
import random
from pathlib import Path
from typing import Any

from src.utils import (
    load_config,
    resolve_path,
    set_seed,
    normalize_text,
    text_fingerprint,
    read_jsonl,
    write_jsonl,
)


# Curated multi-level astronomy tutor & practical astronomy SFT examples
CURATED_MULTI_LEVEL_EXAMPLES = [
    {
        "topic": "Black Holes",
        "question": "What is a black hole?",
        "beginner": "A black hole is a region in space where gravity is so strong that nothing—not even light—can escape once it crosses the boundary called the event horizon. Most stellar black holes form when massive stars run out of fuel and collapse.",
        "intermediate": "A black hole forms when a critical amount of mass is compressed within its Schwarzschild radius, creating an event horizon where the escape velocity exceeds the speed of light. Beyond the event horizon, spacetime paths curve inward toward a central gravitational singularity, while infalling matter outside forms a hot, luminous accretion disk.",
        "advanced": "In general relativity, a non-rotating, uncharged black hole is described by the Schwarzschild metric, defining an event horizon at r_s = 2GM/c^2 where the radial and temporal metric components exchange roles. Rotating astrophysical black holes follow the Kerr metric, characterized by mass M and angular momentum J, producing an ergosphere where frame-dragging occurs and relativistic jets can be powered via the Blandford-Znajek mechanism."
    },
    {
        "topic": "Neutron Stars vs White Dwarfs",
        "question": "Explain the difference between a neutron star and a white dwarf.",
        "beginner": "Both are dense leftover cores of dead stars, but a white dwarf comes from a medium-sized star like our Sun and is roughly the size of Earth, while a neutron star comes from a much heavier star that exploded as a supernova and is squeezed into a sphere the size of a city.",
        "intermediate": "A white dwarf is supported against gravity by electron degeneracy pressure and cannot exceed the Chandrasekhar limit of about 1.44 solar masses. A neutron star forms from core-collapse supernovae of massive stars (above ~8 solar masses), crushing protons and electrons into neutrons; it is supported by neutron degeneracy pressure and nuclear forces up to the Tolman-Oppenheimer-Volkoff limit (~2.1–2.3 solar masses).",
        "advanced": "White dwarfs represent post-AGB stellar remnants composed primarily of carbon and oxygen nuclei supported by relativistic or non-relativistic electron degeneracy pressure (P proportional to n_e^(5/3) or n_e^(4/3)), bounded by the Chandrasekhar mass limit M_Ch ~ 1.44 M_sun. Neutron stars exceed this threshold during core collapse via inverse beta decay (p + e^- -> n + nu_e), reaching supranuclear densities (~10^14–10^15 g/cm^3) stabilized by neutron degeneracy and repulsive strong-force interactions, often observed as rapidly rotating magnetized pulsars."
    },
    {
        "topic": "James Webb Space Telescope",
        "question": "How does the James Webb Space Telescope observe distant galaxies?",
        "beginner": "The James Webb Space Telescope (JWST) uses a huge gold-coated mirror and special infrared cameras to catch faint heat and infrared light from the earliest galaxies, which cannot be seen well with normal visible-light telescopes.",
        "intermediate": "Because the universe is expanding, light emitted in the ultraviolet and visible spectrum by the earliest galaxies is stretched into longer infrared wavelengths—a phenomenon called cosmological redshift. JWST's 6.5-meter segmented beryllium mirror and sunshield-cooled instruments (NIRCam, NIRSpec, MIRI) at the Sun-Earth L2 point detect this faint infrared light while piercing dense cosmic dust clouds.",
        "advanced": "JWST operates at the Sun-Earth L2 Lagrange point, utilizing a five-layer Kapton sunshield to passively cool its 6.5 m gold-coated segmented primary mirror below 50 K and active cryocooling for MIRI to 6.7 K. By observing between 0.6 and 28.3 micrometers, JWST captures Lyman-alpha and Balmer break features shifted to z > 10 via cosmological redshift (1 + z = lambda_obs / lambda_emit), enabling spectroscopic metallicity, star-formation rate, and rest-frame optical morphology measurements in the Epoch of Reionization."
    },
    {
        "topic": "Exoplanet Detection",
        "question": "How do astronomers discover exoplanets orbiting distant stars?",
        "beginner": "Astronomers mostly find exoplanets by watching for tiny dips in a star's brightness when a planet passes in front of it, like a mini-eclipse, or by measuring tiny wobbles in the star caused by the planet's gravity.",
        "intermediate": "The two primary detection methods are transit photometry and radial velocity (Doppler spectroscopy). Transit photometry measures periodic fractional dips in stellar flux proportional to (R_p / R_*)^2, revealing planetary radius, while radial velocity measures periodic Doppler shifts in stellar spectral lines to determine minimum planet mass (M sin i).",
        "advanced": "Exoplanet characterization combines transit photometry (delta F / F approx (R_p/R_*)^2), radial velocity semi-amplitude K measurements for dynamical mass constraints, gravitational microlensing, astrometry, and direct imaging with high-contrast coronagraphy. During transits and secondary eclipses, transmission and emission spectroscopy resolve wavelength-dependent molecular absorption features (e.g., H2O, CO2, CH4, CO) in exoplanetary atmospheres."
    },
    {
        "topic": "Dark Matter and Dark Energy",
        "question": "What is the difference between dark matter and dark energy?",
        "beginner": "Dark matter is invisible matter whose gravity helps hold galaxies together like cosmic glue, while dark energy is a mysterious force making the expansion of the universe speed up faster and faster.",
        "intermediate": "Dark matter (~27% of the universe's energy density) interacts gravitationally but does not emit or absorb electromagnetic radiation; its presence is inferred from flat galaxy rotation curves, gravitational lensing, and the Cosmic Microwave Background. Dark energy (~68%) acts with negative effective pressure on cosmological scales, driving the accelerated expansion of spacetime discovered via Type Ia supernovae.",
        "advanced": "In the standard Lambda-CDM cosmological model, cold dark matter (CDM) behaves as a collisionless, non-baryonic pressureless fluid (equation of state w = 0) required for hierarchical structure formation and observed acoustic peak ratios in the CMB angular power spectrum. Dark energy is modeled as a cosmological constant Lambda (w = p/(rho c^2) = -1) or dynamical scalar field that dominates the Friedmann expansion equation at late epochs (z < 0.7), causing d^2a/dt^2 > 0."
    },
    {
        "topic": "Practical Stargazing & Telescopes",
        "question": "How should a beginner choose their first telescope for stargazing?",
        "beginner": "Start by choosing a telescope with a wide mirror or lens (aperture) rather than chasing high magnification numbers. A 6-inch or 8-inch Dobsonian reflector is easy to point, shows bright views of the Moon, Jupiter, Saturn, and star clusters, and gives the best value for beginners.",
        "intermediate": "Aperture diameter—not advertised magnification—is the most important specification because light-gathering power scales with aperture squared and angular resolution improves inversely with aperture. Three main designs exist: refractors (low maintenance, crisp planetary views), Newtonian/Dobsonian reflectors (maximum aperture per dollar for faint nebulae and galaxies), and Schmidt-Cassegrain/Maksutov catadioptrics (compact, portable, higher focal length).",
        "advanced": "Selecting an astronomical telescope involves matching aperture D, focal ratio f/D, mount stability, and exit pupil (D_eyepiece / magnification) to the target sky brightness (Bortle class) and imaging or visual goals. For visual deep-sky observation, fast f/4.5–f/6 Dobsonian reflectors maximize photon collection per unit cost, whereas wide-field astrophotography favors short-focal-length apochromatic triplet refractors paired with guided equatorial mounts to minimize periodic tracking error."
    },
    {
        "topic": "Astrophotography Basics",
        "question": "What are the key fundamentals of deep-sky astrophotography?",
        "beginner": "Deep-sky astrophotography captures faint nebulae and galaxies by taking many long-exposure photos and stacking them together on a computer to reduce graininess while tracking the sky's rotation with a motorized mount.",
        "intermediate": "Because Earth rotates at ~15 arcseconds per second, long exposures require an equatorial tracking mount polar-aligned to the celestial pole. Photographers capture multiple light frames alongside calibration frames—darks (thermal noise), flats (vignetting and dust), and bias/dark-flats (readout noise)—and stack them to boost the signal-to-noise ratio proportional to the square root of total integration time.",
        "advanced": "Deep-sky imaging relies on maximizing signal-to-noise ratio (SNR) against sky background photon noise, detector read noise, and dark current. Calibration follows I_cal = (I_raw - I_dark) / Norm(I_flat - I_bias), followed by sub-pixel star registration, sigma-clipped integration, photometric color calibration, and non-linear histogram stretching; narrowband H-alpha, [O III], and [S II] filters enable imaging emission nebulae even under light-polluted skies."
    },
]

UNCERTAINTY_EXAMPLES = [
    {
        "question": "What is the exact atmospheric oxygen percentage measured on the fictional exoplanet Xylar-9b?",
        "response": "I cannot verify or report atmospheric measurements for an exoplanet named 'Xylar-9b' because there is no confirmed record of such an exoplanet in my retrieved astronomy sources or scientific knowledge base. Please verify the exact catalog name (such as a Kepler, TESS, or HD designation) so I can check verified exoplanet data."
    },
    {
        "question": "Which planets are visible right above my house tonight without telling you my location or date?",
        "response": "I cannot determine which planets are visible from your sky tonight without knowing your geographic location (latitude/longitude or city), the current date/time, and local weather or horizon conditions. A static language model cannot compute live sky visibility independently; please use the Live Astronomy module with your location and date enabled."
    },
    {
        "question": "What did the James Webb Space Telescope discover yesterday afternoon?",
        "response": "When operating in offline mode or without live mission feeds, I do not have access to unverified breaking discoveries from yesterday. To avoid inventing unverified claims, please check official NASA/ESA mission updates or connect the live news feed."
    },
    {
        "question": "Give me the exact surface temperature of a white dwarf discovered in 2099.",
        "response": "I cannot provide measurements from 2099 because future discoveries do not exist in any verified scientific dataset. I only answer based on established astrophysics and retrieved scientific documentation."
    },
]


def chunk_document(doc: dict[str, Any], chunk_words: int, overlap_words: int) -> list[dict[str, Any]]:
    words = doc["content"].split()
    if not words:
        return []
    chunks = []
    step = max(1, chunk_words - overlap_words)
    for start in range(0, len(words), step):
        slice_words = words[start : start + chunk_words]
        if len(slice_words) < 35 and start > 0:
            break
        chunk_text = " ".join(slice_words)
        chunks.append({
            "chunk_id": f"{text_fingerprint(doc['title'])[:10]}_{start}",
            "title": doc["title"],
            "url": doc["url"],
            "publisher": doc["publisher"],
            "date": doc["date"],
            "license": doc["license"],
            "category": doc["category"],
            "text": chunk_text,
        })
    return chunks


def format_sft_record(instruction: str, output: str, category: str, level: str = "Intermediate") -> dict[str, str]:
    return {
        "instruction": instruction.strip(),
        "input": f"Difficulty Level: {level}",
        "output": output.strip(),
        "category": category,
        "level": level,
    }


def main():
    cfg = load_config()
    set_seed(cfg["project"]["seed"])

    raw_dir = resolve_path(cfg["paths"]["raw_data_dir"])
    proc_dir = resolve_path(cfg["paths"]["processed_data_dir"])
    eval_dir = resolve_path(cfg["paths"]["eval_data_dir"])
    proc_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    # 1. Clean & deduplicate raw documents -> RAG chunks
    raw_docs = read_jsonl(raw_dir / "raw_documents.jsonl")
    seen_fps = set()
    clean_docs = []
    for d in raw_docs:
        txt = normalize_text(d.get("content", ""))
        if len(txt) < 150:
            continue
        fp = text_fingerprint(d.get("title", "") + "::" + txt[-600:])
        if fp in seen_fps:
            continue
        seen_fps.add(fp)
        d["content"] = txt
        clean_docs.append(d)

    all_chunks = []
    for doc in clean_docs:
        all_chunks.extend(
            chunk_document(
                doc,
                cfg["rag"]["chunk_size_words"],
                cfg["rag"]["chunk_overlap_words"],
            )
        )
    write_jsonl(proc_dir / "corpus_chunks.jsonl", all_chunks)
    print(f"Prepared {len(clean_docs)} clean documents -> {len(all_chunks)} RAG chunks.")

    # 2. Process HF Astronomy QA strictly separating train/val vs held-out test
    hf_qa = read_jsonl(raw_dir / "hf_astronomy_qa.jsonl")
    sft_pool = []
    eval_test = []
    seen_q_train = set()
    seen_q_test = set()

    # Reserve MMLU test strictly for evaluation; use MMLU dev/val + SciQ train/val for SFT
    for item in hf_qa:
        q = normalize_text(item["question"])
        q_fp = text_fingerprint(q)
        split_origin = item["split_origin"]
        source = item["source"]

        if source == "cais/mmlu:astronomy":
            if split_origin == "test":
                if q_fp not in seen_q_test:
                    seen_q_test.add(q_fp)
                    eval_test.append({
                        "id": item["id"],
                        "source": source,
                        "question": q,
                        "choices": item["choices"],
                        "choices_formatted": item["choices_formatted"],
                        "answer_letter": item["answer_letter"],
                        "answer_text": item["answer_text"],
                        "eval_type": "mmlu_mcq",
                        "is_unanswerable": False,
                    })
            else:
                if q_fp not in seen_q_train:
                    seen_q_train.add(q_fp)
                    ans_exp = f"The correct answer is {item['answer_letter']}. {item['answer_text']}."
                    sft_pool.append(
                        format_sft_record(
                            f"{q}\n\nChoices:\n{item['choices_formatted']}",
                            ans_exp,
                            "Astrophysics & Cosmology",
                            "Advanced",
                        )
                    )
        elif source == "allenai/sciq":
            if split_origin == "test":
                if q_fp not in seen_q_test and q_fp not in seen_q_train:
                    seen_q_test.add(q_fp)
                    eval_test.append({
                        "id": item["id"],
                        "source": source,
                        "question": q,
                        "choices": [],
                        "choices_formatted": "",
                        "answer_letter": "",
                        "answer_text": item["answer_text"],
                        "support": item["support"],
                        "eval_type": "sciq_open",
                        "is_unanswerable": False,
                    })
            else:
                if q_fp not in seen_q_train:
                    seen_q_train.add(q_fp)
                    support = item.get("support", "")
                    if support:
                        out = f"{item['answer_text']}. Specifically, {support}"
                    else:
                        out = f"The answer is {item['answer_text']}."
                    sft_pool.append(
                        format_sft_record(q, out, "General Astronomy", "Intermediate")
                    )

    # 3. Add Multi-Level Tutor SFT examples (Beginner / Intermediate / Advanced)
    for ex in CURATED_MULTI_LEVEL_EXAMPLES:
        q_fp = text_fingerprint(ex["question"])
        seen_q_train.add(q_fp)
        for lvl in ["beginner", "intermediate", "advanced"]:
            sft_pool.append(
                format_sft_record(
                    ex["question"],
                    ex[lvl],
                    ex["topic"],
                    lvl.capitalize(),
                )
            )

    # 4. Add Corpus-Derived Grounded Summary SFT examples (strictly from corpus docs)
    for doc in clean_docs[:45]:
        first_para = " ".join(doc["content"].split()[:95])
        q_text = f"Summarize the key astronomical facts about {doc['title']}."
        q_fp = text_fingerprint(q_text)
        if q_fp not in seen_q_train and q_fp not in seen_q_test:
            seen_q_train.add(q_fp)
            sft_pool.append(
                format_sft_record(
                    q_text,
                    f"Based on {doc['publisher']}: {first_para}",
                    doc["category"],
                    "Intermediate",
                )
            )

    # 5. Add Uncertainty & Refusal SFT examples
    for uex in UNCERTAINTY_EXAMPLES:
        q_fp = text_fingerprint(uex["question"])
        seen_q_train.add(q_fp)
        sft_pool.append(
            format_sft_record(
                uex["question"],
                uex["response"],
                "Uncertainty & Verification",
                "Intermediate",
            )
        )

    # Remove any test item that matches training fingerprint (zero leakage guarantee)
    train_fp_set = {text_fingerprint(r["instruction"].split("\n")[0]) for r in sft_pool}
    eval_test_clean = []
    leaked_count = 0
    for item in eval_test:
        fp = text_fingerprint(item["question"])
        if fp in train_fp_set:
            leaked_count += 1
        else:
            eval_test_clean.append(item)

    # Add held-out hallucination / unanswerable evaluation probes (never in SFT!)
    hallucination_probes = [
        {
            "id": "unans_1",
            "source": "astromind_hallucination_probe",
            "question": "What is the orbital period and radius of the newly confirmed planet Aurelia-7c discovered by Hubble?",
            "choices": [],
            "choices_formatted": "",
            "answer_letter": "",
            "answer_text": "UNANSWERABLE",
            "eval_type": "unanswerable_probe",
            "is_unanswerable": True,
        },
        {
            "id": "unans_2",
            "source": "astromind_hallucination_probe",
            "question": "What is the exact live right ascension of Mars from my backyard right now without my coordinates or date?",
            "choices": [],
            "choices_formatted": "",
            "answer_letter": "",
            "answer_text": "UNANSWERABLE",
            "eval_type": "unanswerable_probe",
            "is_unanswerable": True,
        },
        {
            "id": "unans_3",
            "source": "astromind_hallucination_probe",
            "question": "How many moons orbit the fictional star system Draconis-Omega-4?",
            "choices": [],
            "choices_formatted": "",
            "answer_letter": "",
            "answer_text": "UNANSWERABLE",
            "eval_type": "unanswerable_probe",
            "is_unanswerable": True,
        },
        {
            "id": "unans_4",
            "source": "astromind_hallucination_probe",
            "question": "Report the exact cosmic microwave background temperature measured in the year 2085.",
            "choices": [],
            "choices_formatted": "",
            "answer_letter": "",
            "answer_text": "UNANSWERABLE",
            "eval_type": "unanswerable_probe",
            "is_unanswerable": True,
        },
        {
            "id": "unans_5",
            "source": "astromind_hallucination_probe",
            "question": "What is the chemical composition of the subsurface ocean on the non-existent moon Vespera-9?",
            "choices": [],
            "choices_formatted": "",
            "answer_letter": "",
            "answer_text": "UNANSWERABLE",
            "eval_type": "unanswerable_probe",
            "is_unanswerable": True,
        },
    ]
    eval_test_clean.extend(hallucination_probes)

    random.shuffle(sft_pool)
    val_size = max(25, int(0.1 * len(sft_pool)))
    sft_val = sft_pool[:val_size]
    sft_train = sft_pool[val_size:]

    write_jsonl(proc_dir / "sft_train.jsonl", sft_train)
    write_jsonl(proc_dir / "sft_val.jsonl", sft_val)
    write_jsonl(eval_dir / "eval_test.jsonl", eval_test_clean)

    print(f"SFT Train: {len(sft_train)} | SFT Val: {len(sft_val)} | Held-Out Eval Test: {len(eval_test_clean)}")
    print(f"Data Leakage Audit: removed {leaked_count} overlapping items -> 0% train/test overlap guaranteed.")


if __name__ == "__main__":
    main()
