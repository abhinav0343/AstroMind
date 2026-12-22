"""
Stage 1: Trusted Astronomy Corpus & Dataset Collection.

Collects verified astronomy documents with full provenance metadata from:
1. NASA Science (science.nasa.gov)
2. European Space Agency (esa.int)
3. Wikipedia MediaWiki API (CC-BY-SA) across all 16 AstroMind categories
4. Hugging Face open scientific QA datasets (MMLU-Astronomy & SciQ-Astronomy)
"""

import time
import json
from datetime import datetime
from typing import Any
import requests
from bs4 import BeautifulSoup
from datasets import load_dataset
from tqdm import tqdm

from src.utils import load_config, resolve_path, normalize_text, write_jsonl


HEADERS = {
    "User-Agent": "AstroMindResearchBot/1.0 (Cosmothon Astronomy SLM Educational Project)"
}


NASA_PAGES = [
    ("Solar System Overview", "https://science.nasa.gov/solar-system/", "Solar System"),
    ("Black Holes", "https://science.nasa.gov/universe/black-holes/", "Black Holes"),
    ("Stars and Stellar Evolution", "https://science.nasa.gov/universe/stars/", "Stars and Stellar Evolution"),
    ("Galaxies", "https://science.nasa.gov/universe/galaxies/", "Galaxies"),
    ("Exoplanets", "https://science.nasa.gov/exoplanets/", "Exoplanets"),
    ("Dark Matter and Dark Energy", "https://science.nasa.gov/universe/dark-matter-dark-energy/", "Dark Matter"),
    ("James Webb Space Telescope", "https://science.nasa.gov/mission/webb/", "Space Telescopes"),
    ("Hubble Space Telescope", "https://science.nasa.gov/mission/hubble/", "Space Telescopes"),
    ("Cosmology and Big Bang", "https://science.nasa.gov/universe/overview/", "Cosmology"),
    ("Meteors and Meteorites", "https://science.nasa.gov/solar-system/meteors-meteorites/", "Meteor Showers and Celestial Events"),
]

ESA_PAGES = [
    ("ESA Euclid Dark Universe Mission", "https://www.esa.int/Science_Exploration/Space_Science/Euclid", "Dark Energy"),
    ("ESA Gaia Milky Way Mapping", "https://www.esa.int/Science_Exploration/Space_Science/Gaia", "Galaxies"),
    ("ESA James Webb Overview", "https://www.esa.int/Science_Exploration/Space_Science/Webb", "Space Telescopes"),
    ("ESA Exoplanet Exploration", "https://www.esa.int/Science_Exploration/Space_Science/Exoplanets", "Exoplanets"),
]

WIKIPEDIA_TOPICS = [
    ("Solar System", "Solar System"),
    ("Planet", "Planets and Moons"),
    ("Moon", "Planets and Moons"),
    ("Jupiter", "Planets and Moons"),
    ("Saturn", "Planets and Moons"),
    ("Mars", "Planets and Moons"),
    ("Star", "Stars and Stellar Evolution"),
    ("Stellar evolution", "Stars and Stellar Evolution"),
    ("Main sequence", "Stars and Stellar Evolution"),
    ("Supernova", "Stars and Stellar Evolution"),
    ("Black hole", "Black Holes"),
    ("Event horizon", "Black Holes"),
    ("Schwarzschild radius", "Black Holes"),
    ("Hawking radiation", "Black Holes"),
    ("Neutron star", "Neutron Stars"),
    ("Pulsar", "Neutron Stars"),
    ("White dwarf", "White Dwarfs"),
    ("Chandrasekhar limit", "White Dwarfs"),
    ("Galaxy", "Galaxies"),
    ("Milky Way", "Galaxies"),
    ("Cosmology", "Cosmology"),
    ("Big Bang", "Cosmology"),
    ("Cosmic microwave background", "Cosmology"),
    ("Redshift", "Cosmology"),
    ("Dark matter", "Dark Matter"),
    ("Dark energy", "Dark Energy"),
    ("Astrophysics", "Astrophysics"),
    ("Hertzsprung-Russell diagram", "Astrophysics"),
    ("Gravitational wave", "Astrophysics"),
    ("Space telescope", "Space Telescopes"),
    ("James Webb Space Telescope", "Space Telescopes"),
    ("Hubble Space Telescope", "Space Telescopes"),
    ("Space exploration", "Space Exploration"),
    ("Apollo program", "Space Exploration"),
    ("Observational astronomy", "Astronomical Observations"),
    ("Amateur astronomy", "Astronomical Observations"),
    ("Astrophotography", "Astronomical Observations"),
    ("Telescope", "Astronomical Observations"),
    ("Exoplanet", "Exoplanets"),
    ("Transit photometry", "Exoplanets"),
    ("Radial velocity", "Exoplanets"),
    ("Meteor shower", "Meteor Showers and Celestial Events"),
    ("Lunar phase", "Meteor Showers and Celestial Events"),
    ("Solar eclipse", "Meteor Showers and Celestial Events"),
]


def fetch_html_article(title: str, url: str, publisher: str, category: str, license_str: str) -> dict[str, Any] | None:
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        if resp.status_code != 200:
            return None
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
            tag.decompose()
        paragraphs = []
        for p in soup.find_all(["p", "h2", "h3"]):
            txt = normalize_text(p.get_text(" ", strip=True))
            if len(txt) >= 45:
                paragraphs.append(txt)
        content = "\n".join(paragraphs[:30])
        if len(content) < 200:
            return None
        return {
            "title": title,
            "url": url,
            "publisher": publisher,
            "date": datetime.utcnow().strftime("%Y-%m-%d"),
            "license": license_str,
            "category": category,
            "content": content,
        }
    except Exception:
        return None


def fetch_wikipedia_article(page_title: str, category: str) -> dict[str, Any] | None:
    api_url = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "query",
        "format": "json",
        "prop": "extracts|info",
        "inprop": "url",
        "explaintext": True,
        "exsectionformat": "plain",
        "titles": page_title,
        "redirects": 1,
    }
    for attempt in range(3):
        try:
            resp = requests.get(api_url, params=params, headers=HEADERS, timeout=15)
            if resp.status_code == 429:
                time.sleep(2.0 * (attempt + 1))
                continue
            if resp.status_code != 200:
                return None
            pages = resp.json().get("query", {}).get("pages", {})
            for _, pdata in pages.items():
                extract = normalize_text(pdata.get("extract", ""))
                if len(extract) < 300:
                    return None
                words = extract.split()
                clipped = " ".join(words[:1400])
                return {
                    "title": pdata.get("title", page_title),
                    "url": pdata.get("fullurl", f"https://en.wikipedia.org/wiki/{page_title.replace(' ', '_')}"),
                    "publisher": "Wikipedia (CC-BY-SA Astronomy Encyclopedia)",
                    "date": datetime.utcnow().strftime("%Y-%m-%d"),
                    "license": "CC-BY-SA 4.0",
                    "category": category,
                    "content": clipped,
                }
        except Exception:
            time.sleep(1.0)
    return None


def collect_hf_astronomy_qa() -> list[dict[str, Any]]:
    qa_records = []

    # 1. MMLU Astronomy (strictly verified multiple choice questions)
    try:
        print("Fetching Hugging Face cais/mmlu (astronomy)...")
        mmlu = load_dataset("cais/mmlu", "astronomy")
        letters = ["A", "B", "C", "D"]
        for split_name in ["test", "validation", "dev"]:
            if split_name not in mmlu:
                continue
            for idx, row in enumerate(mmlu[split_name]):
                choices = row["choices"]
                ans_idx = int(row["answer"])
                ans_text = choices[ans_idx]
                choices_str = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(choices))
                qa_records.append({
                    "source": "cais/mmlu:astronomy",
                    "split_origin": split_name,
                    "id": f"mmlu_astro_{split_name}_{idx}",
                    "question": row["question"].strip(),
                    "choices": choices,
                    "choices_formatted": choices_str,
                    "answer_letter": letters[ans_idx],
                    "answer_text": ans_text.strip(),
                    "support": "",
                    "type": "mcq",
                })
    except Exception as e:
        print(f"Warning: MMLU astronomy download issue: {e}")

    # 2. SciQ filtered strictly for astronomy/astrophysics/space science
    astro_keywords = (
        "planet", "star", "galaxy", "galaxies", "solar system", "black hole",
        "nebula", "supernova", "orbit", "comet", "asteroid", "moon", "lunar",
        "telescope", "exoplanet", "cosmos", "universe", "big bang", "redshift",
        "constellation", "mercury", "venus", "mars", "jupiter", "saturn",
        "uranus", "neptune", "pluto", "white dwarf", "neutron star", "pulsar",
        "astronomy", "astronomer", "light-year", "light year", "parallax", "eclipse"
    )
    try:
        print("Fetching Hugging Face allenai/sciq (filtered for astronomy)...")
        sciq = load_dataset("allenai/sciq")
        for split_name in ["train", "validation", "test"]:
            if split_name not in sciq:
                continue
            for idx, row in enumerate(sciq[split_name]):
                q_lower = row["question"].lower()
                s_lower = (row.get("support") or "").lower()
                if any(kw in q_lower or kw in s_lower for kw in astro_keywords):
                    qa_records.append({
                        "source": "allenai/sciq",
                        "split_origin": split_name,
                        "id": f"sciq_astro_{split_name}_{idx}",
                        "question": row["question"].strip(),
                        "choices": [],
                        "choices_formatted": "",
                        "answer_letter": "",
                        "answer_text": row["correct_answer"].strip(),
                        "support": normalize_text(row.get("support", "")),
                        "type": "open_qa",
                    })
    except Exception as e:
        print(f"Warning: SciQ download issue: {e}")

    return qa_records


def main():
    cfg = load_config()
    raw_dir = resolve_path(cfg["paths"]["raw_data_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    documents = []
    print("Stage 1a: Collecting NASA Science pages...")
    for title, url, cat in tqdm(NASA_PAGES, desc="NASA"):
        doc = fetch_html_article(title, url, "NASA Science", cat, "Public Domain (US Gov)")
        if doc:
            documents.append(doc)
        time.sleep(0.15)

    print("Stage 1b: Collecting ESA Science pages...")
    for title, url, cat in tqdm(ESA_PAGES, desc="ESA"):
        doc = fetch_html_article(title, url, "European Space Agency (ESA)", cat, "ESA Open Access")
        if doc:
            documents.append(doc)
        time.sleep(0.15)

    print("Stage 1c: Collecting Wikipedia Astronomy Encyclopedia pages...")
    for title, cat in tqdm(WIKIPEDIA_TOPICS, desc="Wikipedia Astronomy"):
        doc = fetch_wikipedia_article(title, cat)
        if doc:
            documents.append(doc)
        time.sleep(0.6)

    corpus_out = raw_dir / "raw_documents.jsonl"
    write_jsonl(corpus_out, documents)
    print(f"Saved {len(documents)} trusted raw astronomy documents -> {corpus_out}")

    print("Stage 1d: Collecting Hugging Face astronomy QA datasets...")
    qa_records = collect_hf_astronomy_qa()
    qa_out = raw_dir / "hf_astronomy_qa.jsonl"
    write_jsonl(qa_out, qa_records)
    print(f"Saved {len(qa_records)} raw HF astronomy QA records -> {qa_out}")


if __name__ == "__main__":
    main()
