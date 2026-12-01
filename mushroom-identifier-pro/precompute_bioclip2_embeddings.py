#!/usr/bin/env python3
"""
MycoGuard Pro — BioCLIP 2 Precomputation & Benchmark Pipeline (Steps 6, 7 & 9)
==============================================================================
Run locally or in Google Colab (with GPU) to:
  1. Fetch macrofungi species from iNaturalist API (zh-HK with zh-CN fallback).
  2. Filter out lichens and non-mushroom microfungi/molds/yeasts (Step 6).
  3. Attach curated 4-tier toxicity & deadly lookalike warnings (Step 6).
  4. Precompute L2-normalized BioCLIP 2 (imageomics/bioclip-2, ViT-L/14, 768-dim)
     taxonomic text embeddings and export compact FP16 `.bin` + `taxa_manifest.json` (Step 7).
  5. Optional: Benchmark Top-1 / Top-5 zero-shot accuracy on iNaturalist
     research-grade observations (Step 9).

Usage:
  pip install torch open_clip_torch requests pillow numpy tqdm
  python precompute_bioclip2_embeddings.py --max-taxa 2000 --out-dir ./bioclip2_assets
  python precompute_bioclip2_embeddings.py --benchmark --samples-per-class 3 --out-dir ./bioclip2_assets
"""

import argparse
import json
import os
import time
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import requests
from tqdm import tqdm

# Classes / orders to EXCLUDE (lichenized fungi, yeasts, rusts, smuts, molds)
EXCLUDED_CLASSES = {
    "Lecanoromycetes",
    "Lichinomycetes",
    "Arthoniomycetes",
    "Eurotiomycetes",
    "Saccharomycetes",
    "Pucciniomycetes",
    "Ustilaginomycetes",
    "Sordariomycetes",
    "Dothideomycetes",
    "Leotiomycetes",
    "Taphrinomycetes",
    "Schizosaccharomycetes",
}

# Curated high-priority toxicity & lookalike overrides (expandable via CSV/JSON)
TOXICITY_OVERRIDES: Dict[str, Dict] = {
    "Amanita exitialis": {"toxicity": "deadly", "lookalikes": ["Volvariella volvacea", "Agaricus bisporus"]},
    "Amanita phalloides": {"toxicity": "deadly", "lookalikes": ["Volvariella volvacea", "Agaricus bisporus"]},
    "Amanita virosa": {"toxicity": "deadly", "lookalikes": ["Agaricus bisporus", "Volvariella volvacea"]},
    "Amanita verna": {"toxicity": "deadly", "lookalikes": ["Agaricus bisporus"]},
    "Amanita bisporigera": {"toxicity": "deadly", "lookalikes": ["Agaricus bisporus"]},
    "Russula subnigricans": {"toxicity": "deadly", "lookalikes": ["Russula nigricans"]},
    "Galerina marginata": {"toxicity": "deadly", "lookalikes": ["Lentinula edodes", "Kuehneromyces mutabilis"]},
    "Cortinarius rubellus": {"toxicity": "deadly", "lookalikes": ["Cantharellus cibarius"]},
    "Gyromitra esculenta": {"toxicity": "deadly", "lookalikes": ["Morchella esculenta"]},
    "Podostroma cornu-damae": {"toxicity": "deadly", "lookalikes": ["Ganoderma lucidum"]},
    "Chlorophyllum molybdites": {"toxicity": "toxic", "lookalikes": ["Agaricus bisporus", "Termitomyces albuminosus", "Macrolepiota procera"]},
    "Amanita muscaria": {"toxicity": "toxic", "lookalikes": ["Amanita caesarea"]},
    "Omphalotus olearius": {"toxicity": "toxic", "lookalikes": ["Cantharellus cibarius"]},
    "Inocybe rimosa": {"toxicity": "toxic", "lookalikes": ["Termitomyces albuminosus"]},
    "Entoloma sinuatum": {"toxicity": "toxic", "lookalikes": ["Agaricus bisporus"]},
    "Rubroboletus satanas": {"toxicity": "toxic", "lookalikes": ["Boletus edulis"]},
    "Volvariella volvacea": {"toxicity": "edible", "lookalikes": ["Amanita exitialis", "Amanita phalloides"]},
    "Lentinula edodes": {"toxicity": "edible", "lookalikes": ["Galerina marginata"]},
    "Agaricus bisporus": {"toxicity": "edible", "lookalikes": ["Amanita exitialis", "Chlorophyllum molybdites"]},
    "Cantharellus cibarius": {"toxicity": "edible", "lookalikes": ["Omphalotus olearius", "Cortinarius rubellus"]},
    "Boletus edulis": {"toxicity": "edible", "lookalikes": ["Rubroboletus satanas"]},
    "Termitomyces albuminosus": {"toxicity": "edible", "lookalikes": ["Chlorophyllum molybdites"]},
    "Pleurotus ostreatus": {"toxicity": "edible", "lookalikes": []},
    "Coprinus comatus": {"toxicity": "edible", "lookalikes": ["Chlorophyllum molybdites"]},
    "Morchella esculenta": {"toxicity": "edible", "lookalikes": ["Gyromitra esculenta"]},
}


def fetch_inat_fungi(max_taxa: int = 2000) -> List[Dict]:
    """Fetch macrofungi species from iNaturalist (zh-HK with zh-CN fallback)."""
    taxa: List[Dict] = []
    seen = set()
    page = 1
    per_page = 200

    # Target Agaricomycetes (47169) and Pezizomycetes (54659) to cleanly exclude lichens/molds
    macrofungi_roots = [47169, 54659]

    for root_id in macrofungi_roots:
        page = 1
        while len(taxa) < max_taxa:
            url = "https://api.inaturalist.org/v1/taxa"
            params = {
                "taxon_id": root_id,
                "rank": "species",
                "is_active": "true",
                "order_by": "observations_count",
                "per_page": per_page,
                "page": page,
                "locale": "zh-HK",
            }
            resp = requests.get(url, params=params, timeout=30)
            resp.raise_for_status()
            results = resp.json().get("results", [])
            if not results:
                break

            for r in results:
                sci = r.get("name", "").strip()
                if not sci or sci in seen:
                    continue
                ancestors = r.get("ancestors", [])
                ancestor_names = {a.get("name") for a in ancestors}
                if ancestor_names & EXCLUDED_CLASSES:
                    continue

                seen.add(sci)
                zh_hk = r.get("preferred_common_name") or ""
                en_name = r.get("english_common_name") or sci
                lineage_parts = [a.get("name") for a in ancestors if a.get("rank") in {"kingdom", "phylum", "class", "order", "family", "genus"}]
                lineage_parts.append(sci)
                lineage_str = " ".join(lineage_parts)

                override = TOXICITY_OVERRIDES.get(sci, {})
                taxa.append({
                    "id": sci.lower().replace(" ", "_"),
                    "inat_id": r.get("id"),
                    "sci": sci,
                    "zhHK": zh_hk or sci,
                    "zhCN": zh_hk or sci,
                    "en": en_name,
                    "lineage": lineage_str,
                    "toxicity": override.get("toxicity", "unknown"),
                    "lookalikes": override.get("lookalikes", []),
                })
                if len(taxa) >= max_taxa:
                    break
            page += 1
            time.sleep(0.5)
    return taxa


def precompute_embeddings(taxa: List[Dict], out_dir: Path, batch_size: int = 64) -> Tuple[np.ndarray, Path]:
    """Compute L2-normalized BioCLIP 2 text embeddings and save as compact FP16 .bin."""
    import open_clip
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading BioCLIP 2 (hf-hub:imageomics/bioclip-2) on {device}...")
    model, _, _ = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2")
    tokenizer = open_clip.get_tokenizer("hf-hub:imageomics/bioclip-2")
    model = model.to(device).eval()

    # BioCLIP 2 taxonomic prompt format: "a photo of {Kingdom Phylum Class Order Family Genus Species}"
    prompts = [f"a photo of {t['lineage']}" for t in taxa]
    all_embs = []

    with torch.no_grad():
        for i in tqdm(range(0, len(prompts), batch_size), desc="Encoding taxa"):
            batch_tokens = tokenizer(prompts[i : i + batch_size]).to(device)
            feats = model.encode_text(batch_tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            all_embs.append(feats.cpu().numpy().astype(np.float16))

    emb_matrix = np.concatenate(all_embs, axis=0)
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / "bioclip2_fungi_fp16.bin"
    manifest_path = out_dir / "taxa_manifest.json"

    emb_matrix.tofile(bin_path)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model": "imageomics/bioclip-2",
                "dtype": "float16",
                "dim": int(emb_matrix.shape[1]),
                "count": int(emb_matrix.shape[0]),
                "taxa": taxa,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"Saved {emb_matrix.shape} FP16 embeddings to {bin_path} ({bin_path.stat().st_size / 1e6:.2f} MB)")
    print(f"Saved manifest to {manifest_path}")
    return emb_matrix, manifest_path


def run_inat_benchmark(out_dir: Path, samples_per_class: int = 3, max_eval_species: int = 20):
    """Evaluate BioCLIP 2 zero-shot Top-1 / Top-5 accuracy on iNaturalist research-grade photos."""
    import open_clip
    import torch
    from PIL import Image

    manifest = json.loads((out_dir / "taxa_manifest.json").read_text(encoding="utf-8"))
    taxa = manifest["taxa"]
    dim = manifest["dim"]
    emb_fp16 = np.fromfile(out_dir / "bioclip2_fungi_fp16.bin", dtype=np.float16).reshape(len(taxa), dim)
    text_embs = torch.from_numpy(emb_fp16.astype(np.float32))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip-2")
    model = model.to(device).eval()
    text_embs = text_embs.to(device)

    top1_hits, top5_hits, total = 0, 0, 0
    for idx, sp in enumerate(tqdm(taxa[:max_eval_species], desc="Benchmarking")):
        resp = requests.get(
            "https://api.inaturalist.org/v1/observations",
            params={"taxon_id": sp["inat_id"], "quality_grade": "research", "photos": "true", "per_page": samples_per_class},
            timeout=20,
        )
        if not resp.ok:
            continue
        for obs in resp.json().get("results", []):
            photos = obs.get("photos", [])
            if not photos:
                continue
            img_url = photos[0]["url"].replace("square", "medium")
            try:
                img_bytes = requests.get(img_url, timeout=15).content
                img = Image.open(BytesIO(img_bytes)).convert("RGB")
                tensor = preprocess(img).unsqueeze(0).to(device)
                with torch.no_grad():
                    img_emb = model.encode_image(tensor)
                    img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
                    logits = (img_emb @ text_embs.T) * 100.0
                    top5 = logits.topk(5, dim=-1).indices[0].cpu().tolist()
                total += 1
                if top5[0] == idx:
                    top1_hits += 1
                if idx in top5:
                    top5_hits += 1
            except Exception:
                continue
        time.sleep(0.4)

    if total > 0:
        print(f"\nBenchmark Complete ({total} research-grade photos): Top-1 = {top1_hits/total:.1%}, Top-5 = {top5_hits/total:.1%}")
    else:
        print("No benchmark photos evaluated.")


def main():
    parser = argparse.ArgumentParser(description="MycoGuard Pro BioCLIP 2 Precomputation & Benchmark")
    parser.add_argument("--max-taxa", type=int, default=2000, help="Max fungal species to fetch from iNaturalist")
    parser.add_argument("--out-dir", type=Path, default=Path("./bioclip2_assets"), help="Output directory")
    parser.add_argument("--benchmark", action="store_true", help="Run Step 9 Top-1/Top-5 benchmark on iNaturalist")
    parser.add_argument("--samples-per-class", type=int, default=3, help="Benchmark images per species")
    args = parser.parse_args()

    if args.benchmark:
        run_inat_benchmark(args.out_dir, samples_per_class=args.samples_per_class)
    else:
        taxa = fetch_inat_fungi(max_taxa=args.max_taxa)
        print(f"Fetched {len(taxa)} filtered macrofungi species.")
        precompute_embeddings(taxa, args.out_dir)


if __name__ == "__main__":
    main()