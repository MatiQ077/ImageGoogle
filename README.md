# ImageGoogle — Personal Travel Photo Retrieval

An image retrieval system for a personal travel photo collection. Given a query image, a text description, or both, it finds and ranks the most visually or semantically similar photos.

## Retrieval Modes

| Mode | Script | How it works |
|------|--------|-------------|
| Visual (brute-force) | `retrieve.py` | Hand-crafted image features compared against all images |
| Visual (indexed) | `query_index.py` | Same features, searched via pre-built NN or K-means index |
| Text / RAG | `test_rag_query.py` | TF-IDF over BLIP captions + GPS location text |
| Hybrid | `hybrid_retrieve.py` | Weighted combination of visual + text scores |

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

> `torch` and `transformers` are only needed for `generate_captions.py`. Skip them if `features/rag_metadata.csv` already exists.

## Pipeline (run once, in order)

```bash
# 1. Convert HEIC photos to JPG and extract GPS metadata
python src/jpg2.py

# 2. Extract image features (HSV histograms, LBP, edge, GLCM)
python src/feature_extraction.py

# 3. Build nearest-neighbor and K-means search indexes
python src/build_index.py

# 4. Generate BLIP captions and merge with GPS data (slow — GPU recommended)
python src/generate_captions.py
```

## Retrieval

All scripts below must be run from inside `src/` or with `src/` on `PYTHONPATH`.

```bash
# Visual brute-force
python retrieve.py --query ../dataset/<image.JPG> --feature global --metric euclidean --top-k 10

# Visual indexed (requires Step 3)
python query_index.py --query ../dataset/<image.JPG> --feature global_hsv --index-type nn --top-k 10

# Text search (requires Step 4)
python test_rag_query.py
# prompts: Enter text query: beach sunset

# Hybrid visual + text
python hybrid_retrieve.py --query-image ../dataset/<image.JPG> --query-text "mountain lake" --alpha 0.5

# Evaluation — Precision@k and Recall@k
python benchmark.py

# Web interface (Flask)
python app.py  # open http://localhost:5000
```

## Features & Metrics

**Features:** `global_hsv` (432-dim), `block_hsv_3x3` (3888-dim), `lbp` (10-dim), `edge_hist` (16-dim), `glcm` (16-dim)

**Metrics:** `euclidean` (lower = better), `chi_square` (lower = better), `hist_intersection` (higher = better)