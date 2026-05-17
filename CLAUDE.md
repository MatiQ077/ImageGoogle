# CLAUDE.md

Behavioral guidelines to reduce common LLM coding mistakes. Merge with project-specific instructions as needed.

**Tradeoff:** These guidelines bias toward caution over speed. For trivial tasks, use judgment.

## 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

## 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

## 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

## 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

---

**These guidelines are working if:** fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.

## ImageGoogle Project

### What This Project Is
An image retrieval system for personal travel photos (~1,434 images). Given a query image or text, find and rank similar images. Three similarity approaches are implemented: global color histogram, block-based color histogram, and RAG (caption + GPS text search).

### Pipeline (in order)
1. `src/jpg2.py` — HEIC→JPG conversion + GPS extraction → `features/gps_metadata.csv`
2. `src/feature_extraction.py` — Extracts 5 feature types → `features/*.pkl`
3. `src/build_index.py` — Builds NN + K-means indexes → `indexes/*.pkl`
4. `src/generate_captions.py` — BLIP captions + GPS merge → `features/rag_metadata.csv`
5. Retrieval:
   - `src/retrieve.py` — Brute-force visual search (all features, all metrics)
   - `src/query_index.py` — Fast indexed visual search
   - `src/test_rag_query.py` — TF-IDF text search over captions + GPS

### Feature Types (do not rename these — indexes depend on exact strings)
- `global_hsv` — 432-dim global HSV histogram
- `block_hsv_3x3` — 3888-dim spatial block histogram
- `lbp` — 10-dim Local Binary Pattern texture
- `edge_hist` — 16-dim Sobel edge histogram
- `glcm` — 16-dim Gray-Level Co-occurrence Matrix stats

### Distance Metrics Available
- `euclidean` — lower = more similar
- `chi_square` — lower = more similar
- `histogram_intersection` — higher = more similar

### File Naming Conventions
- Feature PKL: `features/<feature_type>_features.pkl`
- NN index: `indexes/<feature_type>_nn_<metric>_<algo>.pkl`
- K-means index: `indexes/<feature_type>_kmeans_<k>.pkl`
- Results: `results/<query_stem>_<timestamp>.json`

### Critical "Do Not" Rules
- **Never re-run `generate_captions.py`** unless captions are actually missing — BLIP inference over 1,434 images is very slow.
- **Never re-run `jpg2.py` reverse geocoding** unless GPS CSV is missing — Nominatim rate-limits heavily.
- **Do not change feature bin counts** (H=12, S=6, V=6) without rebuilding all feature PKLs and indexes.
- **Do not delete or overwrite `features/*.pkl`** — regeneration takes significant time.

### Current Development Priorities (in order)
1. Add CLI (`argparse`) to `retrieve.py` and `query_index.py`
2. Build indexes for all 5 feature types (not just `global_hsv`)
3. Hybrid visual + text search
4. Evaluation framework (precision@k)
5. Optional: Flask web interface