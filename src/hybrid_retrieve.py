from pathlib import Path
import argparse
import json
import pickle
from datetime import datetime

import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from feature_extraction import (
    extract_global_hsv_histogram,
    extract_block_hsv_histogram,
    extract_lbp_features,
    extract_edge_histogram,
    extract_glcm_features,
    H_BINS, S_BINS, V_BINS,
)
from retrieve import load_feature_database, compute_score
from test_rag_query import load_caption_database

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
FEATURES_FOLDER = PROJECT_ROOT / "features"
INDEXES_FOLDER = PROJECT_ROOT / "indexes"
RESULTS_FOLDER = PROJECT_ROOT / "results"
RESULTS_FOLDER.mkdir(exist_ok=True)

FEATURE_FILES = {
    "global_hsv":    FEATURES_FOLDER / "global_hsv_features.pkl",
    "block_hsv_3x3": FEATURES_FOLDER / "block_hsv_3x3_features.pkl",
    "lbp":           FEATURES_FOLDER / "lbp_features.pkl",
    "edge_hist":     FEATURES_FOLDER / "edge_hist_features.pkl",
    "glcm":          FEATURES_FOLDER / "glcm_features.pkl",
}


def load_nn_index(feature_type):
    index_file = INDEXES_FOLDER / f"{feature_type}_nn_euclidean_brute.pkl"
    if not index_file.exists():
        return None
    with open(index_file, "rb") as f:
        return pickle.load(f)


def _extract_query_feature(query_image, feature_type):
    if feature_type == "global_hsv":
        return extract_global_hsv_histogram(query_image, H_BINS, S_BINS, V_BINS)
    elif feature_type == "block_hsv_3x3":
        return extract_block_hsv_histogram(
            query_image, grid_size=(3, 3), h_bins=H_BINS, s_bins=S_BINS, v_bins=V_BINS
        )
    elif feature_type == "lbp":
        return extract_lbp_features(query_image)
    elif feature_type == "edge_hist":
        return extract_edge_histogram(query_image)
    elif feature_type == "glcm":
        return extract_glcm_features(query_image)
    else:
        raise ValueError(f"Unsupported feature type: {feature_type}")


def _normalize(scores, invert=False):
    """Min-max normalize {filename: float} to [0, 1]. invert=True converts distance to similarity."""
    vals = np.array(list(scores.values()), dtype=float)
    lo, hi = vals.min(), vals.max()
    denom = hi - lo if hi > lo else 1.0
    if invert:
        return {k: 1.0 - (v - lo) / denom for k, v in scores.items()}
    return {k: (v - lo) / denom for k, v in scores.items()}


def compute_visual_scores(query_image_path, feature_db, feature_type, metric):
    """Return {filename: raw_score} for every DB image, excluding the query itself."""
    query_img = cv2.imread(str(query_image_path))
    if query_img is None:
        raise ValueError(f"Could not read query image: {query_image_path}")

    query_feature = _extract_query_feature(query_img, feature_type)
    query_resolved = Path(query_image_path).resolve()

    scores = {}
    for item in feature_db:
        if Path(item["path"]).resolve() == query_resolved:
            continue
        scores[item["filename"]] = compute_score(query_feature, item["feature"], metric)

    return scores


def compute_visual_scores_indexed(query_image_path, index_data, feature_type):
    """Use pre-built NN index to get euclidean distances for all DB images."""
    query_img = cv2.imread(str(query_image_path))
    if query_img is None:
        raise ValueError(f"Could not read query image: {query_image_path}")
    query_feature = _extract_query_feature(query_img, feature_type).astype(np.float32).reshape(1, -1)
    query_resolved = Path(query_image_path).resolve()

    model = index_data["model"]
    filenames = index_data["filenames"]
    paths = index_data["paths"]

    distances, indices = model.kneighbors(query_feature, n_neighbors=len(filenames))
    scores = {}
    for dist, idx in zip(distances[0], indices[0]):
        if Path(paths[idx]).resolve() == query_resolved:
            continue
        scores[filenames[idx]] = float(dist)
    return scores


def compute_text_scores(query_text, metadata_df):
    """Return {filename: cosine_similarity} in [0, 1] for every row in metadata_df."""
    texts = metadata_df["search_text"].fillna("").tolist()
    vectorizer = TfidfVectorizer(stop_words="english")
    doc_matrix = vectorizer.fit_transform(texts)
    query_vec = vectorizer.transform([query_text])
    sims = cosine_similarity(query_vec, doc_matrix).flatten()
    return dict(zip(metadata_df["filename"].tolist(), sims.tolist()))


def hybrid_retrieve(query_image_path, query_text, feature_db, metadata_df,
                    feature_type="global_hsv", metric="euclidean", alpha=0.5, top_k=10,
                    nn_index_data=None):
    """
    Rank images by:  alpha * visual_similarity + (1 - alpha) * text_similarity
    Both scores are normalized to [0, 1] before combining.
    alpha=1.0 → pure visual,  alpha=0.0 → pure text.
    When nn_index_data is provided and metric is euclidean, uses the pre-built NN index.
    """
    path_map = {item["filename"]: item["path"] for item in feature_db}

    if query_image_path is not None:
        if nn_index_data is not None and metric == "euclidean":
            raw_visual = compute_visual_scores_indexed(query_image_path, nn_index_data, feature_type)
        else:
            raw_visual = compute_visual_scores(query_image_path, feature_db, feature_type, metric)
        lower_is_better = (metric != "hist_intersection")
        visual_sim = _normalize(raw_visual, invert=lower_is_better)
    else:
        visual_sim = {}

    if query_text:
        text_sim = compute_text_scores(query_text, metadata_df)
    else:
        text_sim = {}

    all_filenames = set(visual_sim) | set(text_sim)

    results = []
    for fname in all_filenames:
        v = visual_sim.get(fname, 0.0)
        t = text_sim.get(fname, 0.0)
        results.append({
            "filename": fname,
            "path": path_map.get(fname, ""),
            "visual_sim": round(v, 4),
            "text_sim": round(t, 4),
            "combined_score": round(alpha * v + (1 - alpha) * t, 4),
        })

    results.sort(key=lambda x: x["combined_score"], reverse=True)
    return results[:top_k]


def display_results(query_image_path, results, title="Hybrid Retrieval"):
    n = len(results)
    total = n + (1 if query_image_path else 0)
    plt.figure(figsize=(4 * total, 5))

    offset = 0
    if query_image_path:
        query_bgr = cv2.imread(str(query_image_path))
        query_rgb = cv2.cvtColor(query_bgr, cv2.COLOR_BGR2RGB)
        plt.subplot(1, total, 1)
        plt.imshow(query_rgb)
        plt.title("Query")
        plt.axis("off")
        offset = 1

    for i, r in enumerate(results, start=1):
        img_bgr = cv2.imread(r["path"])
        if img_bgr is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        plt.subplot(1, total, i + offset)
        plt.imshow(img_rgb)
        plt.title(
            f"{r['filename']}\ncombined={r['combined_score']:.3f}\n"
            f"vis={r['visual_sim']:.3f}  txt={r['text_sim']:.3f}",
            fontsize=7
        )
        plt.axis("off")

    plt.suptitle(title, fontsize=13)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Hybrid image+text retrieval. Provide --query-image, --query-text, or both."
    )
    parser.add_argument("--query-image", dest="query_image", default=None,
                        help="Path to query image")
    parser.add_argument("--query-text", dest="query_text", default=None,
                        help="Text query string (caption/location keywords)")
    parser.add_argument("--feature", default="global_hsv", choices=list(FEATURE_FILES),
                        help="Feature type for visual search (default: global_hsv)")
    parser.add_argument("--metric", default="euclidean",
                        choices=["euclidean", "chi_square", "hist_intersection"],
                        help="Distance metric (default: euclidean)")
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="Visual weight: 0=text-only, 1=visual-only (default: 0.5)")
    parser.add_argument("--top-k", type=int, default=10, dest="top_k")
    parser.add_argument("--save", action="store_true", help="Save results to results/")
    parser.add_argument("--no-display", action="store_true", dest="no_display",
                        help="Skip matplotlib visualization")
    args = parser.parse_args()

    if args.query_image is None and args.query_text is None:
        parser.error("Provide at least one of --query-image or --query-text.")

    # Auto-adjust alpha when only one modality is provided
    if args.query_image is None:
        alpha = 0.0
    elif args.query_text is None:
        alpha = 1.0
    else:
        alpha = args.alpha

    feature_db = load_feature_database(FEATURE_FILES[args.feature])
    metadata_df = load_caption_database()

    results = hybrid_retrieve(
        query_image_path=Path(args.query_image) if args.query_image else None,
        query_text=args.query_text or "",
        feature_db=feature_db,
        metadata_df=metadata_df,
        feature_type=args.feature,
        metric=args.metric,
        alpha=alpha,
        top_k=args.top_k,
    )

    print(f"\nHybrid search | alpha={alpha} | feature={args.feature} | metric={args.metric}")
    for i, r in enumerate(results, start=1):
        print(
            f"  {i}. {r['filename']}"
            f"  combined={r['combined_score']:.4f}"
            f"  visual={r['visual_sim']:.4f}"
            f"  text={r['text_sim']:.4f}"
        )

    if args.save:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        stem = Path(args.query_image).stem if args.query_image else "textonly"
        out_file = RESULTS_FOLDER / f"{stem}_hybrid_{args.feature}_{ts}.json"
        payload = {
            "query_image": args.query_image,
            "query_text": args.query_text,
            "feature_type": args.feature,
            "metric": args.metric,
            "alpha": alpha,
            "top_k": args.top_k,
            "timestamp": ts,
            "results": results,
        }
        out_file.write_text(json.dumps(payload, indent=2))
        print(f"Results saved to {out_file}")

    if not args.no_display:
        title = f"Hybrid | alpha={alpha} | {args.feature} | {args.metric}"
        if args.query_text:
            title += f' | "{args.query_text}"'
        display_results(
            Path(args.query_image) if args.query_image else None,
            results,
            title=title,
        )
