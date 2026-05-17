from pathlib import Path
import argparse
import json
import pickle
from datetime import datetime
import cv2
import numpy as np
import matplotlib.pyplot as plt

from feature_extraction import (
    extract_global_hsv_histogram,
    extract_block_hsv_histogram,
    extract_lbp_features,
    extract_glcm_features,
    extract_edge_histogram,
    H_BINS,
    S_BINS,
    V_BINS
)

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DATASET_FOLDER = PROJECT_ROOT / "dataset"
FEATURES_FOLDER = PROJECT_ROOT / "features"
RESULTS_FOLDER = PROJECT_ROOT / "results"
RESULTS_FOLDER.mkdir(exist_ok=True)

GLOBAL_FEATURES_FILE = FEATURES_FOLDER / "global_hsv_features.pkl"
BLOCK_FEATURES_FILE = FEATURES_FOLDER / "block_hsv_3x3_features.pkl"
LBP_FEATURES = FEATURES_FOLDER / "lbp_features.pkl"
GLCM_FEATURES = FEATURES_FOLDER / "glcm_features.pkl"
EDGE_HIST_FEATURES = FEATURES_FOLDER / "edge_hist_features.pkl"

def euclidean_distance(feature1, feature2):    
    return np.linalg.norm(feature1 - feature2)

def chi_square_distance(feature1, feature2, eps=1e-10):   
    return 0.5 * np.sum(((feature1 - feature2) ** 2) / (feature1 + feature2 + eps))

def histogram_intersection(feature1, feature2):
     return np.sum(np.minimum(feature1, feature2))

def load_feature_database(features_file):
    if not features_file.exists():
        raise FileNotFoundError(
            f"Feature file not found: {features_file}\n"
            f"Run feature_extraction.py first to create it."
        )

    with open(features_file, "rb") as f:
        feature_database = pickle.load(f)

    return feature_database

def extract_query_feature(query_image, feature_type):
    if feature_type == "global":
        return extract_global_hsv_histogram(
            query_image,
            h_bins=H_BINS,
            s_bins=S_BINS,
            v_bins=V_BINS
        )

    elif feature_type == "block_3x3":
        return extract_block_hsv_histogram(
            query_image,
            grid_size=(3, 3),
            h_bins=H_BINS,
            s_bins=S_BINS,
            v_bins=V_BINS
        )
    
    elif feature_type == "lbp":
        return extract_lbp_features(query_image)

    elif feature_type == "edge_hist":
        return extract_edge_histogram(query_image)

    elif feature_type == "glcm":
        return extract_glcm_features(query_image)

    else:
        raise ValueError(f"Unsupported feature type: {feature_type}")

def compute_score(query_feature, db_feature, metric):
    if metric == "euclidean":
        return euclidean_distance(query_feature, db_feature)

    elif metric == "chi_square":
        return chi_square_distance(query_feature, db_feature)

    elif metric == "hist_intersection":
        return histogram_intersection(query_feature, db_feature)

    else:
        raise ValueError(f"Unsupported metric: {metric}")

def metric_display_name(metric):
    names = {
        "euclidean": "Euclidean Distance",
        "chi_square": "Chi-square Distance",
        "hist_intersection": "Histogram Intersection"
    }
    return names.get(metric, metric)

def feature_display_name(feature_type):
    names = {
        "global": "Global HSV Histogram",
        "block_3x3": "3x3 Block HSV Histogram"
    }
    return names.get(feature_type, feature_type)

def retrieve_similar_images(query_image_path, feature_database, feature_type="global", metric="euclidean", top_k=2):
    query_image = cv2.imread(str(query_image_path))

    if query_image is None:
        raise ValueError(f"Could not read query image: {query_image_path}")

    query_feature = extract_query_feature(query_image, feature_type)

    results = []

    for item in feature_database:        
        if Path(item["path"]).resolve() == Path(query_image_path).resolve():
            continue

        db_feature = item["feature"]
        score = compute_score(query_feature, db_feature, metric)

        results.append({
            "filename": item["filename"],
            "path": item["path"],
            "score": score
        })

    # Sorting depends on metric type
    if metric == "hist_intersection":
        results.sort(key=lambda x: x["score"], reverse=True)   # larger is better
    else:
        results.sort(key=lambda x: x["score"])                 # smaller is better

    return results[:top_k]

def show_results(query_image_path, results, feature_type, metric):
    query_bgr = cv2.imread(str(query_image_path))
    if query_bgr is None:
        raise ValueError(f"Could not read query image: {query_image_path}")

    query_rgb = cv2.cvtColor(query_bgr, cv2.COLOR_BGR2RGB)

    num_results = len(results)

    plt.figure(figsize=(4 * (num_results + 1), 5))
   
    plt.subplot(1, num_results + 1, 1)
    plt.imshow(query_rgb)
    plt.title("Query Image")
    plt.axis("off")
   
    for i, result in enumerate(results, start=2):
        img_bgr = cv2.imread(result["path"])
        if img_bgr is None:
            continue

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        plt.subplot(1, num_results + 1, i)
        plt.imshow(img_rgb)
        plt.title(f"{Path(result['path']).name}\nScore: {result['score']:.4f}")
        plt.axis("off")

    plt.suptitle(
        f"{feature_display_name(feature_type)} | {metric_display_name(metric)}",
        fontsize=14
    )
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    FEATURE_FILES = {
        "global":     GLOBAL_FEATURES_FILE,
        "block_3x3":  BLOCK_FEATURES_FILE,
        "lbp":        LBP_FEATURES,
        "edge_hist":  EDGE_HIST_FEATURES,
        "glcm":       GLCM_FEATURES,
    }

    parser = argparse.ArgumentParser(description="Brute-force image retrieval")
    parser.add_argument("--query", required=True, help="Path to query image")
    parser.add_argument("--feature", default="global", choices=list(FEATURE_FILES),
                        help="Feature type (default: global)")
    parser.add_argument("--metric", default="euclidean",
                        choices=["euclidean", "chi_square", "hist_intersection"],
                        help="Distance metric (default: euclidean)")
    parser.add_argument("--top-k", type=int, default=5, dest="top_k")
    parser.add_argument("--save", action="store_true", help="Save results to results/")
    parser.add_argument("--no-display", action="store_true", dest="no_display",
                        help="Skip matplotlib visualization")
    args = parser.parse_args()

    feature_database = load_feature_database(FEATURE_FILES[args.feature])
    query_path = Path(args.query)

    results = retrieve_similar_images(
        query_image_path=query_path,
        feature_database=feature_database,
        feature_type=args.feature,
        metric=args.metric,
        top_k=args.top_k
    )

    print(f"\nFeature: {feature_display_name(args.feature)} | Metric: {metric_display_name(args.metric)}")
    for i, result in enumerate(results, start=1):
        print(f"  {i}. {result['filename']} | score = {result['score']:.4f}")

    if args.save:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_file = RESULTS_FOLDER / f"{query_path.stem}_{args.feature}_{args.metric}_{ts}.json"
        payload = {
            "query": str(query_path),
            "feature_type": args.feature,
            "metric": args.metric,
            "top_k": args.top_k,
            "timestamp": ts,
            "results": [
                {"rank": i + 1, "filename": r["filename"], "path": r["path"], "score": r["score"]}
                for i, r in enumerate(results)
            ],
        }
        out_file.write_text(json.dumps(payload, indent=2))
        print(f"Results saved to {out_file}")

    if not args.no_display:
        show_results(query_path, results, args.feature, args.metric)