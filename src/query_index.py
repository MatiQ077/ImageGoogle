from pathlib import Path
import argparse
import json
import pickle
from datetime import datetime
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors

from feature_extraction import (
    extract_global_hsv_histogram,
    extract_block_hsv_histogram,
    extract_lbp_features,
    extract_edge_histogram,
    extract_glcm_features,
    H_BINS,
    S_BINS,
    V_BINS,
)

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DATASET_FOLDER = PROJECT_ROOT / "dataset"
INDEXES_FOLDER = PROJECT_ROOT / "indexes"
RESULTS_FOLDER = PROJECT_ROOT / "results"
RESULTS_FOLDER.mkdir(exist_ok=True)

def extract_query_feature(query_image, feature_type):
    if feature_type == "global_hsv":
        return extract_global_hsv_histogram(query_image, H_BINS, S_BINS, V_BINS)

    elif feature_type == "block_hsv_3x3":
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

def load_index(index_file):
    if not index_file.exists():
        raise FileNotFoundError(
            f"Index file not found: {index_file}\n"
            f"Run build_index.py first."
        )

    with open(index_file, "rb") as f:
        index_data = pickle.load(f)

    return index_data

def display_results(query_image_path, results, title):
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
        plt.title(f"{Path(result['path']).name}\nDist: {result['distance']:.4f}")
        plt.axis("off")

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.show()

def query_nn_index(query_image_path, index_file, top_k=5):
    index_data = load_index(index_file)

    feature_type = index_data["feature_type"]
    model = index_data["model"]
    paths = index_data["paths"]
    filenames = index_data["filenames"]

    query_image = cv2.imread(str(query_image_path))
    if query_image is None:
        raise ValueError(f"Could not read query image: {query_image_path}")

    query_feature = extract_query_feature(query_image, feature_type).astype(np.float32).reshape(1, -1)

    distances, indices = model.kneighbors(
        query_feature,
        n_neighbors=min(top_k + 1, len(paths))
    )

    query_resolved = Path(query_image_path).resolve()
    results = []

    for dist, idx in zip(distances[0], indices[0]):
        if Path(paths[idx]).resolve() == query_resolved:
            continue

        results.append({
            "filename": filenames[idx],
            "path": paths[idx],
            "distance": float(dist)
        })

        if len(results) == top_k:
            break

    return results, feature_type

def query_kmeans_index(query_image_path, index_file, top_k=5, metric="euclidean", local_algorithm="brute"):
    index_data = load_index(index_file)

    feature_type = index_data["feature_type"]
    kmeans_model = index_data["model"]
    clusters = index_data["clusters"]
    features = index_data["features"]
    paths = index_data["paths"]
    filenames = index_data["filenames"]

    query_image = cv2.imread(str(query_image_path))
    if query_image is None:
        raise ValueError(f"Could not read query image: {query_image_path}")

    query_feature = extract_query_feature(query_image, feature_type).astype(np.float32).reshape(1, -1)

    query_cluster = int(kmeans_model.predict(query_feature)[0])
    cluster_indices = clusters[query_cluster]

    local_features = features[cluster_indices]
    local_paths = [paths[i] for i in cluster_indices]
    local_filenames = [filenames[i] for i in cluster_indices]

    local_model = NearestNeighbors(
        algorithm=local_algorithm,
        metric=metric
    )
    local_model.fit(local_features)

    distances, indices = local_model.kneighbors(
        query_feature,
        n_neighbors=min(top_k + 1, len(local_paths))
    )

    query_resolved = Path(query_image_path).resolve()
    results = []

    for dist, local_idx in zip(distances[0], indices[0]):
        if Path(local_paths[local_idx]).resolve() == query_resolved:
            continue

        results.append({
            "filename": local_filenames[local_idx],
            "path": local_paths[local_idx],
            "distance": float(dist)
        })

        if len(results) == top_k:
            break

    return results, feature_type, query_cluster, len(local_paths)

if __name__ == "__main__":
    VALID_FEATURES = ["global_hsv", "block_hsv_3x3", "lbp", "edge_hist", "glcm"]

    parser = argparse.ArgumentParser(description="Indexed image retrieval")
    parser.add_argument("--query", required=True, help="Path to query image")
    parser.add_argument("--feature", default="global_hsv", choices=VALID_FEATURES,
                        help="Feature type (default: global_hsv)")
    parser.add_argument("--index-type", default="nn", choices=["nn", "kmeans"],
                        dest="index_type", help="Index type (default: nn)")
    parser.add_argument("--top-k", type=int, default=5, dest="top_k")
    parser.add_argument("--save", action="store_true", help="Save results to results/")
    parser.add_argument("--no-display", action="store_true", dest="no_display",
                        help="Skip matplotlib visualization")
    args = parser.parse_args()

    query_path = Path(args.query)

    if args.index_type == "nn":
        index_file = INDEXES_FOLDER / f"{args.feature}_nn_euclidean_brute.pkl"
        results, feature_type = query_nn_index(query_path, index_file, top_k=args.top_k)
        title = f"NN index | {feature_type}"
        print(f"\n=== NN index | feature: {feature_type} ===")
        for i, r in enumerate(results, start=1):
            print(f"  {i}. {r['filename']} | distance = {r['distance']:.4f}")

    else:
        index_file = INDEXES_FOLDER / f"{args.feature}_kmeans_8.pkl"
        results, feature_type, query_cluster, cluster_size = query_kmeans_index(
            query_path, index_file, top_k=args.top_k
        )
        title = f"K-means index | {feature_type} | Cluster {query_cluster}"
        print(f"\n=== K-means index | feature: {feature_type} | cluster {query_cluster}/{cluster_size} ===")
        for i, r in enumerate(results, start=1):
            print(f"  {i}. {r['filename']} | distance = {r['distance']:.4f}")

    if args.save:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_file = RESULTS_FOLDER / f"{query_path.stem}_{args.feature}_{args.index_type}_{ts}.json"
        payload = {
            "query": str(query_path),
            "feature_type": args.feature,
            "index_type": args.index_type,
            "top_k": args.top_k,
            "timestamp": ts,
            "results": [
                {"rank": i + 1, "filename": r["filename"], "path": r["path"], "distance": r["distance"]}
                for i, r in enumerate(results)
            ],
        }
        out_file.write_text(json.dumps(payload, indent=2))
        print(f"Results saved to {out_file}")

    if not args.no_display:
        display_results(query_path, results, title=title)