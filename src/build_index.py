from pathlib import Path
import argparse
import pickle
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
FEATURES_FOLDER = PROJECT_ROOT / "features"
INDEXES_FOLDER = PROJECT_ROOT / "indexes"
INDEXES_FOLDER.mkdir(exist_ok=True)

FEATURE_FILES = {
    "global_hsv": FEATURES_FOLDER / "global_hsv_features.pkl",
    "block_hsv_3x3": FEATURES_FOLDER / "block_hsv_3x3_features.pkl",
    "lbp": FEATURES_FOLDER / "lbp_features.pkl",
    "edge_hist": FEATURES_FOLDER / "edge_hist_features.pkl",
    "glcm": FEATURES_FOLDER / "glcm_features.pkl",
}

def load_feature_database(feature_type):
    if feature_type not in FEATURE_FILES:
        raise ValueError(f"Unsupported feature type: {feature_type}")

    feature_file = FEATURE_FILES[feature_type]

    if not feature_file.exists():
        raise FileNotFoundError(
            f"Missing feature file: {feature_file}\n"
            f"Run feature_extraction.py first."
        )

    with open(feature_file, "rb") as f:
        feature_database = pickle.load(f)

    return feature_database

def feature_database_to_matrix(feature_database):
    features = np.array([item["feature"] for item in feature_database], dtype=np.float32)
    filenames = [item["filename"] for item in feature_database]
    paths = [item["path"] for item in feature_database]
    return features, filenames, paths

def metric_to_sklearn(metric):
    mapping = {
        "euclidean": "euclidean",
        "manhattan": "manhattan",
        "cosine": "cosine",
    }

    if metric not in mapping:
        raise ValueError(
            f"Unsupported metric: {metric}. "
            f"Choose one of {list(mapping.keys())}."
        )

    return mapping[metric]

def build_nn_index(feature_type, metric="euclidean", algorithm="brute"):
    feature_database = load_feature_database(feature_type)
    feature_matrix, filenames, paths = feature_database_to_matrix(feature_database)

    model = NearestNeighbors(
        algorithm=algorithm,
        metric=metric_to_sklearn(metric)
    )
    model.fit(feature_matrix)

    index_data = {
        "index_type": "nearest_neighbors",
        "feature_type": feature_type,
        "metric": metric,
        "algorithm": algorithm,
        "model": model,
        "features": feature_matrix,
        "filenames": filenames,
        "paths": paths,
    }

    output_file = INDEXES_FOLDER / f"{feature_type}_nn_{metric}_{algorithm}.pkl"
    with open(output_file, "wb") as f:
        pickle.dump(index_data, f)

    print(f"Saved NN index to: {output_file}")
    print(f"Indexed {len(feature_matrix)} images.")

def build_kmeans_index(feature_type, n_clusters=8, random_state=42):
    feature_database = load_feature_database(feature_type)
    feature_matrix, filenames, paths = feature_database_to_matrix(feature_database)

    if n_clusters >= len(feature_matrix):
        n_clusters = max(2, len(feature_matrix) // 2)

    model = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=10
    )
    cluster_labels = model.fit_predict(feature_matrix)

    clusters = {}
    for i, cluster_id in enumerate(cluster_labels):
        cluster_id = int(cluster_id)
        if cluster_id not in clusters:
            clusters[cluster_id] = []
        clusters[cluster_id].append(i)

    index_data = {
        "index_type": "kmeans",
        "feature_type": feature_type,
        "n_clusters": n_clusters,
        "model": model,
        "cluster_labels": cluster_labels,
        "clusters": clusters,
        "features": feature_matrix,
        "filenames": filenames,
        "paths": paths,
    }

    output_file = INDEXES_FOLDER / f"{feature_type}_kmeans_{n_clusters}.pkl"
    with open(output_file, "wb") as f:
        pickle.dump(index_data, f)

    print(f"Saved KMeans index to: {output_file}")
    print(f"Indexed {len(feature_matrix)} images into {n_clusters} clusters.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build NN and K-means indexes")
    parser.add_argument("--feature", default="all", choices=["all"] + list(FEATURE_FILES),
                        help="Feature type to index (default: all)")
    parser.add_argument("--index-type", default="all", choices=["all", "nn", "kmeans"],
                        dest="index_type", help="Index type to build (default: all)")
    parser.add_argument("--clusters", type=int, default=8,
                        help="Number of K-means clusters (default: 8)")
    parser.add_argument("--skip-existing", action="store_true", dest="skip_existing",
                        help="Skip if the index file already exists")
    args = parser.parse_args()

    features_to_build = list(FEATURE_FILES) if args.feature == "all" else [args.feature]

    for feature_type in features_to_build:
        if args.index_type in ("all", "nn"):
            nn_file = INDEXES_FOLDER / f"{feature_type}_nn_euclidean_brute.pkl"
            if args.skip_existing and nn_file.exists():
                print(f"[skip] NN index for {feature_type} already exists")
            else:
                print(f"\nBuilding NN index for {feature_type} ...")
                build_nn_index(feature_type, metric="euclidean", algorithm="brute")

        if args.index_type in ("all", "kmeans"):
            km_file = INDEXES_FOLDER / f"{feature_type}_kmeans_{args.clusters}.pkl"
            if args.skip_existing and km_file.exists():
                print(f"[skip] K-means index for {feature_type} already exists")
            else:
                print(f"\nBuilding K-means index for {feature_type} ({args.clusters} clusters) ...")
                build_kmeans_index(feature_type, n_clusters=args.clusters)