"""
Evaluation benchmark for all (feature_type, metric) combinations.

Ground truth is auto-generated from GPS city labels in rag_metadata.csv:
images taken in the same city are treated as relevant to each other.
The ground truth JSON is saved to features/ground_truth.json so it can
be inspected and manually corrected if needed.

Usage:
    python src/benchmark.py                      # run full benchmark
    python src/benchmark.py --create-gt          # (re)generate ground truth only
    python src/benchmark.py --feature global     # single feature type
    python src/benchmark.py --k 5,10,20          # custom k values
"""
from pathlib import Path
import argparse
import csv
import json
import random
from collections import defaultdict

import numpy as np

from retrieve import (
    load_feature_database,
    retrieve_similar_images,
    GLOBAL_FEATURES_FILE,
    BLOCK_FEATURES_FILE,
    LBP_FEATURES,
    GLCM_FEATURES,
    EDGE_HIST_FEATURES,
)

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DATASET_FOLDER = PROJECT_ROOT / "dataset"
FEATURES_FOLDER = PROJECT_ROOT / "features"
CAPTIONS_CSV = FEATURES_FOLDER / "rag_metadata.csv"
GROUND_TRUTH_FILE = FEATURES_FOLDER / "ground_truth.json"

FEATURE_FILES = {
    "global":    GLOBAL_FEATURES_FILE,
    "block_3x3": BLOCK_FEATURES_FILE,
    "lbp":       LBP_FEATURES,
    "edge_hist": EDGE_HIST_FEATURES,
    "glcm":      GLCM_FEATURES,
}

METRICS = ["euclidean", "chi_square", "hist_intersection"]


# ---------------------------------------------------------------------------
# Ground truth
# ---------------------------------------------------------------------------

def build_ground_truth(min_city_size=3, max_queries_per_city=3, seed=42):
    """
    Read rag_metadata.csv and group images by city.
    Returns {query_filename: [relevant_filenames]} using city as relevance label.
    Only cities with at least min_city_size images are included.
    """
    if not CAPTIONS_CSV.exists():
        raise FileNotFoundError(
            f"Missing {CAPTIONS_CSV}. Run generate_captions.py first."
        )

    city_to_files = defaultdict(list)
    with open(CAPTIONS_CSV, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            city = row.get("city", "").strip()
            fname = row.get("filename", "").strip()
            if city and fname:
                city_to_files[city].append(fname)

    rng = random.Random(seed)
    ground_truth = {}

    for city, filenames in city_to_files.items():
        if len(filenames) < min_city_size:
            continue
        queries = rng.sample(filenames, min(max_queries_per_city, len(filenames)))
        for query in queries:
            relevant = [f for f in filenames if f != query]
            ground_truth[query] = relevant

    return ground_truth


def load_or_create_ground_truth(force=False, **kwargs):
    if not force and GROUND_TRUTH_FILE.exists():
        with open(GROUND_TRUTH_FILE) as f:
            gt = json.load(f)
        print(f"Loaded ground truth: {len(gt)} queries from {GROUND_TRUTH_FILE}")
        return gt

    print("Building ground truth from city labels ...")
    gt = build_ground_truth(**kwargs)
    GROUND_TRUTH_FILE.write_text(json.dumps(gt, indent=2, ensure_ascii=False))
    print(f"Saved ground truth: {len(gt)} queries → {GROUND_TRUTH_FILE}")
    return gt


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def precision_at_k(retrieved_filenames, relevant_set, k):
    hits = sum(1 for f in retrieved_filenames[:k] if f in relevant_set)
    return hits / k if k > 0 else 0.0


def recall_at_k(retrieved_filenames, relevant_set, k):
    if not relevant_set:
        return 0.0
    hits = sum(1 for f in retrieved_filenames[:k] if f in relevant_set)
    return hits / len(relevant_set)


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------

def run_benchmark(ground_truth, feature_names, k_values):
    """
    Run retrieval for every (feature, metric) pair and return averaged scores.
    Returns {(feature, metric): {"P@k": float, "R@k": float, ...}}
    """
    max_k = max(k_values)
    results = {}

    for feat_name in feature_names:
        print(f"\nLoading '{feat_name}' features ...")
        feature_db = load_feature_database(FEATURE_FILES[feat_name])

        for metric in METRICS:
            p_scores = defaultdict(list)
            r_scores = defaultdict(list)
            skipped = 0

            for query_fname, relevant in ground_truth.items():
                query_path = DATASET_FOLDER / query_fname
                if not query_path.exists():
                    skipped += 1
                    continue

                relevant_set = set(relevant)
                retrieved = retrieve_similar_images(
                    query_image_path=query_path,
                    feature_database=feature_db,
                    feature_type=feat_name,
                    metric=metric,
                    top_k=max_k,
                )
                retrieved_fnames = [r["filename"] for r in retrieved]

                for k in k_values:
                    p_scores[k].append(precision_at_k(retrieved_fnames, relevant_set, k))
                    r_scores[k].append(recall_at_k(retrieved_fnames, relevant_set, k))

            n_queries = len(ground_truth) - skipped
            key = (feat_name, metric)
            results[key] = {}
            for k in k_values:
                results[key][f"P@{k}"] = float(np.mean(p_scores[k])) if p_scores[k] else 0.0
                results[key][f"R@{k}"] = float(np.mean(r_scores[k])) if r_scores[k] else 0.0

            metric_str = "  ".join(
                f"P@{k}={results[key][f'P@{k}']:.3f}  R@{k}={results[key][f'R@{k}']:.3f}"
                for k in k_values
            )
            print(f"  {metric:<22} {metric_str}  ({n_queries} queries)")

    return results


# ---------------------------------------------------------------------------
# Table printer
# ---------------------------------------------------------------------------

def print_table(results, k_values):
    metric_cols = [f"P@{k}" for k in k_values] + [f"R@{k}" for k in k_values]
    col_w = [14, 22] + [9] * len(metric_cols)
    headers = ["Feature", "Metric"] + metric_cols

    sep = "-+-".join("-" * w for w in col_w)
    header_row = " | ".join(h.ljust(w) for h, w in zip(headers, col_w))

    print("\n" + "=" * len(header_row))
    print("BENCHMARK RESULTS")
    print("=" * len(header_row))
    print(header_row)
    print(sep)

    prev_feat = None
    for (feat, metric), scores in results.items():
        if prev_feat and feat != prev_feat:
            print(sep)
        prev_feat = feat
        row = [feat, metric] + [f"{scores[c]:.4f}" for c in metric_cols]
        print(" | ".join(v.ljust(w) for v, w in zip(row, col_w)))

    print("=" * len(header_row))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark all retrieval methods")
    parser.add_argument("--create-gt", action="store_true", dest="create_gt",
                        help="(Re)generate ground_truth.json and exit")
    parser.add_argument("--feature", default="all", choices=["all"] + list(FEATURE_FILES),
                        help="Feature type to benchmark (default: all)")
    parser.add_argument("--k", default="5,10",
                        help="Comma-separated k values (default: 5,10)")
    parser.add_argument("--min-city-size", type=int, default=3, dest="min_city_size",
                        help="Min images per city to include in ground truth (default: 3)")
    parser.add_argument("--max-queries", type=int, default=3, dest="max_queries",
                        help="Max query images sampled per city (default: 3)")
    parser.add_argument("--save", action="store_true",
                        help="Save benchmark results to features/benchmark_results.json")
    args = parser.parse_args()

    k_values = [int(x) for x in args.k.split(",")]

    ground_truth = load_or_create_ground_truth(
        force=args.create_gt,
        min_city_size=args.min_city_size,
        max_queries_per_city=args.max_queries,
    )

    if args.create_gt:
        raise SystemExit(0)

    feature_names = list(FEATURE_FILES) if args.feature == "all" else [args.feature]

    print(f"\nRunning benchmark: {len(feature_names)} feature(s) × {len(METRICS)} metrics"
          f" × {len(ground_truth)} queries  (k={k_values})")

    results = run_benchmark(ground_truth, feature_names, k_values)
    print_table(results, k_values)

    if args.save:
        out = {
            f"{feat}|{metric}": scores
            for (feat, metric), scores in results.items()
        }
        out_file = FEATURES_FOLDER / "benchmark_results.json"
        out_file.write_text(json.dumps(out, indent=2))
        print(f"\nResults saved to {out_file}")
