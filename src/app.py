"""
Flask web interface for ImageGoogle.

Run from the project root:
    python src/app.py

Then open http://localhost:5000 in a browser.
"""
import os
import sys
import pickle
import subprocess
import tempfile
from pathlib import Path

from flask import Flask, render_template, request, send_from_directory, jsonify

# Ensure src/ is on sys.path so sibling modules import correctly
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hybrid_retrieve import hybrid_retrieve, FEATURE_FILES, load_feature_database
from test_rag_query import load_caption_database

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DATASET_FOLDER = PROJECT_ROOT / "dataset"
INDEXES_FOLDER = PROJECT_ROOT / "indexes"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload limit

METRICS = ["euclidean", "chi_square", "hist_intersection"]

# Lazily cached databases — loaded on first request, reused after
_feature_dbs = {}
_index_cache = {}
_metadata_df = None


def get_feature_db(feature_type):
    if feature_type not in _feature_dbs:
        _feature_dbs[feature_type] = load_feature_database(FEATURE_FILES[feature_type])
    return _feature_dbs[feature_type]


def get_nn_index(feature_type):
    if feature_type not in _index_cache:
        index_file = INDEXES_FOLDER / f"{feature_type}_nn_euclidean_brute.pkl"
        if index_file.exists():
            with open(index_file, "rb") as f:
                _index_cache[feature_type] = pickle.load(f)
        else:
            _index_cache[feature_type] = None
    return _index_cache[feature_type]


def get_metadata_df():
    global _metadata_df
    if _metadata_df is None:
        _metadata_df = load_caption_database()
    return _metadata_df


@app.route("/")
def index():
    return render_template("index.html", features=list(FEATURE_FILES), metrics=METRICS,
                           selected_feature="block_hsv_3x3", selected_metric="chi_square")


@app.route("/image/<path:filename>")
def serve_image(filename):
    return send_from_directory(DATASET_FOLDER, filename)


@app.route("/reveal/<path:filename>")
def reveal_in_explorer(filename):
    abs_path = (DATASET_FOLDER / filename).resolve()
    if not abs_path.exists():
        return jsonify({"error": "File not found"}), 404
    subprocess.Popen(["explorer", f"/select,{abs_path}"])
    return jsonify({"ok": True})


@app.route("/search", methods=["POST"])
def search():
    feature = request.form.get("feature", "block_hsv_3x3")
    metric = request.form.get("metric", "chi_square")
    alpha = float(request.form.get("alpha", 0.5))
    top_k = int(request.form.get("top_k", 12))
    query_text = request.form.get("query_text", "").strip()

    uploaded = request.files.get("query_image")
    query_image_path = None
    tmp_path = None

    if uploaded and uploaded.filename:
        suffix = Path(uploaded.filename).suffix or ".jpg"
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp.close()  # Close handle so Windows allows access and later deletion
        uploaded.save(tmp.name)
        tmp_path = tmp.name
        query_image_path = Path(tmp_path)

    # Auto-adjust alpha when only one modality is provided
    if query_image_path is None and not query_text:
        return render_template(
            "index.html",
            features=list(FEATURE_FILES),
            metrics=METRICS,
            error="Please upload an image or enter a text query.",
        )
    if query_image_path is None:
        alpha = 0.0
    elif not query_text:
        alpha = 1.0

    try:
        feature_db = get_feature_db(feature)
        metadata_df = get_metadata_df()
        nn_index_data = get_nn_index(feature) if metric == "euclidean" else None
        results = hybrid_retrieve(
            query_image_path=query_image_path,
            query_text=query_text,
            feature_db=feature_db,
            metadata_df=metadata_df,
            feature_type=feature,
            metric=metric,
            alpha=alpha,
            top_k=top_k,
            nn_index_data=nn_index_data,
        )
        results = [r for r in results if (DATASET_FOLDER / r["filename"]).exists()]
        meta_lookup = (
            metadata_df.set_index("filename")[["city", "country", "caption"]]
            .fillna("")
            .to_dict("index")
        )
        for r in results:
            m = meta_lookup.get(r["filename"], {})
            r["city"]    = str(m.get("city",    "")).strip()
            r["country"] = str(m.get("country", "")).strip()
            r["caption"] = str(m.get("caption", "")).strip()
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

    return render_template(
        "index.html",
        features=list(FEATURE_FILES),
        metrics=METRICS,
        results=results,
        query_text=query_text,
        selected_feature=feature,
        selected_metric=metric,
        alpha=alpha,
        top_k=top_k,
    )


if __name__ == "__main__":
    app.run(debug=True, port=5000)
