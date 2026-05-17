from pathlib import Path
import pickle

import cv2
import numpy as np
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DATASET_FOLDER = PROJECT_ROOT / "dataset"
FEATURES_FOLDER = PROJECT_ROOT / "features"
FEATURES_FOLDER.mkdir(exist_ok=True)

GLOBAL_HSV_FILE = FEATURES_FOLDER / "global_hsv_features.pkl"
BLOCK_HSV_3X3_FILE = FEATURES_FOLDER / "block_hsv_3x3_features.pkl"
LBP_FILE = FEATURES_FOLDER / "lbp_features.pkl"
EDGE_HIST_FILE = FEATURES_FOLDER / "edge_hist_features.pkl"
GLCM_FILE = FEATURES_FOLDER / "glcm_features.pkl"

H_BINS = 12
S_BINS = 6
V_BINS = 6

def extract_global_hsv_histogram(image, h_bins=8, s_bins=4, v_bins=4):
    if image is None:
        raise ValueError("Input image is None.")

    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    hist = cv2.calcHist(
        [hsv_image],
        [0, 1, 2],
        None,
        [h_bins, s_bins, v_bins],
        [0, 180, 0, 256, 0, 256]
    )

    hist = cv2.normalize(hist, hist).flatten()
    return hist

def extract_block_hsv_histogram(image, grid_size=(3, 3), h_bins=8, s_bins=4, v_bins=4):
    if image is None:
        raise ValueError("Input image is None.")

    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    rows, cols = grid_size
    height, width = hsv_image.shape[:2]
    block_features = []

    for row in range(rows):
        for col in range(cols):
            y_start = row * height // rows
            y_end = (row + 1) * height // rows
            x_start = col * width // cols
            x_end = (col + 1) * width // cols

            block = hsv_image[y_start:y_end, x_start:x_end]

            hist = cv2.calcHist(
                [block],
                [0, 1, 2],
                None,
                [h_bins, s_bins, v_bins],
                [0, 180, 0, 256, 0, 256]
            )

            hist = cv2.normalize(hist, hist).flatten()
            block_features.append(hist)

    return np.concatenate(block_features)

def extract_lbp_features(image, radius=1, n_points=8, method="uniform"):
    """
    Compute LBP histogram from grayscale image.

    For radius=1 and n_points=8:
    - uniform LBP usually produces n_points + 2 bins = 10 bins
    """
    if image is None:
        raise ValueError("Input image is None.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    lbp = local_binary_pattern(gray, n_points, radius, method=method)

    if method == "uniform":
        n_bins = n_points + 2
    else:
        n_bins = int(lbp.max() + 1)

    hist, _ = np.histogram(
        lbp.ravel(),
        bins=n_bins,
        range=(0, n_bins)
    )

    hist = hist.astype(np.float32)
    hist /= (hist.sum() + 1e-10)

    return hist

def extract_edge_histogram(image, bins=16):
    """
    Simple edge histogram based on Sobel gradient magnitude.
    """
    if image is None:
        raise ValueError("Input image is None.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

    magnitude = cv2.magnitude(grad_x, grad_y)

    hist, _ = np.histogram(
        magnitude.ravel(),
        bins=bins,
        range=(0, magnitude.max() + 1e-10)
    )

    hist = hist.astype(np.float32)
    hist /= (hist.sum() + 1e-10)

    return hist

def extract_glcm_features(image, distances=[1], angles=[0], levels=256):
    """
    Compute a compact GLCM feature vector:
    contrast, homogeneity, energy, correlation
    """
    if image is None:
        raise ValueError("Input image is None.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    glcm = graycomatrix(
        gray,
        distances=distances,
        angles=angles,
        levels=levels,
        symmetric=True,
        normed=True
    )

    contrast = graycoprops(glcm, "contrast").flatten()
    homogeneity = graycoprops(glcm, "homogeneity").flatten()
    energy = graycoprops(glcm, "energy").flatten()
    correlation = graycoprops(glcm, "correlation").flatten()

    features = np.hstack([contrast, homogeneity, energy, correlation]).astype(np.float32)
    return features

def extract_feature(image, feature_type):
    if feature_type == "global_hsv":
        return extract_global_hsv_histogram(image, H_BINS, S_BINS, V_BINS)

    elif feature_type == "block_hsv_3x3":
        return extract_block_hsv_histogram(image, grid_size=(3, 3), h_bins=H_BINS, s_bins=S_BINS, v_bins=V_BINS)

    elif feature_type == "lbp":
        return extract_lbp_features(image)

    elif feature_type == "edge_hist":
        return extract_edge_histogram(image)

    elif feature_type == "glcm":
        return extract_glcm_features(image)

    else:
        raise ValueError(f"Unsupported feature type: {feature_type}")

def output_file_for_feature(feature_type):
    mapping = {
        "global_hsv": GLOBAL_HSV_FILE,
        "block_hsv_3x3": BLOCK_HSV_3X3_FILE,
        "lbp": LBP_FILE,
        "edge_hist": EDGE_HIST_FILE,
        "glcm": GLCM_FILE,
    }
    return mapping[feature_type]

def build_feature_database(dataset_folder, output_file, feature_type):
    valid_extensions = {".jpg", ".jpeg", ".png"}
    image_files = sorted(
        [f for f in dataset_folder.iterdir() if f.suffix.lower() in valid_extensions]
    )

    if not image_files:
        print(f"No images found in: {dataset_folder}")
        return

    feature_database = []

    print(f"\nBuilding features: {feature_type}")
    print(f"Dataset folder: {dataset_folder}")
    print(f"Found {len(image_files)} images.\n")

    for img_file in image_files:
        image = cv2.imread(str(img_file))

        if image is None:
            print(f"Skipping unreadable file: {img_file.name}")
            continue

        try:
            feature_vector = extract_feature(image, feature_type)

            feature_database.append({
                "filename": img_file.name,
                "path": str(img_file),
                "feature": feature_vector
            })

            print(f"Processed: {img_file.name} | feature length = {len(feature_vector)}")

        except Exception as e:
            print(f"Error processing {img_file.name}: {e}")

    with open(output_file, "wb") as f:
        pickle.dump(feature_database, f)

    print(f"\nSaved {feature_type} features to: {output_file}")
    print(f"Total processed images: {len(feature_database)}")

if __name__ == "__main__":
    feature_types = [
        "global_hsv",
        "block_hsv_3x3",
        "lbp",
        "edge_hist",
        "glcm"
    ]

    for feature_type in feature_types:
        output_file = output_file_for_feature(feature_type)
        build_feature_database(DATASET_FOLDER, output_file, feature_type)
        print("\n" + "=" * 70)