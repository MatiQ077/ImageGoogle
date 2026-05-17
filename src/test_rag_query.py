from pathlib import Path
import math

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
FEATURES_FOLDER = PROJECT_ROOT / "features"
DATASET_FOLDER = PROJECT_ROOT / "dataset"

CAPTIONS_CSV = FEATURES_FOLDER / "rag_metadata.csv"

def load_caption_database():
    if not CAPTIONS_CSV.exists():
        raise FileNotFoundError(
            f"Missing file: {CAPTIONS_CSV}. Run generate_captions.py first."
        )

    df = pd.read_csv(CAPTIONS_CSV)

    if "filename" not in df.columns or "search_text" not in df.columns:
        raise ValueError("CSV must contain 'filename' and 'caption' columns.")

    return df

def retrieve_images_from_text(query, df, top_k=10):
    texts = df["search_text"].fillna("").tolist()

    vectorizer = TfidfVectorizer(stop_words="english")
    doc_matrix = vectorizer.fit_transform(texts)
    query_vector = vectorizer.transform([query])

    similarities = cosine_similarity(query_vector, doc_matrix).flatten()

    results = df.copy()
    results["score"] = similarities
    results = results.sort_values("score", ascending=False)

    return results.head(top_k)

def generate_answer(query, retrieved_df):
    captions = retrieved_df["search_text"].tolist()
    joined = "; ".join(captions[:5])

    answer = (
        f'The top retrieved images for the query "{query}" mostly match the requested tags '
        f"based on their generated captions. The strongest matches include scenes such as: {joined}."
    )

    return answer

def display_retrieved_images(retrieved_df, dataset_folder, query, cols=5):
    num_images = len(retrieved_df)

    if num_images == 0:
        print("No images to display.")
        return

    rows = math.ceil(num_images / cols)
    plt.figure(figsize=(4 * cols, 4 * rows))

    for i, row in enumerate(retrieved_df.itertuples(index=False), start=1):
        image_path = dataset_folder / row.filename

        plt.subplot(rows, cols, i)

        if image_path.exists():
            img = mpimg.imread(image_path)
            plt.imshow(img)
            plt.title(f"{row.filename}\nScore: {row.score:.4f}", fontsize=9)
        else:
            plt.text(0.5, 0.5, f"Missing:\n{row.filename}", ha="center", va="center")
            plt.title("Image not found", fontsize=9)

        plt.axis("off")

    plt.suptitle(f"Top {num_images} images for query: {query}", fontsize=16)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    df = load_caption_database()

    query = input("Enter text query: ").strip()
    top_k = 10

    results = retrieve_images_from_text(query, df, top_k=top_k)

    print("\nTop retrieved images:")
    for i, row in enumerate(results.itertuples(index=False), start=1):
        print(f"{i}. {row.filename} | score = {row.score:.4f} | caption = {row.search_text}")

    answer = generate_answer(query, results)
    print("\nGenerated answer:")
    print(answer)

    display_retrieved_images(results, DATASET_FOLDER, query)