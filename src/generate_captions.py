from pathlib import Path
import pandas as pd
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DATASET_FOLDER = PROJECT_ROOT / "dataset"
FEATURES_FOLDER = PROJECT_ROOT / "features"
FEATURES_FOLDER.mkdir(exist_ok=True)

CAPTIONS_CSV = FEATURES_FOLDER / "image_captions.csv"
GPS_CSV = FEATURES_FOLDER / "gps_metadata.csv"
RAG_METADATA_CSV = FEATURES_FOLDER / "rag_metadata.csv"

def safe_str(value):
    if pd.isna(value):
        return ""
    return str(value).strip()

def build_search_text(row):
    parts = [
        safe_str(row.get("caption")),
        safe_str(row.get("city")),
        safe_str(row.get("country")),        
    ]
    return " ".join(part for part in parts if part)

def generate_captions():
    image_extensions = {".jpg", ".jpeg", ".png"}
    image_files = sorted([f for f in DATASET_FOLDER.iterdir() if f.suffix.lower() in image_extensions])

    if not image_files:
        print(f"No images found in {DATASET_FOLDER}")
        return None

    print("Loading BLIP model...")
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

    rows = []

    for img_file in image_files:
        try:
            image = Image.open(img_file).convert("RGB")

            inputs = processor(images=image, return_tensors="pt")
            out = model.generate(**inputs, max_new_tokens=30)
            caption = processor.decode(out[0], skip_special_tokens=True)

            rows.append({
                "filename": img_file.name,
                "caption": caption
            })

            print(f"Processed: {img_file.name} -> {caption}")

        except Exception as e:
            print(f"Error processing {img_file.name}: {e}")

    df = pd.DataFrame(rows)
    df.to_csv(CAPTIONS_CSV, index=False, encoding="utf-8-sig")
    print(f"\nSaved captions to: {CAPTIONS_CSV}")

    return df

def merge_with_gps_metadata(captions_df):
    if captions_df is None or captions_df.empty:
        print("No captions available to merge.")
        return

    if not GPS_CSV.exists():
        print(f"GPS metadata file not found: {GPS_CSV}")
        print("Skipping merge step.")
        return

    gps_df = pd.read_csv(GPS_CSV, encoding="utf-8-sig")

    required_cols = ["converted_file", "city", "country", "latitude", "longitude", "display_name"]
    missing_cols = [col for col in required_cols if col not in gps_df.columns]
    if missing_cols:
        raise ValueError(f"GPS CSV is missing required columns: {missing_cols}")

    gps_df = gps_df[[
        "converted_file",
        "has_exif",
        "has_gps",
        "latitude",
        "longitude",
        "city",
        "country",
        "display_name"
    ]].copy()

    merged_df = captions_df.merge(
        gps_df,
        how="left",
        left_on="filename",
        right_on="converted_file"
    )

    merged_df["location_tags"] = (
        merged_df["city"].fillna("").astype(str).str.strip() + " " +
        merged_df["country"].fillna("").astype(str).str.strip()
    ).str.strip()

    merged_df["search_text"] = merged_df.apply(build_search_text, axis=1)

    preferred_order = [
        "filename",
        "caption",
        "city",
        "country",
        "latitude",
        "longitude",
        "has_exif",
        "has_gps",
        "display_name",
        "location_tags",
        "search_text",
        "converted_file",
    ]

    remaining_cols = [col for col in merged_df.columns if col not in preferred_order]
    merged_df = merged_df[[col for col in preferred_order if col in merged_df.columns] + remaining_cols]

    merged_df.to_csv(RAG_METADATA_CSV, index=False, encoding="utf-8-sig")
    print(f"Saved merged RAG metadata to: {RAG_METADATA_CSV}")
    print(f"Total merged rows: {len(merged_df)}")

if __name__ == "__main__":
    captions_df = generate_captions()
    merge_with_gps_metadata(captions_df)