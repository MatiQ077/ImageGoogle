import csv
import time
from pathlib import Path
import tkinter as tk
from tkinter import filedialog

from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS
from pillow_heif import register_heif_opener
from geopy.geocoders import Nominatim

def choose_folder() -> Path | None:
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    folder = filedialog.askdirectory(title="Select folder with images")
    root.destroy()

    if not folder:
        return None
    return Path(folder)

def get_exif_data(image: Image.Image):
    """
    Return the raw EXIF object from Pillow.
    """
    return image.getexif()

def get_gps_data(exif) -> dict:
    """
    Read GPS data directly from the GPS IFD (tag 34853).
    This is more reliable for HEIC files than using exif_data["GPSInfo"].
    """
    if not exif:
        return {}

    try:
        gps_ifd = exif.get_ifd(34853)  # GPSInfo tag
    except Exception:
        return {}

    if not gps_ifd:
        return {}

    decoded_gps = {}
    for key, value in gps_ifd.items():
        decoded_key = GPSTAGS.get(key, key)
        decoded_gps[decoded_key] = value

    return decoded_gps

def rational_to_float(value):
    try:
        return float(value)
    except Exception:
        pass

    if isinstance(value, tuple) and len(value) == 2:
        num, den = value
        if den == 0:
            return 0.0
        return float(num) / float(den)

    return float(value)

def dms_to_decimal(dms, ref):
    degrees = rational_to_float(dms[0])
    minutes = rational_to_float(dms[1])
    seconds = rational_to_float(dms[2])

    decimal = degrees + minutes / 60.0 + seconds / 3600.0

    if ref in ("S", "W"):
        decimal *= -1.0

    return decimal

def extract_gps_coordinates(image_path: Path) -> dict:
    try:
        with Image.open(image_path) as img:
            exif = get_exif_data(img)

        if not exif:
            return {
                "has_exif": False,
                "has_gps": False,
                "latitude": None,
                "longitude": None,
            }

        gps_data = get_gps_data(exif)
        if not gps_data:
            return {
                "has_exif": True,
                "has_gps": False,
                "latitude": None,
                "longitude": None,
            }

        lat = None
        lon = None

        if "GPSLatitude" in gps_data and "GPSLatitudeRef" in gps_data:
            lat = dms_to_decimal(gps_data["GPSLatitude"], gps_data["GPSLatitudeRef"])

        if "GPSLongitude" in gps_data and "GPSLongitudeRef" in gps_data:
            lon = dms_to_decimal(gps_data["GPSLongitude"], gps_data["GPSLongitudeRef"])

        return {
            "has_exif": True,
            "has_gps": lat is not None and lon is not None,
            "latitude": lat,
            "longitude": lon,
        }

    except Exception as e:
        print(f"[ERROR] Failed to extract GPS from {image_path}: {e}")
        return {
            "has_exif": False,
            "has_gps": False,
            "latitude": None,
            "longitude": None,
        }
    
def reverse_geocode(lat: float | None, lon: float | None, geolocator: Nominatim) -> dict:
    if lat is None or lon is None:
        return {
            "city": None,
            "country": None,
            "display_name": None,
        }

    try:
        location = geolocator.reverse(
            (lat, lon),
            exactly_one=True,
            language="en",
            timeout=10,
        )

        if location is None:
            return {
                "city": None,
                "country": None,
                "display_name": None,
            }

        address = location.raw.get("address", {})

        city = (
            address.get("city")
            or address.get("town")
            or address.get("village")
            or address.get("municipality")
            or address.get("county")
        )

        country = address.get("country")
        display_name = location.address

        return {
            "city": city,
            "country": country,
            "display_name": display_name,
        }

    except Exception as e:
        print(f"[WARNING] Reverse geocoding failed for ({lat}, {lon}): {e}")
        return {
            "city": None,
            "country": None,
            "display_name": None,
        }

def save_gps_metadata_csv(rows: list[dict], output_csv: Path) -> None:
    fieldnames = [
        "original_file",
        "converted_file",
        "has_exif",
        "has_gps",
        "latitude",
        "longitude",
        "city",
        "country",
        "display_name",
    ]

    with open(output_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[SAVED] GPS metadata CSV: {output_csv}")

def convert_heic_to_jpg(
    folder: Path,
    jpeg_quality: int = 92,
    delete_original: bool = False,
) -> tuple[int, list[dict]]:
    converted = 0
    metadata_rows = []
    heic_extensions = {".heic", ".heif", ".HEIC", ".HEIF"}

    geolocator = Nominatim(user_agent="imagegoogle_gps_extractor")

    for file_path in folder.rglob("*"):
        if not file_path.is_file():
            continue
        if file_path.suffix not in heic_extensions:
            continue

        output_path = file_path.with_suffix(".jpg")

        if output_path.exists():
            stem = file_path.stem
            parent = file_path.parent
            counter = 1
            while True:
                candidate = parent / f"{stem}_converted_{counter}.jpg"
                if not candidate.exists():
                    output_path = candidate
                    break
                counter += 1

        gps_info = extract_gps_coordinates(file_path)

        location_info = {
            "city": None,
            "country": None,
            "display_name": None,
        }

        if gps_info["has_gps"]:
            location_info = reverse_geocode(
                gps_info["latitude"],
                gps_info["longitude"],
                geolocator,
            )
            time.sleep(1)

        try:
            with Image.open(file_path) as img:
                rgb_img = img.convert("RGB")
                rgb_img.save(output_path, "JPEG", quality=jpeg_quality, optimize=True)

            metadata_rows.append({
                "original_file": str(file_path.relative_to(folder)),
                "converted_file": str(output_path.relative_to(folder)),
                "has_exif": gps_info["has_exif"],
                "has_gps": gps_info["has_gps"],
                "latitude": gps_info["latitude"],
                "longitude": gps_info["longitude"],
                "city": location_info["city"],
                "country": location_info["country"],
                "display_name": location_info["display_name"],
            })

            print(f"[HEIC -> JPG] {file_path} -> {output_path}")

            if gps_info["has_gps"]:
                print(f"  GPS: lat={gps_info['latitude']}, lon={gps_info['longitude']}")
                print(f"  Location: city={location_info['city']}, country={location_info['country']}")
            else:
                print("  GPS: not found")

            converted += 1

            if delete_original:
                file_path.unlink()
                print(f"  Deleted original: {file_path}")

        except Exception as e:
            print(f"[ERROR] Failed to convert {file_path}: {e}")

    return converted, metadata_rows

def resize_jpegs(
    folder: Path,
    max_width: int = 512,
    max_height: int = 512,
    jpeg_quality: int = 85,
    skip_if_smaller: bool = False,
) -> int:
    resized = 0
    jpeg_extensions = {".jpg", ".jpeg", ".JPG", ".JPEG"}

    for file_path in folder.rglob("*"):
        if not file_path.is_file():
            continue
        if file_path.suffix not in jpeg_extensions:
            continue

        try:
            with Image.open(file_path) as img:
                original_size = img.size

                if skip_if_smaller and original_size[0] <= max_width and original_size[1] <= max_height:
                    print(f"[SKIP] Already small enough: {file_path} ({original_size[0]}x{original_size[1]})")
                    continue

                img = img.convert("RGB")
                img.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
                img.save(file_path, "JPEG", quality=jpeg_quality, optimize=True)

                #print(f"[RESIZED] {file_path} " f"from {original_size[0]}x{original_size[1]} " f"to {img.size[0]}x{img.size[1]}")
                resized += 1

        except Exception as e:
            print(f"[ERROR] Failed to resize {file_path}: {e}")

    return resized

def main():
    register_heif_opener()

    folder = choose_folder()
    if folder is None:
        print("No folder selected. Exiting.")
        return

    print(f"Selected folder: {folder}")
    print("-" * 60)

    converted_count, metadata_rows = convert_heic_to_jpg(
        folder=folder,
        jpeg_quality=92,
        delete_original=True,
    )

    print("-" * 60)

    resized_count = resize_jpegs(
        folder=folder,
        max_width=512,
        max_height=512,
        jpeg_quality=85,
        skip_if_smaller=True,
    )

    print("-" * 60)

    gps_csv_path = folder / "gps_metadata.csv"
    save_gps_metadata_csv(metadata_rows, gps_csv_path)

    print("-" * 60)
    print("Done.")
    print(f"HEIC/HEIF converted: {converted_count}")
    print(f"JPEGs resized:      {resized_count}")
    print(f"GPS rows saved:     {len(metadata_rows)}")

if __name__ == "__main__":
    main()