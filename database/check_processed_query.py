
from pathlib import Path
from PIL import Image

folder = Path(r"D:\Fingerprint-CBIR\data\query_processed")

for path in folder.iterdir():
    if path.suffix.lower() != ".bmp":
        continue

    with Image.open(path) as image:
        print(
            f"{path.name} | "
            f"Size: {image.size} | "
            f"Mode: {image.mode}"
        )
