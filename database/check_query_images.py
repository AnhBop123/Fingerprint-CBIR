
from pathlib import Path
from PIL import Image

query_dir = Path(r"D:\Fingerprint-CBIR\data\query_samples")

for path in query_dir.iterdir():
    if path.is_file() and path.suffix.lower() in (".tif", ".tiff"):
        try:
            with Image.open(path) as img:
                print(
                    f"{path.name} | "
                    f"Kích thước: {img.size} | "
                    f"Mode: {img.mode} | "
                    f"Đọc được: OK"
                )
        except Exception as e:
            print(f"{path.name} | Lỗi: {e}")
