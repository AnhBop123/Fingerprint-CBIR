
from pathlib import Path
from collections import Counter
from PIL import Image

# Thư mục ảnh vân tay gốc
root = Path(r"D:\Fingerprint-CBIR\data\raw\SOCOFing\Real")

if not root.exists():
    print("Không tìm thấy thư mục:", root.resolve())
else:
    files = [p for p in root.rglob("*") if p.is_file()]

    formats = Counter()
    sizes = Counter()
    modes = Counter()
    errors = []

    for path in files:
        try:
            with Image.open(path) as img:
                formats[img.format] += 1
                sizes[img.size] += 1
                modes[img.mode] += 1
        except Exception:
            errors.append(str(path))

    print("TỔNG SỐ FILE:", len(files))
    print("SỐ ẢNH ĐỌC ĐƯỢC:", sum(formats.values()))
    print("\nTHỐNG KÊ ĐỊNH DẠNG:")
    for fmt, count in formats.most_common():
        print(f"{fmt}: {count} ảnh")

    print("\nTHỐNG KÊ KÍCH THƯỚC (rộng, cao):")
    for size, count in sizes.most_common():
        print(f"{size}: {count} ảnh")

    print("\nTHỐNG KÊ CHẾ ĐỘ MÀU:")
    for mode, count in modes.most_common():
        print(f"{mode}: {count} ảnh")

    print("\nSỐ ẢNH KHÔNG ĐỌC ĐƯỢC:", len(errors))
