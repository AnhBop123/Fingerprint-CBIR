
from pathlib import Path
from PIL import Image, ImageEnhance
import numpy as np
import random
import csv

# ==========================================
# 1. CẤU HÌNH THỰC NGHIỆM
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
INPUT_DIR = DATA_DIR / "processed"
OUTPUT_DIR = DATA_DIR / "evaluation"

SAMPLE_SIZE = 100
SEED = 42

random.seed(SEED)
rng = np.random.default_rng(SEED)

TEST_TYPES = [
    "original",
    "rotation",
    "brightness",
    "noise"
]

# ==========================================
# 2. KIỂM TRA DỮ LIỆU ĐẦU VÀO
# ==========================================

if not INPUT_DIR.is_dir():
    raise FileNotFoundError(
        f"Không tìm thấy thư mục: {INPUT_DIR}"
    )

# Chỉ chọn ảnh có trong danh sách đặc trưng
filenames = np.load(
    DATA_DIR / "filenames.npy",
    allow_pickle=False
)

files = sorted([
    INPUT_DIR / str(name)
    for name in filenames
    if (INPUT_DIR / str(name)).is_file()
])

if len(files) < SAMPLE_SIZE:
    raise ValueError("Không đủ ảnh để lấy mẫu.")

selected_files = random.sample(
    files,
    SAMPLE_SIZE
)

print("=" * 60)
print("FINGERPRINT RETRIEVAL EVALUATION")
print("=" * 60)

print("Số ảnh nguồn hợp lệ:", len(files))
print("Số ảnh được chọn:", len(selected_files))
print("Random seed:", SEED)

# ==========================================
# 3. TẠO THƯ MỤC LƯU KẾT QUẢ
# ==========================================

for test_type in TEST_TYPES:
    folder = OUTPUT_DIR / test_type
    folder.mkdir(parents=True, exist_ok=True)

metadata = []

# ==========================================
# 4. HÀM LƯU ẢNH VÀ THÔNG TIN ĐỐI CHIẾU
# ==========================================

def save_test_image(
        image,
        source_name,
        sample_id,
        test_type,
        parameter
):

    query_name = (
        f"eval_{sample_id:03d}_{test_type}.bmp"
    )

    output_path = (
            OUTPUT_DIR / test_type / query_name
    )

    image.save(output_path)

    metadata.append({
        "query_filename": query_name,
        "source_filename": source_name,
        "test_type": test_type,
        "parameter": parameter,
        "query_path": output_path.relative_to(
            BASE_DIR
        ).as_posix()
    })

# ==========================================
# 5. TẠO CÁC BIẾN THỂ ẢNH
# ==========================================

for index, source_path in enumerate(
        selected_files,
        start=1
):

    with Image.open(source_path) as img:
        image = img.convert("L")

    if image.size != (128, 128):
        raise ValueError(
            f"Ảnh không đúng kích thước: {source_path}"
        )

    # --------------------------------------
    # 5.1. Ảnh giữ nguyên nội dung, đổi tên
    # --------------------------------------

    save_test_image(
        image.copy(),
        source_path.name,
        index,
        "original",
        "unchanged"
    )

    # --------------------------------------
    # 5.2. Ảnh xoay nhẹ
    # --------------------------------------

    angle = random.choice([-10, 10])

    rotated_image = image.rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        expand=False,
        fillcolor=255
    )

    save_test_image(
        rotated_image,
        source_path.name,
        index,
        "rotation",
        f"angle={angle}"
    )

    # --------------------------------------
    # 5.3. Thay đổi độ sáng
    # --------------------------------------

    brightness_factor = random.choice([
        0.7,
        1.3
    ])

    brightness_image = ImageEnhance.Brightness(
        image
    ).enhance(brightness_factor)

    save_test_image(
        brightness_image,
        source_path.name,
        index,
        "brightness",
        f"factor={brightness_factor}"
    )

    # --------------------------------------
    # 5.4. Thêm nhiễu Gaussian
    # --------------------------------------

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    noise = rng.normal(
        loc=0,
        scale=10,
        size=image_array.shape
    )

    noisy_array = np.clip(
        image_array + noise,
        0,
        255
    ).astype(np.uint8)

    noisy_image = Image.fromarray(noisy_array)

    save_test_image(
        noisy_image,
        source_path.name,
        index,
        "noise",
        "mean=0;std=10"
    )

    if index % 10 == 0:
        print(
            f"Đã xử lý: {index}/{SAMPLE_SIZE}"
        )

# ==========================================
# 6. LƯU METADATA
# ==========================================

metadata_path = OUTPUT_DIR / "metadata.csv"

with open(
        metadata_path,
        "w",
        newline="",
        encoding="utf-8-sig"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "query_filename",
            "source_filename",
            "test_type",
            "parameter",
            "query_path"
        ]
    )

    writer.writeheader()
    writer.writerows(metadata)

# ==========================================
# 7. KIỂM TRA KẾT QUẢ
# ==========================================

print("\n" + "=" * 60)
print("KẾT QUẢ TẠO DỮ LIỆU KIỂM THỬ")
print("=" * 60)

for test_type in TEST_TYPES:

    records = [
        row for row in metadata
        if row["test_type"] == test_type
    ]

    print(f"{test_type:15s}: {len(records)} ảnh")

print("-" * 60)

print("Tổng số ảnh kiểm thử:", len(metadata))
print("Kích thước ảnh: 128 x 128")
print("Định dạng: BMP")
print("Chế độ ảnh: Grayscale")
print("Metadata:", metadata_path)
print("Thư mục kết quả:", OUTPUT_DIR)

assert len(metadata) == SAMPLE_SIZE * 4

for row in metadata:

    path = BASE_DIR / row["query_path"]

    with Image.open(path) as img:
        assert img.size == (128, 128)
        assert img.mode == "L"

print("Kiểm tra dữ liệu: PASSED")
print("HOÀN THÀNH!")
