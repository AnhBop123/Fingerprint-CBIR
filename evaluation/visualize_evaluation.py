
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image

# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

PROCESSED_DIR = DATA_DIR / "processed"
EVAL_DIR = DATA_DIR / "evaluation"
RESULT_DIR = EVAL_DIR / "results"
FIGURE_DIR = RESULT_DIR / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

# ==================================================
# 2. LOAD EVALUATION RESULTS
# ==================================================

details = pd.read_csv(
    RESULT_DIR / "retrieval_details.csv"
)

failures = pd.read_csv(
    RESULT_DIR / "failure_cases.csv"
)

retrieval_summary = pd.read_csv(
    RESULT_DIR / "retrieval_summary.csv"
)

ablation_summary = pd.read_csv(
    RESULT_DIR / "ablation_summary.csv"
)

scaler_summary = pd.read_csv(
    RESULT_DIR / "scaler_summary.csv"
)

robust_summary = pd.read_csv(
    RESULT_DIR / "robust_scaler_summary.csv"
)

benchmark_summary = pd.read_csv(
    RESULT_DIR / "benchmark_summary.csv"
)

print("=" * 70)
print("FINGERPRINT EVALUATION VISUALIZATION")
print("=" * 70)

# ==================================================
# 3. LOAD IMAGE
# ==================================================

def load_image(path):

    if not path.is_file():
        raise FileNotFoundError(path)

    with Image.open(path) as image:
        return np.array(image.convert("L"))

# ==================================================
# 4. SAVE FIGURE
# ==================================================

def save_figure(fig, filename):

    path = FIGURE_DIR / filename

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print("Saved:", path)

# ==================================================
# 5. SELECT REPRESENTATIVE CASES
# ==================================================

# Select the lowest source cosine
# among failed rotation queries.

rotation_case = failures[
    failures["test_type"] == "rotation"
    ].sort_values(
    "source_cosine"
).iloc[0]

# Select the lowest source cosine
# among failed noise queries.

noise_case = failures[
    failures["test_type"] == "noise"
    ].sort_values(
    "source_cosine"
).iloc[0]

# Select a successful brightness query
# with source image ranked first.

brightness_case = details[
    (details["test_type"] == "brightness")
    &
    (details["rank1"] == 1)
    ].sort_values(
    "source_cosine",
    ascending=False
).iloc[0]

# ==================================================
# 6. VISUALIZE ONE RETRIEVAL CASE
# ==================================================

def visualize_case(row, title, filename):

    source_path = (
            PROCESSED_DIR / row["source_filename"]
    )

    query_path = (
            BASE_DIR / row["query_path"]
    )

    top1_path = (
            PROCESSED_DIR / row["top1_filename"]
    )

    top5_path = (
            PROCESSED_DIR / row["top5_filename"]
    )

    images = [
        load_image(source_path),
        load_image(query_path),
        load_image(top1_path),
        load_image(top5_path)
    ]

    rank = int(row["rank_in_top5"])

    rank_text = (
        f"Rank {rank}"
        if rank > 0
        else "Not in Top 5"
    )

    status = (
        "SUCCESS"
        if rank > 0
        else "FAILURE"
    )

    status_color = (
        "darkgreen"
        if rank > 0
        else "darkred"
    )

    titles = [
        "Source image",
        "Query image",
        "Retrieved Top 1",
        "Retrieved Top 5"
    ]

    descriptions = [
        (
            f"{row['source_filename']}\n"
            f"Cosine: {row['source_cosine']:.6f}"
        ),
        (
            f"{row['query_filename']}\n"
            f"{row['parameter']}"
        ),
        (
            f"{row['top1_filename']}\n"
            f"Cosine: {row['top1_cosine']:.6f}"
        ),
        (
            f"{row['top5_filename']}\n"
            f"Cosine: {row['top5_cosine']:.6f}"
        )
    ]

    fig, axes = plt.subplots(
        1, 4,
        figsize=(16, 5.8)
    )

    fig.suptitle(
        title,
        fontsize=19,
        fontweight="bold",
        y=0.98
    )

    for i, ax in enumerate(axes):

        ax.imshow(
            images[i],
            cmap="gray",
            vmin=0,
            vmax=255
        )

        ax.set_title(
            titles[i],
            fontsize=13,
            fontweight="bold"
        )

        ax.set_xticks([])
        ax.set_yticks([])

        ax.set_xlabel(
            descriptions[i],
            fontsize=9,
            labelpad=12
        )

        for spine in ax.spines.values():
            spine.set_color("#555555")
            spine.set_linewidth(1.2)

    fig.text(
        0.5,
        0.08,
        (
            f"Source image position: {rank_text}"
            f"   |   Retrieval status: {status}"
        ),
        ha="center",
        fontsize=13,
        color=status_color,
        fontweight="bold"
    )

    fig.subplots_adjust(
        left=0.03,
        right=0.97,
        top=0.84,
        bottom=0.25,
        wspace=0.25
    )

    save_figure(fig, filename)

    print("\nCASE:", title)
    print("Query:", row["query_filename"])
    print("Source:", row["source_filename"])
    print("Parameter:", row["parameter"])
    print("Source cosine:", row["source_cosine"])
    print("Top 1:", row["top1_filename"])
    print("Top 1 cosine:", row["top1_cosine"])
    print("Top 5:", row["top5_filename"])
    print("Source position:", rank_text)
    print("Status:", status)

# ==================================================
# 7. GENERATE CASE STUDY FIGURES
# ==================================================

visualize_case(
    rotation_case,
    "Case 1 - Rotation retrieval failure",
    "01_rotation_failure.png"
)

visualize_case(
    noise_case,
    "Case 2 - Gaussian noise retrieval failure",
    "02_noise_failure.png"
)

visualize_case(
    brightness_case,
    "Case 3 - Brightness retrieval success",
    "03_brightness_success.png"
)

# ==================================================
# 8. RETRIEVAL PERFORMANCE CHART
# ==================================================

df = retrieval_summary[
    retrieval_summary["test_type"] != "ALL"
    ]

x = np.arange(len(df))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))

bars1 = ax.bar(
    x - width / 2,
    df["rank1_percent"],
    width,
    label="Rank-1",
    color="#2563eb"
)

bars2 = ax.bar(
    x + width / 2,
    df["hit5_percent"],
    width,
    label="Hit@5",
    color="#16a34a"
)

ax.bar_label(bars1, fmt="%.1f%%", padding=3)
ax.bar_label(bars2, fmt="%.1f%%", padding=3)

ax.set_xticks(x)
ax.set_xticklabels(df["test_type"])
ax.set_ylim(0, 115)

ax.set_ylabel("Retrieval rate (%)")
ax.set_title(
    "Retrieval performance by transformation",
    fontweight="bold"
)

ax.legend()
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

save_figure(
    fig,
    "04_retrieval_performance.png"
)

# ==================================================
# 9. FEATURE ABLATION CHART
# ==================================================

df = ablation_summary.copy()

fig, ax = plt.subplots(figsize=(12, 6))

x = np.arange(len(df))

bars1 = ax.bar(
    x - width / 2,
    df["rank1_percent"],
    width,
    label="Rank-1",
    color="#2563eb"
)

bars2 = ax.bar(
    x + width / 2,
    df["hit5_percent"],
    width,
    label="Hit@5",
    color="#16a34a"
)

ax.bar_label(bars1, fmt="%.2f", padding=3)
ax.bar_label(bars2, fmt="%.2f", padding=3)

ax.set_xticks(x)
ax.set_xticklabels(
    df["method"],
    rotation=20,
    ha="right"
)

ax.set_ylim(0, 65)
ax.set_ylabel("Retrieval rate (%)")

ax.set_title(
    "Feature ablation study",
    fontweight="bold"
)

ax.legend()
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

save_figure(
    fig,
    "05_feature_ablation.png"
)

# ==================================================
# 10. STANDARD SCALER COMPARISON
# ==================================================

test_types = [
    "original",
    "rotation",
    "brightness",
    "noise"
]

without_scaler = scaler_summary[
    scaler_summary["method"]
    == "Without StandardScaler"
    ].set_index("test_type")

with_scaler = scaler_summary[
    scaler_summary["method"]
    == "With StandardScaler"
    ].set_index("test_type")

improved_scaler = robust_summary[
    np.isclose(
        robust_summary["epsilon"],
        0.05
    )
].set_index("test_type")

fig, ax = plt.subplots(figsize=(11, 6))

x = np.arange(len(test_types))
width = 0.25

bars1 = ax.bar(
    x - width,
    without_scaler.loc[
        test_types, "hit5_percent"
    ],
    width,
    label="Without StandardScaler",
    color="#94a3b8"
)

bars2 = ax.bar(
    x,
    with_scaler.loc[
        test_types, "hit5_percent"
    ],
    width,
    label="StandardScaler",
    color="#2563eb"
)

bars3 = ax.bar(
    x + width,
    improved_scaler.loc[
        test_types, "hit5_percent"
    ],
    width,
    label="Scale floor = 0.05",
    color="#16a34a"
)

for bars in [bars1, bars2, bars3]:
    ax.bar_label(
        bars,
        fmt="%.0f",
        padding=3
    )

ax.set_xticks(x)
ax.set_xticklabels(test_types)

ax.set_ylim(0, 125)
ax.set_ylabel("Hit@5 (%)")

ax.set_title(
    "Comparison of normalization methods",
    fontweight="bold"
)

ax.legend(
    loc="upper center",
    ncol=3,
    fontsize=9
)

ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

save_figure(
    fig,
    "06_scaler_comparison.png"
)

# ==================================================
# 11. SCALE FLOOR EXPERIMENT
# ==================================================

df = robust_summary[
    robust_summary["test_type"] == "ALL"
    ].sort_values("epsilon")

x = np.arange(len(df))

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(
    x,
    df["rank1_percent"],
    marker="o",
    linewidth=2,
    label="Rank-1"
)

ax.plot(
    x,
    df["hit5_percent"],
    marker="s",
    linewidth=2,
    label="Hit@5"
)

ax.plot(
    x,
    df["mrr_at5"] * 100,
    marker="^",
    linewidth=2,
    label="MRR@5 x 100"
)

ax.set_xticks(x)
ax.set_xticklabels(
    [f"{v:g}" for v in df["epsilon"]]
)

ax.set_xlabel("Scale floor (epsilon)")
ax.set_ylabel("Metric value (0-100)")
ax.set_ylim(0, 100)

ax.set_title(
    "Effect of the HOG scale floor",
    fontweight="bold"
)

ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()

save_figure(
    fig,
    "07_scale_floor_experiment.png"
)

# ==================================================
# 12. QUERY NORM ANALYSIS
# ==================================================

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.bar(
    x,
    df["mean_query_norm"],
    color="#2563eb"
)

ax.set_yscale("log")

ax.bar_label(
    bars,
    labels=[
        f"{v:.2f}"
        for v in df["mean_query_norm"]
    ],
    padding=5
)

ax.set_xticks(x)
ax.set_xticklabels(
    [f"{v:g}" for v in df["epsilon"]]
)

ax.set_xlabel("Scale floor (epsilon)")
ax.set_ylabel("Mean query L2 norm (log scale)")

ax.set_title(
    "Query vector norm after normalization",
    fontweight="bold"
)

ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

save_figure(
    fig,
    "08_query_norm_analysis.png"
)

# ==================================================
# 13. PERFORMANCE BOTTLENECK CHART
# ==================================================

timings = benchmark_summary.set_index("stage")

total = timings.loc[
    "total", "mean_seconds"
]

fetch = timings.loc[
    "mysql_fetchall", "mean_seconds"
]

decode = timings.loc[
    "json_decode_and_build", "mean_seconds"
]

conversion = timings.loc[
    "numpy_conversion", "mean_seconds"
]

other = total - fetch - decode - conversion

labels = [
    "MySQL fetchall",
    "JSON decoding",
    "NumPy conversion",
    "Other stages"
]

values = [
    fetch,
    decode,
    conversion,
    other
]

fig, ax = plt.subplots(figsize=(10, 6))

ax.pie(
    values,
    colors=[
        "#2563eb",
        "#ea580c",
        "#16a34a",
        "#94a3b8"
    ],
    startangle=90,
    wedgeprops={
        "width": 0.38,
        "edgecolor": "white"
    }
)

ax.text(
    0, 0.08,
    f"{total:.2f} s",
    ha="center",
    fontsize=23,
    fontweight="bold"
)

ax.text(
    0, -0.13,
    "Mean query time",
    ha="center",
    fontsize=11
)

legend_labels = [
    f"{label}: {value:.3f} s "
    f"({value / total * 100:.2f}%)"
    for label, value in zip(labels, values)
]

ax.legend(
    legend_labels,
    loc="lower center",
    bbox_to_anchor=(0.5, -0.20),
    fontsize=11
)

ax.set_title(
    "Retrieval performance bottlenecks",
    fontsize=16,
    fontweight="bold"
)

fig.tight_layout()

save_figure(
    fig,
    "09_performance_bottlenecks.png"
)

# ==================================================
# 14. COMPLETE
# ==================================================

print("\n" + "=" * 70)
print("VISUALIZATION COMPLETED")
print("=" * 70)

print("Total figures: 9")
print("Resolution: 300 DPI")
print("Output directory:", FIGURE_DIR)
