"""
ClearDoc - Experiment 06
Image Quality Assessment

Objectives:
    1. Validate manually implemented quality metrics.
    2. Compare manual metrics against scikit-image.
    3. Investigate different degradation levels.
    4. Analyze relationships between quality metrics.
    5. Generate statistical and visual results.

Dataset:
    Development clean images only.
"""

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from skimage.metrics import (
    mean_squared_error,
    peak_signal_noise_ratio,
    structural_similarity
)

from skimage.measure import shannon_entropy

from src.image_io import (
    load_image,
    to_grayscale
)

from src.degradation import (
    add_gaussian_noise,
    add_salt_pepper_noise,
    add_gaussian_blur
)

from src.metrics import (
    calculate_mse,
    calculate_rmse,
    calculate_mae,
    calculate_psnr,
    calculate_ssim,
    calculate_entropy,
    calculate_brightness,
    calculate_rms_contrast,
    calculate_edge_preservation,
    calculate_gradient_magnitude,
    calculate_improvement,
    evaluate_all_metrics
)


# ============================================================
# 1. Project Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "development"
    / "clean"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "metrics"
)

FIGURES_DIR = OUTPUT_DIR / "figures"

COMPARISONS_DIR = OUTPUT_DIR / "comparisons"


# ============================================================
# 2. Experiment Configuration
# ============================================================

RANDOM_SEED = 42

TOLERANCE = 1e-8

BLUR_KERNEL_SIZE = 19

SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff"
}

GAUSSIAN_NOISE_LEVELS = [
    5,
    10,
    20,
    30,
    40
]

SALT_PEPPER_LEVELS = [
    0.01,
    0.03,
    0.05,
    0.10,
    0.20
]

GAUSSIAN_BLUR_LEVELS = [
    0.5,
    1.0,
    1.5,
    2.0,
    3.0
]

DEGRADATION_LEVELS = {
    "gaussian_noise": GAUSSIAN_NOISE_LEVELS,
    "salt_pepper": SALT_PEPPER_LEVELS,
    "gaussian_blur": GAUSSIAN_BLUR_LEVELS
}

METRIC_COLUMNS = [
    "MSE",
    "RMSE",
    "MAE",
    "PSNR_dB",
    "SSIM",
    "edge_preservation",
    "entropy",
    "rms_contrast",
    "brightness"
]

METRIC_LABELS = {
    "MSE": "Mean Squared Error",
    "RMSE": "Root Mean Squared Error",
    "MAE": "Mean Absolute Error",
    "PSNR_dB": "PSNR (dB)",
    "SSIM": "Structural Similarity",
    "edge_preservation": "Edge Preservation",
    "entropy": "Entropy (bits)",
    "rms_contrast": "RMS Contrast",
    "brightness": "Mean Brightness"
}

DEGRADATION_LABELS = {
    "gaussian_noise": "Gaussian Noise",
    "salt_pepper": "Salt and Pepper Noise",
    "gaussian_blur": "Gaussian Blur"
}

PARAMETER_LABELS = {
    "gaussian_noise": "Noise Standard Deviation",
    "salt_pepper": "Noise Density (%)",
    "gaussian_blur": "Blur Sigma"
}

COLORS = {
    "gaussian_noise": "#2563EB",
    "salt_pepper": "#DC2626",
    "gaussian_blur": "#059669"
}


# ============================================================
# 3. Create Output Directories
# ============================================================

def create_directories():

    for directory in [
        OUTPUT_DIR,
        FIGURES_DIR,
        COMPARISONS_DIR
    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )


# ============================================================
# 4. Load Dataset
# ============================================================

def get_image_paths():

    if not INPUT_DIR.exists():

        raise FileNotFoundError(
            f"Input directory not found: {INPUT_DIR}"
        )

    image_paths = sorted(
        path
        for path in INPUT_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not image_paths:

        raise ValueError(
            "No supported images were found."
        )

    return image_paths


# ============================================================
# 5. Validation Tests
# ============================================================

def test_metrics():

    print("\n" + "=" * 65)
    print("IMAGE QUALITY METRICS VALIDATION")
    print("=" * 65)

    passed_tests = []

    def check(condition, name):

        if not condition:

            raise AssertionError(
                f"FAILED: {name}"
            )

        passed_tests.append(name)

        print(
            f"Test {len(passed_tests)} "
            f"- {name}: PASSED"
        )

    def check_exception(
        function,
        exception_type,
        name
    ):

        try:

            function()

        except exception_type:

            check(True, name)

        else:

            raise AssertionError(
                f"FAILED: {name}"
            )

    black = np.zeros(
        (64, 64),
        dtype=np.uint8
    )

    white = np.full(
        (64, 64),
        255,
        dtype=np.uint8
    )

    gray = np.full(
        (64, 64),
        128,
        dtype=np.uint8
    )

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    random_image = rng.integers(
        0,
        256,
        size=(64, 64),
        dtype=np.uint8
    )

    noisy_image = add_gaussian_noise(
        random_image,
        sigma=20,
        seed=RANDOM_SEED
    )

    # Test 1
    check(
        calculate_mse(black, black) == 0,
        "Identical images MSE"
    )

    # Test 2
    check(
        calculate_mse(black, white) == 65025,
        "Maximum possible MSE"
    )

    # Test 3
    check(
        calculate_rmse(black, white) == 255,
        "Maximum possible RMSE"
    )

    # Test 4
    check(
        calculate_mae(black, white) == 255,
        "Maximum possible MAE"
    )

    # Test 5
    check(
        np.isinf(calculate_psnr(0)),
        "Infinite PSNR for identical images"
    )

    # Test 6
    check(
        np.isclose(
            calculate_psnr(65025),
            0.0
        ),
        "Zero PSNR for maximum error"
    )

    # Test 7
    check(
        np.isclose(
            calculate_ssim(
                random_image,
                random_image
            ),
            1.0
        ),
        "Identical images SSIM"
    )

    # Test 8
    check(
        np.isclose(
            calculate_entropy(gray),
            0.0
        ),
        "Constant image entropy"
    )

    # Test 9
    check(
        calculate_brightness(gray) == 128,
        "Constant image brightness"
    )

    # Test 10
    check(
        calculate_rms_contrast(gray) == 0,
        "Constant image RMS contrast"
    )

    # Test 11
    check(
        np.isclose(
            calculate_edge_preservation(
                random_image,
                random_image
            ),
            1.0
        ),
        "Identical image edge preservation"
    )

    # Test 12
    check(
        np.allclose(
            calculate_gradient_magnitude(gray),
            0.0
        ),
        "Constant image gradient"
    )

    # Test 13
    manual_mse = calculate_mse(
        random_image,
        noisy_image
    )

    library_mse = mean_squared_error(
        random_image,
        noisy_image
    )

    check(
        np.isclose(
            manual_mse,
            library_mse,
            atol=TOLERANCE,
            rtol=0
        ),
        "Manual MSE versus scikit-image"
    )

    # Test 14
    manual_psnr = calculate_psnr(
        manual_mse
    )

    library_psnr = peak_signal_noise_ratio(
        random_image,
        noisy_image,
        data_range=255
    )

    check(
        np.isclose(
            manual_psnr,
            library_psnr,
            atol=TOLERANCE,
            rtol=0
        ),
        "Manual PSNR versus scikit-image"
    )

    # Test 15
    manual_ssim = calculate_ssim(
        random_image,
        noisy_image
    )

    library_ssim = structural_similarity(
        random_image,
        noisy_image,
        data_range=255,
        win_size=7
    )

    check(
        np.isclose(
            manual_ssim,
            library_ssim,
            atol=TOLERANCE,
            rtol=0
        ),
        "Manual SSIM versus scikit-image"
    )

    # Test 16
    check(
        np.isclose(
            calculate_entropy(random_image),
            shannon_entropy(random_image),
            atol=TOLERANCE,
            rtol=0
        ),
        "Manual entropy versus scikit-image"
    )

    # Test 17
    check(
        np.isclose(
            calculate_mse(
                random_image,
                noisy_image
            ),
            calculate_mse(
                noisy_image,
                random_image
            )
        ),
        "MSE symmetry"
    )

    # Test 18
    check(
        np.isclose(
            calculate_ssim(
                random_image,
                noisy_image
            ),
            calculate_ssim(
                noisy_image,
                random_image
            )
        ),
        "SSIM symmetry"
    )

    # Test 19
    uniform_levels = np.arange(
        256,
        dtype=np.uint8
    ).reshape(16, 16)

    check(
        np.isclose(
            calculate_entropy(uniform_levels),
            8.0
        ),
        "Maximum 8-bit entropy"
    )

    # Test 20
    check_exception(
        lambda: calculate_mse(
            black,
            np.zeros((32, 32))
        ),
        ValueError,
        "Different image dimensions"
    )

    # Test 21
    check_exception(
        lambda: calculate_psnr(-1),
        ValueError,
        "Negative MSE rejection"
    )

    # Test 22
    check_exception(
        lambda: calculate_ssim(
            black,
            white,
            window_size=4
        ),
        ValueError,
        "Even SSIM window rejection"
    )

    # Test 23
    check_exception(
        lambda: calculate_entropy(
            np.array([])
        ),
        ValueError,
        "Empty image rejection"
    )

    # Test 24
    check_exception(
        lambda: calculate_brightness(
            np.full((10, 10), np.nan)
        ),
        ValueError,
        "NaN rejection"
    )

    # Test 25
    check_exception(
        lambda: calculate_mse(
            np.zeros((32, 32, 3)),
            np.zeros((32, 32, 3))
        ),
        ValueError,
        "Color image rejection"
    )

    # Test 26
    check_exception(
        lambda: calculate_entropy(
            np.full((10, 10), 300)
        ),
        ValueError,
        "Out-of-range intensity rejection"
    )

    # Test 27
    improvement = calculate_improvement(
        random_image,
        noisy_image,
        random_image
    )

    check(
        np.isclose(
            improvement["MSE_reduction_percent"],
            100.0
        ),
        "Perfect image restoration"
    )

    # Test 28
    check(
        np.isclose(
            calculate_rms_contrast(random_image),
            np.std(random_image)
        ),
        "RMS contrast correctness"
    )

    # Test 29
    check_exception(
        lambda: calculate_ssim(
            black,
            white,
            window_size=65
        ),
        ValueError,
        "Oversized SSIM window rejection"
    )

    # Test 30
    check(
        -1.0 <= manual_ssim <= 1.0,
        "SSIM score range"
    )

    results = pd.DataFrame({
        "test_number": range(
            1,
            len(passed_tests) + 1
        ),
        "test_name": passed_tests,
        "status": "PASSED"
    })

    results.to_csv(
        OUTPUT_DIR / "validation_tests.csv",
        index=False
    )

    print(
        f"\nAll {len(passed_tests)} "
        "metric validation tests passed!"
    )


# ============================================================
# 6. Generate Controlled Degradations
# ============================================================

def generate_degradation(
    image,
    degradation_type,
    level,
    seed
):

    if degradation_type == "gaussian_noise":

        return add_gaussian_noise(
            image,
            sigma=level,
            seed=seed
        )

    if degradation_type == "salt_pepper":

        return add_salt_pepper_noise(
            image,
            amount=level,
            seed=seed
        )

    if degradation_type == "gaussian_blur":

        return add_gaussian_blur(
            image,
            kernel_size=BLUR_KERNEL_SIZE,
            sigma=level
        )

    raise ValueError(
        f"Unknown degradation: {degradation_type}"
    )


# ============================================================
# 7. Numerical Comparison With Scikit-Image
# ============================================================

def absolute_difference(
    value_1,
    value_2
):

    if value_1 == value_2:
        return 0.0

    return float(
        abs(value_1 - value_2)
    )


def compare_with_library(
    reference,
    degraded,
    manual_metrics
):

    library_mse = mean_squared_error(
        reference,
        degraded
    )

    if library_mse == 0:

        library_psnr = float("inf")

    else:

        library_psnr = peak_signal_noise_ratio(
            reference,
            degraded,
            data_range=255
        )

    library_ssim = structural_similarity(
        reference,
        degraded,
        data_range=255,
        win_size=7,
        gaussian_weights=False,
        use_sample_covariance=True
    )

    library_entropy = shannon_entropy(
        degraded
    )

    mse_difference = absolute_difference(
        manual_metrics["MSE"],
        library_mse
    )

    psnr_difference = absolute_difference(
        manual_metrics["PSNR_dB"],
        library_psnr
    )

    ssim_difference = absolute_difference(
        manual_metrics["SSIM"],
        library_ssim
    )

    entropy_difference = absolute_difference(
        manual_metrics["entropy"],
        library_entropy
    )

    differences = [
        mse_difference,
        psnr_difference,
        ssim_difference,
        entropy_difference
    ]

    return {
        "manual_MSE": manual_metrics["MSE"],
        "library_MSE": library_mse,
        "MSE_difference": mse_difference,

        "manual_PSNR": manual_metrics["PSNR_dB"],
        "library_PSNR": library_psnr,
        "PSNR_difference": psnr_difference,

        "manual_SSIM": manual_metrics["SSIM"],
        "library_SSIM": library_ssim,
        "SSIM_difference": ssim_difference,

        "manual_entropy": manual_metrics["entropy"],
        "library_entropy": library_entropy,
        "entropy_difference": entropy_difference,

        "within_tolerance": all(
            difference <= TOLERANCE
            for difference in differences
        )
    }


# ============================================================
# 8. Parameter Formatting
# ============================================================

def display_level(
    degradation_type,
    level
):

    if degradation_type == "salt_pepper":
        return level * 100

    return level


def format_level(
    degradation_type,
    level
):

    if degradation_type == "salt_pepper":
        return f"Density = {level * 100:g}%"

    return f"Sigma = {level:g}"


# ============================================================
# 9. Visual Comparisons
# ============================================================

def save_visual_comparison(
    reference,
    degraded_images,
    image_name,
    degradation_type
):

    figure, axes = plt.subplots(
        2,
        3,
        figsize=(18, 11)
    )

    axes = axes.flatten()

    axes[0].imshow(
        reference,
        cmap="gray",
        vmin=0,
        vmax=255
    )

    axes[0].set_title(
        "Original Reference",
        fontsize=13,
        fontweight="bold"
    )

    axes[0].axis("off")

    for index, item in enumerate(
        degraded_images,
        start=1
    ):

        image = item["image"]

        level = item["level"]

        metrics = item["metrics"]

        axes[index].imshow(
            image,
            cmap="gray",
            vmin=0,
            vmax=255
        )

        parameter = format_level(
            degradation_type,
            level
        )

        axes[index].set_title(
            f"{parameter}\n"
            f"MSE: {metrics['MSE']:.2f} | "
            f"PSNR: {metrics['PSNR_dB']:.2f} dB\n"
            f"SSIM: {metrics['SSIM']:.4f}",
            fontsize=11
        )

        axes[index].axis("off")

    figure.suptitle(
        f"{DEGRADATION_LABELS[degradation_type]}"
        f" - {image_name}",
        fontsize=17,
        fontweight="bold"
    )

    figure.tight_layout(
        rect=[0, 0, 1, 0.95]
    )

    output_path = (
        COMPARISONS_DIR
        / f"{image_name}_{degradation_type}.png"
    )

    figure.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(figure)


# ============================================================
# 10. Metric Curves
# ============================================================

def plot_metric_curves(
    summary,
    degradation_type
):

    selected = summary[
        summary["degradation"] == degradation_type
    ].sort_values("level")

    x_values = [
        display_level(
            degradation_type,
            level
        )
        for level in selected["level"]
    ]

    figure, axes = plt.subplots(
        3,
        3,
        figsize=(17, 14)
    )

    axes = axes.flatten()

    color = COLORS[degradation_type]

    for axis, metric in zip(
        axes,
        METRIC_COLUMNS
    ):

        means = selected[
            f"{metric}_mean"
        ].to_numpy()

        deviations = selected[
            f"{metric}_std"
        ].fillna(0).to_numpy()

        axis.errorbar(
            x_values,
            means,
            yerr=deviations,
            color=color,
            marker="o",
            linewidth=2,
            markersize=6,
            capsize=4,
            label="Mean +/- 1 SD"
        )

        axis.set_title(
            METRIC_LABELS[metric],
            fontweight="bold"
        )

        axis.set_xlabel(
            PARAMETER_LABELS[degradation_type]
        )

        axis.set_ylabel(
            METRIC_LABELS[metric]
        )

        axis.set_xticks(x_values)

        axis.grid(
            True,
            linestyle="--",
            alpha=0.35
        )

        axis.legend(fontsize=8)

    figure.suptitle(
        f"Image Quality Analysis - "
        f"{DEGRADATION_LABELS[degradation_type]}",
        fontsize=17,
        fontweight="bold"
    )

    figure.tight_layout(
        rect=[0, 0, 1, 0.96]
    )

    figure.savefig(
        FIGURES_DIR
        / f"{degradation_type}_metrics.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(figure)


# ============================================================
# 11. Main Quality Metrics Figure
# ============================================================

def plot_primary_metrics(
    summary
):

    primary_metrics = [
        "MSE",
        "PSNR_dB",
        "SSIM"
    ]

    figure, axes = plt.subplots(
        3,
        3,
        figsize=(18, 14)
    )

    for row, degradation_type in enumerate(
        DEGRADATION_LEVELS
    ):

        selected = summary[
            summary["degradation"] == degradation_type
        ].sort_values("level")

        x_values = [
            display_level(
                degradation_type,
                level
            )
            for level in selected["level"]
        ]

        for column, metric in enumerate(
            primary_metrics
        ):

            axis = axes[row, column]

            axis.plot(
                x_values,
                selected[f"{metric}_mean"],
                marker="o",
                linewidth=2.3,
                color=COLORS[degradation_type]
            )

            axis.set_title(
                f"{DEGRADATION_LABELS[degradation_type]}"
                f"\n{METRIC_LABELS[metric]}",
                fontweight="bold"
            )

            axis.set_xlabel(
                PARAMETER_LABELS[degradation_type]
            )

            axis.set_ylabel(
                METRIC_LABELS[metric]
            )

            axis.set_xticks(x_values)

            axis.grid(
                True,
                linestyle="--",
                alpha=0.35
            )

    figure.suptitle(
        "Effect of Degradation Severity "
        "on Image Quality",
        fontsize=18,
        fontweight="bold"
    )

    figure.tight_layout(
        rect=[0, 0, 1, 0.95]
    )

    figure.savefig(
        FIGURES_DIR / "primary_quality_metrics.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(figure)


# ============================================================
# 12. Correlation Analysis
# ============================================================

def analyze_correlations(
    results
):

    numeric_data = results[
        METRIC_COLUMNS
    ].replace(
        [np.inf, -np.inf],
        np.nan
    )

    correlation = numeric_data.corr(
        method="pearson"
    )

    correlation.to_csv(
        OUTPUT_DIR / "correlation_matrix.csv"
    )

    figure, axis = plt.subplots(
        figsize=(13, 11)
    )

    heatmap = axis.imshow(
        correlation.to_numpy(),
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    positions = np.arange(
        len(METRIC_COLUMNS)
    )

    axis.set_xticks(positions)

    axis.set_yticks(positions)

    axis.set_xticklabels(
        METRIC_COLUMNS,
        rotation=45,
        ha="right"
    )

    axis.set_yticklabels(
        METRIC_COLUMNS
    )

    for row in range(
        len(METRIC_COLUMNS)
    ):

        for column in range(
            len(METRIC_COLUMNS)
        ):

            value = correlation.iloc[
                row,
                column
            ]

            text_color = (
                "white"
                if abs(value) > 0.6
                else "black"
            )

            axis.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=10
            )

    figure.colorbar(
        heatmap,
        ax=axis,
        label="Pearson Correlation"
    )

    axis.set_title(
        "Correlation Between Image Quality Metrics",
        fontsize=16,
        fontweight="bold",
        pad=20
    )

    figure.tight_layout()

    figure.savefig(
        FIGURES_DIR / "correlation_heatmap.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(figure)

    # Separate correlations for each degradation
    for degradation_type in DEGRADATION_LEVELS:

        subset = results[
            results["degradation"] == degradation_type
        ]

        subset_correlation = subset[
            METRIC_COLUMNS
        ].replace(
            [np.inf, -np.inf],
            np.nan
        ).corr()

        subset_correlation.to_csv(
            OUTPUT_DIR
            / f"{degradation_type}_correlation.csv"
        )

    return correlation


# ============================================================
# 13. Scatter Plots
# ============================================================

def plot_metric_relationships(
    results
):

    metric_pairs = [
        ("MSE", "PSNR_dB"),
        ("MSE", "SSIM"),
        ("PSNR_dB", "SSIM"),
        ("SSIM", "edge_preservation")
    ]

    figure, axes = plt.subplots(
        2,
        2,
        figsize=(15, 11)
    )

    axes = axes.flatten()

    for axis, pair in zip(
        axes,
        metric_pairs
    ):

        x_metric, y_metric = pair

        for degradation_type in DEGRADATION_LEVELS:

            subset = results[
                results["degradation"] == degradation_type
            ]

            axis.scatter(
                subset[x_metric],
                subset[y_metric],
                color=COLORS[degradation_type],
                alpha=0.65,
                s=35,
                label=DEGRADATION_LABELS[
                    degradation_type
                ]
            )

        axis.set_xlabel(
            METRIC_LABELS[x_metric]
        )

        axis.set_ylabel(
            METRIC_LABELS[y_metric]
        )

        axis.set_title(
            f"{x_metric} vs {y_metric}",
            fontweight="bold"
        )

        axis.grid(
            True,
            linestyle="--",
            alpha=0.3
        )

        axis.legend(fontsize=9)

    figure.suptitle(
        "Relationships Between Quality Metrics",
        fontsize=17,
        fontweight="bold"
    )

    figure.tight_layout(
        rect=[0, 0, 1, 0.95]
    )

    figure.savefig(
        FIGURES_DIR / "metric_relationships.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(figure)


# ============================================================
# 14. Statistical Summary
# ============================================================

def create_statistical_summary(
    results
):

    summary = results.groupby(
        ["degradation", "level"]
    )[METRIC_COLUMNS].agg(
        ["mean", "std", "min", "max"]
    )

    summary.columns = [
        f"{metric}_{statistic}"
        for metric, statistic in summary.columns
    ]

    summary = summary.reset_index()

    summary.to_csv(
        OUTPUT_DIR / "metrics_summary.csv",
        index=False
    )

    primary_summary = summary[
        [
            "degradation",
            "level",
            "MSE_mean",
            "MSE_std",
            "PSNR_dB_mean",
            "PSNR_dB_std",
            "SSIM_mean",
            "SSIM_std",
            "edge_preservation_mean",
            "entropy_mean"
        ]
    ]

    primary_summary.to_csv(
        OUTPUT_DIR / "primary_metrics_summary.csv",
        index=False
    )

    return summary


# ============================================================
# 15. Library Validation Summary
# ============================================================

def summarize_library_comparison(
    comparisons
):

    difference_columns = [
        "MSE_difference",
        "PSNR_difference",
        "SSIM_difference",
        "entropy_difference"
    ]

    rows = []

    for column in difference_columns:

        differences = comparisons[column]

        rows.append({
            "metric": column.replace(
                "_difference",
                ""
            ),

            "mean_absolute_difference":
                differences.mean(),

            "maximum_absolute_difference":
                differences.max(),

            "minimum_absolute_difference":
                differences.min(),

            "tolerance": TOLERANCE,

            "passed_cases": int(
                (differences <= TOLERANCE).sum()
            ),

            "total_cases": len(differences),

            "all_passed": bool(
                (differences <= TOLERANCE).all()
            )
        })

    summary = pd.DataFrame(rows)

    summary.to_csv(
        OUTPUT_DIR / "library_validation_summary.csv",
        index=False
    )

    return summary


# ============================================================
# 16. Degradation Trend Analysis
# ============================================================

def analyze_degradation_trends(
    summary
):

    trend_rows = []

    expected_trends = {
        "MSE": "increasing",
        "RMSE": "increasing",
        "MAE": "increasing",
        "PSNR_dB": "decreasing",
        "SSIM": "decreasing"
    }

    for degradation_type in DEGRADATION_LEVELS:

        selected = summary[
            summary["degradation"] == degradation_type
        ].sort_values("level")

        for metric, expected in expected_trends.items():

            values = selected[
                f"{metric}_mean"
            ].to_numpy()

            differences = np.diff(values)

            if expected == "increasing":

                follows_expected_trend = np.all(
                    differences >= -TOLERANCE
                )

            else:

                follows_expected_trend = np.all(
                    differences <= TOLERANCE
                )

            trend_rows.append({
                "degradation": degradation_type,
                "metric": metric,
                "expected_trend": expected,
                "first_value": values[0],
                "last_value": values[-1],
                "absolute_change":
                    values[-1] - values[0],
                "follows_expected_trend":
                    bool(follows_expected_trend)
            })

    trends = pd.DataFrame(trend_rows)

    trends.to_csv(
        OUTPUT_DIR / "degradation_trends.csv",
        index=False
    )

    return trends


# ============================================================
# 17. Conduct Experiments
# ============================================================

def run_experiments():

    image_paths = get_image_paths()

    all_results = []

    all_comparisons = []

    original_statistics = []

    print("\n" + "=" * 65)
    print("IMAGE QUALITY ASSESSMENT EXPERIMENT")
    print("=" * 65)

    print(
        f"Development images: {len(image_paths)}"
    )

    levels_per_image = sum(
        len(levels)
        for levels in DEGRADATION_LEVELS.values()
    )

    expected_cases = (
        len(image_paths) * levels_per_image
    )

    print(
        f"Expected experimental cases: "
        f"{expected_cases}"
    )

    for image_index, image_path in enumerate(
        image_paths
    ):

        print(
            f"\n[{image_index + 1}/"
            f"{len(image_paths)}] "
            f"Processing: {image_path.name}"
        )

        image = load_image(
            image_path
        )

        reference = to_grayscale(
            image
        )

        seed = RANDOM_SEED + image_index

        original_statistics.append({
            "image": image_path.name,
            "height": reference.shape[0],
            "width": reference.shape[1],
            "brightness":
                calculate_brightness(reference),
            "entropy":
                calculate_entropy(reference),
            "rms_contrast":
                calculate_rms_contrast(reference)
        })

        for degradation_type, levels in (
            DEGRADATION_LEVELS.items()
        ):

            print(
                f"\n  Degradation: "
                f"{degradation_type}"
            )

            visual_images = []

            for level in levels:

                degraded = generate_degradation(
                    reference,
                    degradation_type,
                    level,
                    seed
                )

                metrics = evaluate_all_metrics(
                    reference,
                    degraded
                )

                comparison = compare_with_library(
                    reference,
                    degraded,
                    metrics
                )

                metadata = {
                    "image": image_path.name,
                    "degradation": degradation_type,
                    "level": level,
                    "seed": (
                        seed
                        if degradation_type
                        != "gaussian_blur"
                        else None
                    ),

                    "kernel_size": (
                        BLUR_KERNEL_SIZE
                        if degradation_type
                        == "gaussian_blur"
                        else None
                    )
                }

                all_results.append({
                    **metadata,
                    **metrics
                })

                all_comparisons.append({
                    **metadata,
                    **comparison
                })

                visual_images.append({
                    "image": degraded,
                    "level": level,
                    "metrics": metrics
                })

                print(
                    f"    Level: {level:<6} "
                    f"MSE: {metrics['MSE']:>10.4f} "
                    f"PSNR: {metrics['PSNR_dB']:>8.4f} "
                    f"SSIM: {metrics['SSIM']:.4f}"
                )

            # Save visual examples for the first
            # three development images
            if image_index < 3:

                save_visual_comparison(
                    reference,
                    visual_images,
                    image_path.stem,
                    degradation_type
                )

    results = pd.DataFrame(
        all_results
    )

    comparisons = pd.DataFrame(
        all_comparisons
    )

    original_df = pd.DataFrame(
        original_statistics
    )

    if len(results) != expected_cases:

        raise RuntimeError(
            "Unexpected number of experimental cases."
        )

    # Save detailed results
    results.to_csv(
        OUTPUT_DIR / "metrics_detailed.csv",
        index=False
    )

    comparisons.to_csv(
        OUTPUT_DIR / "library_comparison.csv",
        index=False
    )

    original_df.to_csv(
        OUTPUT_DIR / "original_statistics.csv",
        index=False
    )

    print("\nGenerating statistical summaries...")

    summary = create_statistical_summary(
        results
    )

    library_summary = summarize_library_comparison(
        comparisons
    )

    trends = analyze_degradation_trends(
        summary
    )

    print("Generating metric curves...")

    for degradation_type in DEGRADATION_LEVELS:

        plot_metric_curves(
            summary,
            degradation_type
        )

    plot_primary_metrics(
        summary
    )

    print("Generating correlation analysis...")

    correlation = analyze_correlations(
        results
    )

    plot_metric_relationships(
        results
    )

    # Print final summaries
    print("\n" + "=" * 65)
    print("EXPERIMENTAL RESULTS")
    print("=" * 65)

    print(
        f"Total development images: "
        f"{len(image_paths)}"
    )

    print(
        f"Total degradation types: "
        f"{len(DEGRADATION_LEVELS)}"
    )

    print(
        f"Total experimental cases: "
        f"{len(results)}"
    )

    print("\nPrimary Quality Metrics:\n")

    print(
        summary[
            [
                "degradation",
                "level",
                "MSE_mean",
                "PSNR_dB_mean",
                "SSIM_mean",
                "edge_preservation_mean"
            ]
        ].round(4).to_string(
            index=False
        )
    )

    print("\nLibrary Validation Results:\n")

    print(
        library_summary.to_string(
            index=False
        )
    )

    print("\nDegradation Trend Analysis:\n")

    print(
        trends[
            [
                "degradation",
                "metric",
                "expected_trend",
                "follows_expected_trend"
            ]
        ].to_string(
            index=False
        )
    )

    print("\nPrimary Metric Correlations:\n")

    primary_metrics = [
        "MSE",
        "PSNR_dB",
        "SSIM"
    ]

    print(
        correlation.loc[
            primary_metrics,
            primary_metrics
        ].round(4).to_string()
    )

    failed_cases = int(
        (~comparisons["within_tolerance"]).sum()
    )

    print("\n" + "=" * 65)
    print("VALIDATION SUMMARY")
    print("=" * 65)

    print(
        f"Total library comparisons: "
        f"{len(comparisons)}"
    )

    print(
        f"Passed comparisons: "
        f"{len(comparisons) - failed_cases}"
    )

    print(
        f"Failed comparisons: "
        f"{failed_cases}"
    )

    if failed_cases > 0:

        raise AssertionError(
            "Some manual metric values differ "
            "from the reference library."
        )


# ============================================================
# 18. Main Function
# ============================================================

def main():

    create_directories()

    test_metrics()

    run_experiments()

    print("\n" + "=" * 65)

    print(
        "IMAGE QUALITY ASSESSMENT "
        "EXPERIMENT COMPLETED SUCCESSFULLY"
    )

    print("=" * 65)

    print(
        f"\nResults directory: {OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()