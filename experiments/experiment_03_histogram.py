from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.image_io import (
    load_image,
    save_image,
    to_grayscale
)

from src.histogram import (
    calculate_pdf,
    calculate_cdf,
    calculate_mapping,
    histogram_equalization,
    histogram_equalization_opencv,
    compare_equalization
)

from src.analysis import (
    calculate_histogram,
    get_image_statistics
)

from src.intensity import (
    gamma_correction,
    contrast_stretching
)

from experiments.experiment_02_intensity import (
    generate_low_contrast,
    calculate_mse,
    calculate_psnr
)


# ==========================================
# Project directories
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

CLEAN_DIR = ROOT / "dataset/development/clean"

SYNTHETIC_DIR = ROOT / "dataset/development/synthetic"

OUTPUT_DIR = ROOT / "results/histogram"

IMAGES_DIR = OUTPUT_DIR / "images"

FIGURES_DIR = OUTPUT_DIR / "figures"


# ==========================================
# Experiment parameters
# ==========================================

SAMPLE_IMAGE = "001_001"

TIMING_REPEATS = 3

SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff"
}


# ==========================================
# Algorithm validation tests
# ==========================================

def test_histogram_equalization():

    print("\n" + "=" * 60)
    print("HISTOGRAM EQUALIZATION TESTS")
    print("=" * 60)

    image = np.array(
        [
            [50, 50, 80],
            [80, 100, 100],
            [120, 120, 150]
        ],
        dtype=np.uint8
    )

    # Test 1: Histogram pixel count
    histogram = calculate_histogram(image)

    assert histogram.sum() == image.size

    print("Test 1 - Histogram count: PASSED")

    # Test 2: PDF normalization
    pdf = calculate_pdf(image)

    assert np.isclose(pdf.sum(), 1.0)

    print("Test 2 - PDF normalization: PASSED")

    # Test 3: PDF values
    assert np.isclose(pdf[50], 2 / 9)
    assert np.isclose(pdf[150], 1 / 9)

    print("Test 3 - PDF values: PASSED")

    # Test 4: CDF final value
    cdf = calculate_cdf(image)

    assert np.isclose(cdf[-1], 1.0)

    print("Test 4 - CDF final value: PASSED")

    # Test 5: CDF monotonicity
    assert np.all(np.diff(cdf) >= 0)

    print("Test 5 - CDF monotonicity: PASSED")

    # Test 6: Transformation mapping
    mapping = calculate_mapping(image)

    assert mapping[50] == 0
    assert mapping[80] == 73
    assert mapping[100] == 146
    assert mapping[120] == 219
    assert mapping[150] == 255

    print("Test 6 - Transformation mapping: PASSED")

    # Test 7: Known equalization result
    expected = np.array(
        [
            [0, 0, 73],
            [73, 146, 146],
            [219, 219, 255]
        ],
        dtype=np.uint8
    )

    result = histogram_equalization(image)

    assert np.array_equal(result, expected)

    print("Test 7 - Manual equalization: PASSED")

    # Test 8: OpenCV comparison
    opencv_result = histogram_equalization_opencv(
        image
    )

    assert np.array_equal(result, opencv_result)

    print("Test 8 - OpenCV comparison: PASSED")

    # Test 9: Constant image
    constant_image = np.full(
        (10, 10),
        120,
        dtype=np.uint8
    )

    constant_result = histogram_equalization(
        constant_image
    )

    assert np.array_equal(
        constant_result,
        constant_image
    )

    print("Test 9 - Constant image: PASSED")

    # Test 10: Image dimensions
    assert result.shape == image.shape

    print("Test 10 - Image dimensions: PASSED")

    # Test 11: Output data type
    assert result.dtype == np.uint8

    print("Test 11 - Output data type: PASSED")

    # Test 12: Intensity limits
    assert result.min() == 0
    assert result.max() == 255

    print("Test 12 - Intensity limits: PASSED")

    # Test 13: Mapping monotonicity
    assert np.all(
        np.diff(mapping.astype(np.int16)) >= 0
    )

    print("Test 13 - Mapping monotonicity: PASSED")

    # Test 14: Invalid color image
    color_image = np.zeros(
        (10, 10, 3),
        dtype=np.uint8
    )

    try:

        histogram_equalization(color_image)

    except ValueError:

        print("Test 14 - Invalid color image: PASSED")

    else:

        raise AssertionError(
            "Color image was accepted."
        )

    # Test 15: Empty image
    empty_image = np.array(
        [],
        dtype=np.uint8
    )

    try:

        histogram_equalization(empty_image)

    except ValueError:

        print("Test 15 - Empty image: PASSED")

    else:

        raise AssertionError(
            "Empty image was accepted."
        )

    print("\nAll 15 histogram tests passed!")


# ==========================================
# Measure execution time
# ==========================================

def measure_execution_time(
    function,
    image: np.ndarray,
    repeats: int = TIMING_REPEATS
) -> float:

    if repeats < 1:
        raise ValueError(
            "Repeats must be at least one."
        )

    execution_times = []

    # Warm-up execution
    function(image)

    for _ in range(repeats):

        start_time = perf_counter()

        function(image)

        end_time = perf_counter()

        elapsed_time = (
            end_time - start_time
        ) * 1000

        execution_times.append(elapsed_time)

    return float(
        np.median(execution_times)
    )


# ==========================================
# Plot PDF, CDF and transformation mapping
# ==========================================

def plot_histogram_analysis(
    image: np.ndarray,
    degradation_name: str
) -> None:

    histogram = calculate_histogram(image)

    pdf = calculate_pdf(image)

    cdf = calculate_cdf(image)

    mapping = calculate_mapping(image)

    intensity_levels = np.arange(256)

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(15, 10)
    )

    fig.suptitle(
        f"Histogram Equalization Analysis - "
        f"{degradation_name}",
        fontsize=17,
        fontweight="bold"
    )

    # Histogram
    axes[0, 0].bar(
        intensity_levels,
        histogram,
        width=1,
        color="steelblue"
    )

    axes[0, 0].set_title("Original Histogram")
    axes[0, 0].set_xlabel("Intensity")
    axes[0, 0].set_ylabel("Frequency")

    # PDF
    axes[0, 1].bar(
        intensity_levels,
        pdf,
        width=1,
        color="seagreen"
    )

    axes[0, 1].set_title(
        "Probability Distribution (PDF)"
    )

    axes[0, 1].set_xlabel("Intensity")
    axes[0, 1].set_ylabel("Probability")

    # CDF
    axes[1, 0].plot(
        intensity_levels,
        cdf,
        color="darkorange",
        linewidth=2
    )

    axes[1, 0].set_title(
        "Cumulative Distribution Function (CDF)"
    )

    axes[1, 0].set_xlabel("Intensity")

    axes[1, 0].set_ylabel(
        "Cumulative Probability"
    )

    axes[1, 0].set_ylim(0, 1.05)

    # Transformation mapping
    axes[1, 1].plot(
        intensity_levels,
        mapping,
        color="purple",
        linewidth=2,
        label="Equalization Mapping"
    )

    axes[1, 1].plot(
        intensity_levels,
        intensity_levels,
        linestyle="--",
        color="gray",
        label="Identity"
    )

    axes[1, 1].set_title(
        "Transformation Mapping"
    )

    axes[1, 1].set_xlabel("Input Intensity")

    axes[1, 1].set_ylabel("Output Intensity")

    axes[1, 1].set_ylim(0, 255)

    axes[1, 1].legend()

    for axis in axes.flatten():

        axis.set_xlim(0, 255)

        axis.grid(
            True,
            linestyle="--",
            alpha=0.3
        )

    fig.tight_layout()

    output_path = (
        FIGURES_DIR /
        f"{degradation_name}_pdf_cdf_mapping.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# Plot equalization comparison
# ==========================================

def plot_equalization_comparison(
    image: np.ndarray,
    manual_result: np.ndarray,
    opencv_result: np.ndarray,
    degradation_name: str
) -> None:

    images = {
        "Degraded Input": image,

        "Manual Equalization":
            manual_result,

        "OpenCV Equalization":
            opencv_result
    }

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(18, 10)
    )

    fig.suptitle(
        f"Histogram Equalization - "
        f"{degradation_name}",
        fontsize=18,
        fontweight="bold"
    )

    histograms = [
        calculate_histogram(img)
        for img in images.values()
    ]

    maximum_frequency = max(
        histogram.max()
        for histogram in histograms
    )

    for index, (name, img) in enumerate(
        images.items()
    ):

        # Display images
        axes[0, index].imshow(
            img,
            cmap="gray",
            vmin=0,
            vmax=255
        )

        axes[0, index].set_title(name)

        axes[0, index].axis("off")

        # Display histograms
        axes[1, index].bar(
            np.arange(256),
            histograms[index],
            width=1.0,
            color="steelblue"
        )

        axes[1, index].set_title(
            f"{name} Histogram"
        )

        axes[1, index].set_xlabel("Intensity")

        axes[1, index].set_ylabel("Frequency")

        axes[1, index].set_xlim(0, 255)

        axes[1, index].set_ylim(
            0,
            maximum_frequency * 1.05
        )

        axes[1, index].grid(
            True,
            linestyle="--",
            alpha=0.3
        )

    fig.tight_layout()

    output_path = (
        FIGURES_DIR /
        f"{degradation_name}_opencv_comparison.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# Compare enhancement techniques
# ==========================================

def plot_enhancement_comparison(
    reference: np.ndarray,
    results: dict,
    degradation_name: str
) -> None:

    images = {
        "Clean Reference": reference,
        **results
    }

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(18, 10)
    )

    fig.suptitle(
        f"Enhancement Techniques - "
        f"{degradation_name}",
        fontsize=18,
        fontweight="bold"
    )

    axes = axes.flatten()

    for axis, (name, image) in zip(
        axes,
        images.items()
    ):

        axis.imshow(
            image,
            cmap="gray",
            vmin=0,
            vmax=255
        )

        if name == "Clean Reference":

            axis.set_title(name)

        else:

            mse = calculate_mse(
                reference,
                image
            )

            psnr = calculate_psnr(mse)

            axis.set_title(
                f"{name}\n"
                f"MSE = {mse:.2f} | "
                f"PSNR = {psnr:.2f} dB"
            )

        axis.axis("off")

    fig.tight_layout()

    output_path = (
        FIGURES_DIR /
        f"{degradation_name}_enhancement_comparison.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# Save histogram transformation table
# ==========================================

def save_mapping_table(
    image: np.ndarray,
    degradation_name: str
) -> None:

    dataframe = pd.DataFrame(
        {
            "intensity": np.arange(256),

            "frequency":
                calculate_histogram(image),

            "PDF":
                calculate_pdf(image),

            "CDF":
                calculate_cdf(image),

            "mapped_intensity":
                calculate_mapping(image)
        }
    )

    output_path = (
        OUTPUT_DIR /
        f"{degradation_name}_mapping.csv"
    )

    dataframe.to_csv(
        output_path,
        index=False,
        float_format="%.8f"
    )


# ==========================================
# Run experiments
# ==========================================

def run_experiments():

    image_files = sorted(
        path for path in CLEAN_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not image_files:

        raise FileNotFoundError(
            "No clean development images found."
        )

    evaluation_records = []

    comparison_records = []

    timing_records = []

    total_images = len(image_files)

    print("\n" + "=" * 60)
    print("HISTOGRAM EQUALIZATION EXPERIMENT")
    print("=" * 60)

    for index, image_path in enumerate(
        image_files,
        start=1
    ):

        image_name = image_path.stem

        print(
            f"\n[{index}/{total_images}] "
            f"Processing: {image_path.name}"
        )

        # Load clean reference
        reference = to_grayscale(
            load_image(image_path)
        )

        # Generate low contrast
        low_contrast = generate_low_contrast(
            reference,
            minimum=80,
            maximum=160
        )

        # Load uneven illumination
        uneven_path = (
            SYNTHETIC_DIR /
            f"{image_name}_uneven_illumination.png"
        )

        uneven_illumination = to_grayscale(
            load_image(uneven_path)
        )

        degradation_cases = {

            "low_contrast":
                low_contrast,

            "uneven_illumination":
                uneven_illumination
        }

        for degradation_name, degraded_image in (
            degradation_cases.items()
        ):

            print(
                f"Analyzing: {degradation_name}"
            )

            # Manual histogram equalization
            manual_result = (
                histogram_equalization(
                    degraded_image
                )
            )

            # OpenCV histogram equalization
            opencv_result = (
                histogram_equalization_opencv(
                    degraded_image
                )
            )

            # Compare implementations
            comparison = compare_equalization(
                degraded_image
            )

            comparison_records.append(
                {
                    "image_name": image_name,

                    "degradation": degradation_name,

                    **comparison
                }
            )

            # Measure execution time
            manual_time = measure_execution_time(
                histogram_equalization,
                degraded_image
            )

            opencv_time = measure_execution_time(
                histogram_equalization_opencv,
                degraded_image
            )

            speedup = (
                manual_time / opencv_time
                if opencv_time > 0
                else float("inf")
            )

            timing_records.append(
                {
                    "image_name": image_name,

                    "degradation": degradation_name,

                    "manual_time_ms": manual_time,

                    "opencv_time_ms": opencv_time,

                    "opencv_speedup": speedup
                }
            )

            print(
                f"Match: "
                f"{comparison['match_percentage']:.6f}%"
            )

            print(
                f"Maximum difference: "
                f"{comparison['max_difference']}"
            )

            print(
                f"Manual time: "
                f"{manual_time:.4f} ms"
            )

            print(
                f"OpenCV time: "
                f"{opencv_time:.4f} ms"
            )

            # Gamma values selected from experiment 02
            if degradation_name == "low_contrast":

                gamma = 0.7

            else:

                gamma = 0.5

            # Compare enhancement methods
            results = {

                "Input":
                    degraded_image,

                f"Gamma {gamma}":
                    gamma_correction(
                        degraded_image,
                        gamma=gamma
                    ),

                "Contrast Stretching":
                    contrast_stretching(
                        degraded_image
                    ),

                "Manual Equalization":
                    manual_result,

                "OpenCV Equalization":
                    opencv_result
            }

            # Calculate quality metrics
            for method, processed_image in (
                results.items()
            ):

                statistics = get_image_statistics(
                    processed_image
                )

                mse = calculate_mse(
                    reference,
                    processed_image
                )

                psnr = calculate_psnr(mse)

                evaluation_records.append(
                    {
                        "image_name":
                            image_name,

                        "degradation":
                            degradation_name,

                        "method":
                            method,

                        "min_intensity":
                            statistics["min_intensity"],

                        "max_intensity":
                            statistics["max_intensity"],

                        "intensity_range":
                            statistics["intensity_range"],

                        "mean_intensity":
                            statistics["mean_intensity"],

                        "standard_deviation":
                            statistics["standard_deviation"],

                        "variance":
                            statistics["variance"],

                        "MSE":
                            mse,

                        "PSNR_dB":
                            psnr
                    }
                )

            # Save representative results
            if image_name == SAMPLE_IMAGE:

                sample_dir = (
                    IMAGES_DIR /
                    degradation_name
                )

                sample_dir.mkdir(
                    parents=True,
                    exist_ok=True
                )

                save_image(
                    reference,
                    sample_dir / "reference.png"
                )

                for method, result in results.items():

                    file_name = (
                        method.lower()
                        .replace(" ", "_")
                        .replace(".", "_")
                    )

                    save_image(
                        result,
                        sample_dir / f"{file_name}.png"
                    )

                # Save absolute difference image
                difference = np.abs(
                    manual_result.astype(np.int16)
                    - opencv_result.astype(np.int16)
                ).astype(np.uint8)

                save_image(
                    difference,
                    sample_dir / "difference.png"
                )

                plot_histogram_analysis(
                    degraded_image,
                    degradation_name
                )

                plot_equalization_comparison(
                    degraded_image,
                    manual_result,
                    opencv_result,
                    degradation_name
                )

                plot_enhancement_comparison(
                    reference,
                    results,
                    degradation_name
                )

                save_mapping_table(
                    degraded_image,
                    degradation_name
                )

        print("Status: Success")

    # ======================================
    # Export evaluation results
    # ======================================

    evaluation_df = pd.DataFrame(
        evaluation_records
    )

    comparison_df = pd.DataFrame(
        comparison_records
    )

    timing_df = pd.DataFrame(
        timing_records
    )

    evaluation_df.to_csv(
        OUTPUT_DIR / "histogram_statistics.csv",
        index=False,
        float_format="%.6f"
    )

    comparison_df.to_csv(
        OUTPUT_DIR / "opencv_comparison.csv",
        index=False,
        float_format="%.8f"
    )

    timing_df.to_csv(
        OUTPUT_DIR / "execution_time.csv",
        index=False,
        float_format="%.6f"
    )

    # Calculate average quality results
    summary = (
        evaluation_df.groupby(
            ["degradation", "method"],
            as_index=False
        )[
            [
                "mean_intensity",
                "standard_deviation",
                "variance",
                "MSE",
                "PSNR_dB"
            ]
        ]
        .mean()
    )

    summary.to_csv(
        OUTPUT_DIR / "histogram_summary.csv",
        index=False,
        float_format="%.6f"
    )

    # ======================================
    # Display experiment summary
    # ======================================

    print("\n" + "=" * 60)
    print("EXPERIMENT SUMMARY")
    print("=" * 60)

    print(
        f"Reference images: {total_images}"
    )

    print(
        f"Evaluation records: {len(evaluation_df)}"
    )

    print(
        f"OpenCV comparisons: {len(comparison_df)}"
    )

    print(
        "Identical results:",
        int(comparison_df["identical"].sum())
    )

    print(
        "Average matching percentage:",
        f"{comparison_df['match_percentage'].mean():.6f}%"
    )

    print(
        "Maximum pixel difference:",
        comparison_df["max_difference"].max()
    )

    print(
        "Average manual execution time:",
        f"{timing_df['manual_time_ms'].mean():.4f} ms"
    )

    print(
        "Average OpenCV execution time:",
        f"{timing_df['opencv_time_ms'].mean():.4f} ms"
    )

    print("\nAverage Quality Metrics:\n")

    print(
        summary[
            [
                "degradation",
                "method",
                "MSE",
                "PSNR_dB"
            ]
        ].round(4).to_string(index=False)
    )


# ==========================================
# Main function
# ==========================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    IMAGES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Validate implementation
    test_histogram_equalization()

    # Run controlled experiments
    run_experiments()

    print("\n" + "=" * 60)

    print(
        "HISTOGRAM EXPERIMENT COMPLETED SUCCESSFULLY"
    )

    print("=" * 60)

    print(f"Results directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()