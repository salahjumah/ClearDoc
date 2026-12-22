from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from skimage.metrics import structural_similarity

from src.image_io import (
    load_image,
    save_image,
    to_grayscale
)

from src.spatial import (
    pad_image,
    convolution_2d,
    create_mean_kernel,
    create_gaussian_kernel,
    create_laplacian_kernel,
    mean_filter,
    median_filter,
    gaussian_filter,
    laplacian_filter,
    laplacian_edges,
    laplacian_sharpening,
    mean_filter_opencv,
    median_filter_opencv,
    gaussian_filter_opencv,
    laplacian_filter_opencv,
    compare_filter_results
)

from experiments.experiment_02_intensity import (
    calculate_mse,
    calculate_psnr
)


# ==========================================
# Project directories
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

CLEAN_DIR = ROOT / "dataset/development/clean"

SYNTHETIC_DIR = ROOT / "dataset/development/synthetic"

OUTPUT_DIR = ROOT / "results/spatial"

IMAGES_DIR = OUTPUT_DIR / "images"

FIGURES_DIR = OUTPUT_DIR / "figures"


# ==========================================
# Experiment parameters
# ==========================================

KERNEL_SIZES = [3, 5, 7, 9]

SIGMA_VALUES = [0.5, 1.0, 1.5, 2.0, 3.0]

DEFAULT_SIGMA = 1.5

TIMING_REPEATS = 3

SAMPLE_IMAGE = "001_001"

SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff"
}


# ==========================================
# Quality evaluation
# ==========================================

def calculate_ssim(
    reference: np.ndarray,
    processed: np.ndarray
) -> float:
    """
    Calculate Structural Similarity Index.
    """

    return float(
        structural_similarity(
            reference,
            processed,
            data_range=255
        )
    )


def calculate_edge_preservation(
    reference: np.ndarray,
    processed: np.ndarray
) -> float:
    """
    Calculate a gradient-based edge
    preservation score using Sobel gradients.

    A higher score indicates better agreement
    with reference gradients.
    """

    reference_float = reference.astype(
        np.float64
    )

    processed_float = processed.astype(
        np.float64
    )

    # Reference gradients
    ref_x = cv2.Sobel(
        reference_float,
        cv2.CV_64F,
        1,
        0,
        ksize=3
    )

    ref_y = cv2.Sobel(
        reference_float,
        cv2.CV_64F,
        0,
        1,
        ksize=3
    )

    # Processed image gradients
    proc_x = cv2.Sobel(
        processed_float,
        cv2.CV_64F,
        1,
        0,
        ksize=3
    )

    proc_y = cv2.Sobel(
        processed_float,
        cv2.CV_64F,
        0,
        1,
        ksize=3
    )

    # Gradient magnitude
    ref_magnitude = np.hypot(
        ref_x,
        ref_y
    )

    proc_magnitude = np.hypot(
        proc_x,
        proc_y
    )

    # Stabilization constant
    epsilon = 1e-10

    numerator = (
        2 * ref_magnitude * proc_magnitude
        + epsilon
    )

    denominator = (
        ref_magnitude ** 2
        + proc_magnitude ** 2
        + epsilon
    )

    similarity = numerator / denominator

    # Evaluate meaningful reference edges
    edge_mask = ref_magnitude > 20

    if np.any(edge_mask):

        return float(
            np.mean(similarity[edge_mask])
        )

    return float(np.mean(similarity))


def evaluate_image(
    reference: np.ndarray,
    processed: np.ndarray
) -> dict:
    """
    Calculate image quality metrics.
    """

    mse = calculate_mse(
        reference,
        processed
    )

    psnr = calculate_psnr(mse)

    ssim = calculate_ssim(
        reference,
        processed
    )

    edge_score = calculate_edge_preservation(
        reference,
        processed
    )

    return {
        "MSE": mse,
        "PSNR_dB": psnr,
        "SSIM": ssim,
        "edge_preservation": edge_score
    }


# ==========================================
# Execution time measurement
# ==========================================

def measure_execution_time(
    function,
    *args,
    repeats: int = TIMING_REPEATS,
    **kwargs
) -> float:
    """
    Measure median execution time
    in milliseconds.
    """

    execution_times = []

    # Warm-up
    function(*args, **kwargs)

    for _ in range(repeats):

        start = perf_counter()

        function(*args, **kwargs)

        end = perf_counter()

        execution_times.append(
            (end - start) * 1000
        )

    return float(
        np.median(execution_times)
    )


# ==========================================
# Spatial filtering validation tests
# ==========================================

def test_spatial_filters():

    print("\n" + "=" * 60)
    print("SPATIAL FILTERING VALIDATION TESTS")
    print("=" * 60)

    image = np.array(
        [
            [100, 102, 101],
            [103, 255, 100],
            [102, 101, 104]
        ],
        dtype=np.uint8
    )

    constant_image = np.full(
        (10, 10),
        100,
        dtype=np.uint8
    )

    # Test 1: Mean kernel normalization
    kernel = create_mean_kernel(3)

    assert np.isclose(
        kernel.sum(),
        1.0
    )

    print("Test 1 - Mean kernel: PASSED")

    # Test 2: Gaussian kernel normalization
    gaussian_kernel = create_gaussian_kernel(
        5,
        1.0
    )

    assert np.isclose(
        gaussian_kernel.sum(),
        1.0
    )

    print("Test 2 - Gaussian kernel: PASSED")

    # Test 3: Laplacian kernel sum
    laplacian_kernel = create_laplacian_kernel(4)

    assert np.isclose(
        laplacian_kernel.sum(),
        0
    )

    print("Test 3 - Laplacian kernel: PASSED")

    # Test 4: Mean filtering
    result = mean_filter(image, 3)

    assert result[1, 1] == 119

    print("Test 4 - Mean filtering: PASSED")

    # Test 5: Median filtering
    result = median_filter(image, 3)

    assert result[1, 1] == 102

    print("Test 5 - Median filtering: PASSED")

    # Test 6: Constant mean image
    result = mean_filter(
        constant_image,
        5
    )

    assert np.array_equal(
        result,
        constant_image
    )

    print("Test 6 - Constant mean image: PASSED")

    # Test 7: Constant Gaussian image
    result = gaussian_filter(
        constant_image,
        5,
        1.0
    )

    assert np.array_equal(
        result,
        constant_image
    )

    print("Test 7 - Constant Gaussian image: PASSED")

    # Test 8: Constant median image
    result = median_filter(
        constant_image,
        5
    )

    assert np.array_equal(
        result,
        constant_image
    )

    print("Test 8 - Constant median image: PASSED")

    # Test 9: Zero Laplacian response
    result = laplacian_filter(
        constant_image
    )

    assert np.allclose(result, 0)

    print("Test 9 - Laplacian response: PASSED")

    # Test 10: Zero padding
    padded = pad_image(
        image,
        1,
        "zero"
    )

    assert padded.shape == (5, 5)
    assert padded[0, 0] == 0

    print("Test 10 - Zero padding: PASSED")

    # Test 11: Replicate padding
    padded = pad_image(
        image,
        1,
        "replicate"
    )

    assert padded[0, 0] == 100

    print("Test 11 - Replicate padding: PASSED")

    # Test 12: Reflect padding
    padded = pad_image(
        image,
        1,
        "reflect"
    )

    assert padded[0, 0] == 255

    print("Test 12 - Reflect padding: PASSED")

    # Test 13: Identity convolution
    identity_kernel = np.array(
        [
            [0, 0, 0],
            [0, 1, 0],
            [0, 0, 0]
        ],
        dtype=np.float64
    )

    result = convolution_2d(
        image,
        identity_kernel
    )

    assert np.array_equal(result, image)

    print("Test 13 - Identity convolution: PASSED")

    # Test 14: True convolution with
    # an asymmetric kernel
    asymmetric_kernel = np.array(
        [
            [1, 0, 0],
            [0, 0, 0],
            [0, 0, 0]
        ],
        dtype=np.float64
    )

    result = convolution_2d(
        image,
        asymmetric_kernel,
        "zero"
    )

    assert result[1, 1] == image[2, 2]

    print("Test 14 - Kernel flipping: PASSED")

    # Test 15: Invalid kernel size
    try:

        mean_filter(image, 4)

    except ValueError:

        print("Test 15 - Invalid kernel size: PASSED")

    else:

        raise AssertionError(
            "Even kernel size was accepted."
        )

    # Test 16: Invalid sigma
    try:

        gaussian_filter(
            image,
            kernel_size=3,
            sigma=-1
        )

    except ValueError:

        print("Test 16 - Invalid sigma: PASSED")

    else:

        raise AssertionError(
            "Negative sigma was accepted."
        )

    # Test 17: Manual vs OpenCV mean
    manual = mean_filter(image, 3)

    opencv = mean_filter_opencv(image, 3)

    assert np.array_equal(manual, opencv)

    print("Test 17 - OpenCV mean: PASSED")

    # Test 18: Manual vs OpenCV median
    manual = median_filter(image, 3)

    opencv = median_filter_opencv(image, 3)

    assert np.array_equal(manual, opencv)

    print("Test 18 - OpenCV median: PASSED")

    # Test 19: Manual vs OpenCV Laplacian
    manual = laplacian_filter(image, 4)

    opencv = laplacian_filter_opencv(image, 4)

    assert np.allclose(manual, opencv)

    print("Test 19 - OpenCV Laplacian: PASSED")

    # Test 20: Sharpening identity
    result = laplacian_sharpening(
        image,
        alpha=0
    )

    assert np.array_equal(
        result,
        image
    )

    print("Test 20 - Sharpening identity: PASSED")

    print("\nAll 20 spatial filtering tests passed!")


# ==========================================
# Apply spatial filters
# ==========================================

def apply_spatial_filters(
    image: np.ndarray,
    kernel_size: int
) -> dict:

    results = {

        "Mean": mean_filter(
            image,
            kernel_size
        ),

        "Median": median_filter(
            image,
            kernel_size
        ),

        "Gaussian": gaussian_filter(
            image,
            kernel_size,
            DEFAULT_SIGMA
        )
    }

    return results


# ==========================================
# Compare manual implementations with OpenCV
# ==========================================

def compare_with_opencv(
    image: np.ndarray,
    image_name: str,
    noise_type: str,
    kernel_size: int,
    manual_results: dict
) -> list:

    opencv_results = {

        "Mean": mean_filter_opencv(
            image,
            kernel_size
        ),

        "Median": median_filter_opencv(
            image,
            kernel_size
        ),

        "Gaussian": gaussian_filter_opencv(
            image,
            kernel_size,
            DEFAULT_SIGMA
        )
    }

    records = []

    for name, manual_result in manual_results.items():

        comparison = compare_filter_results(
            manual_result,
            opencv_results[name]
        )

        records.append(
            {
                "image_name": image_name,

                "noise_type": noise_type,

                "filter": name,

                "kernel_size": kernel_size,

                **comparison
            }
        )

    return records


# ==========================================
# Plot filter comparison
# ==========================================

def plot_filter_comparison(
    reference: np.ndarray,
    noisy_image: np.ndarray,
    results: dict,
    noise_type: str
) -> None:

    fig, axes = plt.subplots(
        4,
        4,
        figsize=(20, 19)
    )

    fig.suptitle(
        f"Spatial Filtering - {noise_type}",
        fontsize=19,
        fontweight="bold"
    )

    for row, kernel_size in enumerate(
        KERNEL_SIZES
    ):

        images = {

            "Noisy Input": noisy_image,

            "Mean": results[kernel_size]["Mean"],

            "Median": results[kernel_size]["Median"],

            "Gaussian":
                results[kernel_size]["Gaussian"]
        }

        for col, (name, image) in enumerate(
            images.items()
        ):

            mse = calculate_mse(
                reference,
                image
            )

            psnr = calculate_psnr(mse)

            axes[row, col].imshow(
                image,
                cmap="gray",
                vmin=0,
                vmax=255
            )

            if name == "Noisy Input":

                title = (
                    f"{name}\n"
                    f"PSNR = {psnr:.2f} dB"
                )

            else:

                title = (
                    f"{name} "
                    f"{kernel_size}x{kernel_size}\n"
                    f"PSNR = {psnr:.2f} dB"
                )

            axes[row, col].set_title(title)

            axes[row, col].axis("off")

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR /
        f"{noise_type}_filter_comparison.png",
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# Plot kernel size effects
# ==========================================

def plot_kernel_effects(
    summary: pd.DataFrame,
    noise_type: str
) -> None:

    selected_data = summary[
        summary["noise_type"] == noise_type
    ]

    metrics = {

        "MSE": "Mean Squared Error",

        "PSNR_dB": "PSNR (dB)",

        "SSIM": "Structural Similarity",

        "edge_preservation":
            "Edge Preservation Score"
    }

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(15, 11)
    )

    fig.suptitle(
        f"Effect of Kernel Size - {noise_type}",
        fontsize=18,
        fontweight="bold"
    )

    axes = axes.flatten()

    for axis, (metric, title) in zip(
        axes,
        metrics.items()
    ):

        for filter_name in [
            "Mean",
            "Median",
            "Gaussian"
        ]:

            filter_data = selected_data[
                selected_data["filter"] == filter_name
            ].sort_values("kernel_size")

            axis.plot(
                filter_data["kernel_size"],
                filter_data[metric],
                marker="o",
                linewidth=2,
                label=filter_name
            )

        axis.set_title(title)

        axis.set_xlabel("Kernel Size")

        axis.set_ylabel(title)

        axis.set_xticks(KERNEL_SIZES)

        axis.grid(
            True,
            linestyle="--",
            alpha=0.4
        )

        axis.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR /
        f"{noise_type}_kernel_effects.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# Gaussian sigma experiment
# ==========================================

def run_sigma_experiment(
    reference: np.ndarray,
    noisy_image: np.ndarray,
    image_name: str
) -> list:

    records = []

    kernel_size = 9

    for sigma in SIGMA_VALUES:

        filtered = gaussian_filter(
            noisy_image,
            kernel_size=kernel_size,
            sigma=sigma
        )

        metrics = evaluate_image(
            reference,
            filtered
        )

        records.append(
            {
                "image_name": image_name,

                "kernel_size": kernel_size,

                "sigma": sigma,

                **metrics
            }
        )

        if image_name == SAMPLE_IMAGE:

            file_name = str(sigma).replace(
                ".",
                "_"
            )

            save_image(
                filtered,
                IMAGES_DIR /
                "sigma_experiment" /
                f"sigma_{file_name}.png"
            )

    return records


# ==========================================
# Plot Gaussian sigma effects
# ==========================================

def plot_sigma_effects(
    sigma_summary: pd.DataFrame
) -> None:

    metrics = {
        "MSE": "MSE",
        "PSNR_dB": "PSNR (dB)",
        "SSIM": "SSIM",
        "edge_preservation": "Edge Preservation"
    }

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14, 10)
    )

    fig.suptitle(
        "Effect of Gaussian Sigma - 9x9 Kernel",
        fontsize=17,
        fontweight="bold"
    )

    for axis, (metric, title) in zip(
        axes.flatten(),
        metrics.items()
    ):

        axis.plot(
            sigma_summary["sigma"],
            sigma_summary[metric],
            marker="o",
            color="steelblue",
            linewidth=2
        )

        axis.set_title(title)

        axis.set_xlabel("Sigma")

        axis.set_ylabel(title)

        axis.grid(
            True,
            linestyle="--",
            alpha=0.4
        )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "gaussian_sigma_effects.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# Laplacian sharpening experiment
# ==========================================

def run_laplacian_experiment(
    reference: np.ndarray,
    blurred_image: np.ndarray,
    image_name: str
) -> list:

    records = []

    alpha_values = [
        0.0,
        0.25,
        0.5,
        1.0,
        2.0
    ]

    for connectivity in [4, 8]:

        for alpha in alpha_values:

            sharpened = laplacian_sharpening(
                blurred_image,
                alpha=alpha,
                connectivity=connectivity
            )

            metrics = evaluate_image(
                reference,
                sharpened
            )

            records.append(
                {
                    "image_name": image_name,

                    "connectivity": connectivity,

                    "alpha": alpha,

                    **metrics
                }
            )

            if image_name == SAMPLE_IMAGE:

                alpha_name = str(alpha).replace(
                    ".",
                    "_"
                )

                save_image(
                    sharpened,
                    IMAGES_DIR /
                    "laplacian" /
                    f"laplacian_{connectivity}_"
                    f"alpha_{alpha_name}.png"
                )

        if image_name == SAMPLE_IMAGE:

            edges = laplacian_edges(
                blurred_image,
                connectivity=connectivity
            )

            save_image(
                edges,
                IMAGES_DIR /
                "laplacian" /
                f"edges_{connectivity}.png"
            )

    return records


# ==========================================
# Execution time experiment
# ==========================================

def run_timing_experiment(
    image: np.ndarray
) -> list:

    timing_records = []

    for kernel_size in KERNEL_SIZES:

        filters = {

            "Mean": (
                mean_filter,
                mean_filter_opencv,
                {}
            ),

            "Median": (
                median_filter,
                median_filter_opencv,
                {}
            ),

            "Gaussian": (
                gaussian_filter,
                gaussian_filter_opencv,
                {"sigma": DEFAULT_SIGMA}
            )
        }

        for name, (
            manual_function,
            opencv_function,
            parameters
        ) in filters.items():

            manual_time = measure_execution_time(
                manual_function,
                image,
                kernel_size,
                **parameters
            )

            opencv_time = measure_execution_time(
                opencv_function,
                image,
                kernel_size,
                **parameters
            )

            speedup = (
                manual_time / opencv_time
                if opencv_time > 0
                else float("inf")
            )

            timing_records.append(
                {
                    "image_name": SAMPLE_IMAGE,

                    "filter": name,

                    "kernel_size": kernel_size,

                    "manual_time_ms": manual_time,

                    "opencv_time_ms": opencv_time,

                    "opencv_speedup": speedup
                }
            )

    return timing_records


# ==========================================
# Boundary handling experiment
# ==========================================

def run_boundary_experiment(
    image: np.ndarray
) -> None:

    padding_modes = [
        "zero",
        "replicate",
        "reflect"
    ]

    fig, axes = plt.subplots(
        1,
        4,
        figsize=(18, 5)
    )

    # Use the same corner region for comparison
    crop = image[:100, :100]

    axes[0].imshow(
        crop,
        cmap="gray",
        vmin=0,
        vmax=255
    )

    axes[0].set_title("Original Corner")

    axes[0].axis("off")

    for index, mode in enumerate(
        padding_modes,
        start=1
    ):

        filtered = mean_filter(
            image,
            kernel_size=9,
            padding_mode=mode
        )

        axes[index].imshow(
            filtered[:100, :100],
            cmap="gray",
            vmin=0,
            vmax=255
        )

        axes[index].set_title(
            f"{mode.capitalize()} Padding"
        )

        axes[index].axis("off")

    fig.suptitle(
        "Boundary Handling Comparison",
        fontsize=17,
        fontweight="bold"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "boundary_comparison.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# Main spatial filtering experiment
# ==========================================

def run_experiments():

    image_files = sorted(
        path for path in CLEAN_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not image_files:

        raise FileNotFoundError(
            "No development images found."
        )

    evaluation_records = []

    baseline_records = []

    comparison_records = []

    sigma_records = []

    laplacian_records = []

    timing_records = []

    total_images = len(image_files)

    print("\n" + "=" * 60)
    print("SPATIAL FILTERING EXPERIMENT")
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

        # Load degraded images
        gaussian_noise = to_grayscale(
            load_image(
                SYNTHETIC_DIR /
                f"{image_name}_gaussian_noise.png"
            )
        )

        salt_pepper = to_grayscale(
            load_image(
                SYNTHETIC_DIR /
                f"{image_name}_salt_pepper.png"
            )
        )

        blurred_image = to_grayscale(
            load_image(
                SYNTHETIC_DIR /
                f"{image_name}_gaussian_blur.png"
            )
        )

        noise_cases = {

            "gaussian_noise":
                gaussian_noise,

            "salt_pepper":
                salt_pepper
        }

        for noise_type, noisy_image in (
            noise_cases.items()
        ):

            print(
                f"  Noise type: {noise_type}"
            )

            # Evaluate noisy image before filtering
            baseline = evaluate_image(
                reference,
                noisy_image
            )

            baseline_records.append(
                {
                    "image_name": image_name,

                    "noise_type": noise_type,

                    **baseline
                }
            )

            sample_results = {}

            for kernel_size in KERNEL_SIZES:

                print(
                    f"    Kernel: "
                    f"{kernel_size}x{kernel_size}"
                )

                # Apply spatial filters
                results = apply_spatial_filters(
                    noisy_image,
                    kernel_size
                )

                # Compare manual filters with OpenCV
                comparison_records.extend(
                    compare_with_opencv(
                        noisy_image,
                        image_name,
                        noise_type,
                        kernel_size,
                        results
                    )
                )

                # Evaluate each filter
                for filter_name, filtered_image in (
                    results.items()
                ):

                    metrics = evaluate_image(
                        reference,
                        filtered_image
                    )

                    evaluation_records.append(
                        {
                            "image_name":
                                image_name,

                            "noise_type":
                                noise_type,

                            "filter":
                                filter_name,

                            "kernel_size":
                                kernel_size,

                            "sigma":
                                DEFAULT_SIGMA
                                if filter_name == "Gaussian"
                                else None,

                            **metrics
                        }
                    )

                    # Save representative images
                    if image_name == SAMPLE_IMAGE:

                        output_path = (
                            IMAGES_DIR /
                            noise_type /
                            f"{filter_name.lower()}_"
                            f"{kernel_size}x{kernel_size}.png"
                        )

                        save_image(
                            filtered_image,
                            output_path
                        )

                if image_name == SAMPLE_IMAGE:

                    sample_results[kernel_size] = (
                        results
                    )

            # Generate visual comparison
            if image_name == SAMPLE_IMAGE:

                plot_filter_comparison(
                    reference,
                    noisy_image,
                    sample_results,
                    noise_type
                )

        # Gaussian sigma experiment
        sigma_records.extend(
            run_sigma_experiment(
                reference,
                gaussian_noise,
                image_name
            )
        )

        # Laplacian sharpening experiment
        laplacian_records.extend(
            run_laplacian_experiment(
                reference,
                blurred_image,
                image_name
            )
        )

        # Representative timing and boundary tests
        if image_name == SAMPLE_IMAGE:

            print("  Measuring execution time...")

            timing_records.extend(
                run_timing_experiment(
                    gaussian_noise
                )
            )

            run_boundary_experiment(
                reference
            )

        print("  Status: Success")

    # ======================================
    # Convert records to DataFrames
    # ======================================

    evaluation_df = pd.DataFrame(
        evaluation_records
    )

    baseline_df = pd.DataFrame(
        baseline_records
    )

    comparison_df = pd.DataFrame(
        comparison_records
    )

    sigma_df = pd.DataFrame(
        sigma_records
    )

    laplacian_df = pd.DataFrame(
        laplacian_records
    )

    timing_df = pd.DataFrame(
        timing_records
    )

    # ======================================
    # Export detailed CSV files
    # ======================================

    datasets = {

        "spatial_statistics.csv":
            evaluation_df,

        "noise_baseline.csv":
            baseline_df,

        "opencv_comparison.csv":
            comparison_df,

        "sigma_experiment.csv":
            sigma_df,

        "laplacian_experiment.csv":
            laplacian_df,

        "execution_time.csv":
            timing_df
    }

    for file_name, dataframe in datasets.items():

        dataframe.to_csv(
            OUTPUT_DIR / file_name,
            index=False,
            float_format="%.8f"
        )

    # ======================================
    # Calculate average results
    # ======================================

    quality_columns = [
        "MSE",
        "PSNR_dB",
        "SSIM",
        "edge_preservation"
    ]

    summary = (
        evaluation_df.groupby(
            [
                "noise_type",
                "filter",
                "kernel_size"
            ],
            as_index=False
        )[quality_columns]
        .mean()
    )

    baseline_summary = (
        baseline_df.groupby(
            "noise_type",
            as_index=False
        )[quality_columns]
        .mean()
    )

    sigma_summary = (
        sigma_df.groupby(
            "sigma",
            as_index=False
        )[quality_columns]
        .mean()
    )

    laplacian_summary = (
        laplacian_df.groupby(
            [
                "connectivity",
                "alpha"
            ],
            as_index=False
        )[quality_columns]
        .mean()
    )

    comparison_summary = (
        comparison_df.groupby(
            ["filter", "kernel_size"],
            as_index=False
        ).agg(
            average_match_percentage=(
                "match_percentage",
                "mean"
            ),

            maximum_difference=(
                "max_difference",
                "max"
            ),

            average_mse=(
                "mse",
                "mean"
            )
        )
    )

    # ======================================
    # Export summary CSV files
    # ======================================

    summaries = {

        "spatial_summary.csv":
            summary,

        "baseline_summary.csv":
            baseline_summary,

        "sigma_summary.csv":
            sigma_summary,

        "laplacian_summary.csv":
            laplacian_summary,

        "opencv_summary.csv":
            comparison_summary
    }

    for file_name, dataframe in summaries.items():

        dataframe.to_csv(
            OUTPUT_DIR / file_name,
            index=False,
            float_format="%.8f"
        )

    # ======================================
    # Generate charts
    # ======================================

    for noise_type in [
        "gaussian_noise",
        "salt_pepper"
    ]:

        plot_kernel_effects(
            summary,
            noise_type
        )

    plot_sigma_effects(
        sigma_summary
    )

    # ======================================
    # Display experiment summary
    # ======================================

    print("\n" + "=" * 65)
    print("SPATIAL FILTERING SUMMARY")
    print("=" * 65)

    print(
        f"Reference images: {total_images}"
    )

    print(
        f"Filtering records: {len(evaluation_df)}"
    )

    print(
        f"OpenCV comparisons: {len(comparison_df)}"
    )

    print(
        f"Sigma experiments: {len(sigma_df)}"
    )

    print(
        f"Laplacian experiments: {len(laplacian_df)}"
    )

    print(
        f"Timing comparisons: {len(timing_df)}"
    )

    print("\nBaseline Quality:\n")

    print(
        baseline_summary.round(4).to_string(
            index=False
        )
    )

    print("\nAverage Filtering Results:\n")

    print(
        summary.round(4).to_string(
            index=False
        )
    )

    print("\nOpenCV Comparison:\n")

    print(
        comparison_summary.round(6).to_string(
            index=False
        )
    )

    print("\nGaussian Sigma Results:\n")

    print(
        sigma_summary.round(4).to_string(
            index=False
        )
    )

    print("\nLaplacian Results:\n")

    print(
        laplacian_summary.round(4).to_string(
            index=False
        )
    )

    # ======================================
    # Identify best configurations
    # ======================================

    best_psnr = summary.loc[
        summary.groupby(
            "noise_type"
        )["PSNR_dB"].idxmax()
    ]

    best_ssim = summary.loc[
        summary.groupby(
            "noise_type"
        )["SSIM"].idxmax()
    ]

    print("\nBest Filters According to PSNR:\n")

    print(
        best_psnr.round(4).to_string(
            index=False
        )
    )

    print("\nBest Filters According to SSIM:\n")

    print(
        best_ssim.round(4).to_string(
            index=False
        )
    )

    best_psnr.to_csv(
        OUTPUT_DIR / "best_filters_psnr.csv",
        index=False,
        float_format="%.8f"
    )

    best_ssim.to_csv(
        OUTPUT_DIR / "best_filters_ssim.csv",
        index=False,
        float_format="%.8f"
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

    # Run validation tests
    test_spatial_filters()

    # Run experiments
    run_experiments()

    print("\n" + "=" * 65)

    print(
        "SPATIAL FILTERING EXPERIMENT "
        "COMPLETED SUCCESSFULLY"
    )

    print("=" * 65)

    print(
        f"Results directory: {OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()