from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.image_io import (
    load_image,
    save_image,
    to_grayscale
)

from src.intensity import (
    gamma_correction,
    contrast_stretching,
    negative_transformation,
    log_transformation
)

from src.analysis import (
    get_image_statistics,
    calculate_histogram
)


# ==========================================
# Project directories
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

CLEAN_DIR = ROOT / "dataset/development/clean"

SYNTHETIC_DIR = ROOT / "dataset/development/synthetic"

OUTPUT_DIR = ROOT / "results/intensity"

IMAGES_DIR = OUTPUT_DIR / "images"

FIGURES_DIR = OUTPUT_DIR / "figures"


# ==========================================
# Experiment parameters
# ==========================================

GAMMA_VALUES = [
    0.3,
    0.5,
    0.7,
    1.0,
    1.5,
    2.0,
    3.0
]

SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff"
}

SAMPLE_IMAGE = "001_001"


# ==========================================
# Generate low contrast image
# ==========================================

def generate_low_contrast(
    image: np.ndarray,
    minimum: int = 80,
    maximum: int = 160
) -> np.ndarray:
    """
    Simulate low contrast by compressing
    the intensity range.
    """

    if not 0 <= minimum < maximum <= 255:
        raise ValueError(
            "Invalid intensity range."
        )

    image_float = image.astype(np.float64)

    low_contrast = (
        (image_float / 255.0)
        * (maximum - minimum)
        + minimum
    )

    return np.clip(
        np.rint(low_contrast),
        0,
        255
    ).astype(np.uint8)


# ==========================================
# Apply intensity transformations
# ==========================================

def apply_transformations(
    image: np.ndarray
) -> dict:
    """
    Apply multiple intensity transformations
    independently to the same input image.
    """

    results = {
        "Input": image.copy()
    }

    # Gamma correction
    for gamma in GAMMA_VALUES:

        results[f"Gamma {gamma}"] = (
            gamma_correction(
                image,
                gamma=gamma
            )
        )

    # Contrast stretching
    results["Contrast Stretching"] = (
        contrast_stretching(image)
    )

    # Negative transformation
    results["Negative"] = (
        negative_transformation(image)
    )

    # Log transformation
    results["Log Transformation"] = (
        log_transformation(image)
    )

    return results


# ==========================================
# Calculate evaluation metrics
# ==========================================

def calculate_mse(
    reference: np.ndarray,
    processed: np.ndarray
) -> float:
    """
    Calculate Mean Squared Error.
    """

    if reference.shape != processed.shape:
        raise ValueError(
            "Images must have the same dimensions."
        )

    reference = reference.astype(np.float64)

    processed = processed.astype(np.float64)

    difference = reference - processed

    return float(
        np.mean(difference ** 2)
    )


def calculate_psnr(mse: float) -> float:
    """
    Calculate Peak Signal-to-Noise Ratio
    for an 8-bit image.
    """

    if mse < 0:
        raise ValueError(
            "MSE cannot be negative."
        )

    if mse == 0:
        return float("inf")

    return float(
        10 * np.log10((255.0 ** 2) / mse)
    )


# ==========================================
# Save transformed images
# ==========================================

def save_transformed_images(
    results: dict,
    degradation_name: str,
    image_name: str
) -> None:
    """
    Save individual transformed images.
    """

    directory = (
        IMAGES_DIR / degradation_name / image_name
    )

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    for method, image in results.items():

        file_name = (
            method.lower()
            .replace(" ", "_")
            .replace(".", "_")
        )

        output_path = (
            directory / f"{file_name}.png"
        )

        save_image(image, output_path)


# ==========================================
# Plot gamma comparison
# ==========================================

def plot_gamma_comparison(
    results: dict,
    degradation_name: str
) -> None:
    """
    Compare different gamma values visually.
    """

    fig, axes = plt.subplots(
        2,
        4,
        figsize=(20, 10)
    )

    fig.suptitle(
        f"Gamma Correction - {degradation_name}",
        fontsize=18,
        fontweight="bold"
    )

    axes = axes.flatten()

    # Display input image
    axes[0].imshow(
        results["Input"],
        cmap="gray",
        vmin=0,
        vmax=255
    )

    axes[0].set_title("Input Image")
    axes[0].axis("off")

    # Display gamma-corrected images
    for index, gamma in enumerate(
        GAMMA_VALUES,
        start=1
    ):

        image = results[f"Gamma {gamma}"]

        axes[index].imshow(
            image,
            cmap="gray",
            vmin=0,
            vmax=255
        )

        axes[index].set_title(
            f"Gamma = {gamma}"
        )

        axes[index].axis("off")

    fig.tight_layout()

    output_path = (
        FIGURES_DIR /
        f"{degradation_name}_gamma_comparison.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# Plot transformation comparison
# ==========================================

def plot_transformation_comparison(
    reference: np.ndarray,
    results: dict,
    degradation_name: str
) -> None:
    """
    Compare the clean reference, degraded input,
    and selected intensity transformations.
    """

    selected_images = {
        "Clean Reference": reference,
        "Degraded Input": results["Input"],
        "Gamma 0.5": results["Gamma 0.5"],
        "Contrast Stretching":
            results["Contrast Stretching"],
        "Negative": results["Negative"],
        "Log Transformation":
            results["Log Transformation"]
    }

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(18, 10)
    )

    fig.suptitle(
        f"Intensity Transformations - {degradation_name}",
        fontsize=18,
        fontweight="bold"
    )

    axes = axes.flatten()

    for axis, (name, image) in zip(
        axes,
        selected_images.items()
    ):

        axis.imshow(
            image,
            cmap="gray",
            vmin=0,
            vmax=255
        )

        axis.set_title(name, fontsize=13)

        axis.axis("off")

    fig.tight_layout()

    output_path = (
        FIGURES_DIR /
        f"{degradation_name}_transformations.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# Plot histogram comparison
# ==========================================

def plot_histogram_comparison(
    reference: np.ndarray,
    results: dict,
    degradation_name: str
) -> None:
    """
    Compare histograms before and after
    intensity transformations.
    """

    selected_images = {
        "Clean Reference": reference,
        "Degraded Input": results["Input"],
        "Gamma 0.5": results["Gamma 0.5"],
        "Contrast Stretching":
            results["Contrast Stretching"],
        "Negative": results["Negative"],
        "Log Transformation":
            results["Log Transformation"]
    }

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(18, 10),
        sharex=True,
        sharey=True
    )

    fig.suptitle(
        f"Histogram Comparison - {degradation_name}",
        fontsize=18,
        fontweight="bold"
    )

    axes = axes.flatten()

    for axis, (name, image) in zip(
        axes,
        selected_images.items()
    ):

        histogram = calculate_histogram(image)

        axis.bar(
            np.arange(256),
            histogram,
            width=1.0,
            color="steelblue"
        )

        axis.set_title(name)

        axis.set_xlabel("Intensity Level")

        axis.set_ylabel("Number of Pixels")

        axis.set_xlim(0, 255)

        axis.grid(
            True,
            linestyle="--",
            alpha=0.3
        )

    fig.tight_layout()

    output_path = (
        FIGURES_DIR /
        f"{degradation_name}_histograms.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# Plot gamma transformation curves
# ==========================================

def plot_gamma_curves() -> None:
    """
    Demonstrate the relationship between
    input and output intensity values.
    """

    input_values = np.linspace(
        0,
        1,
        256
    )

    fig, ax = plt.subplots(
        figsize=(10, 7)
    )

    for gamma in GAMMA_VALUES:

        output_values = np.power(
            input_values,
            gamma
        )

        ax.plot(
            input_values,
            output_values,
            label=f"Gamma = {gamma}",
            linewidth=2
        )

    ax.set_title(
        "Power-Law Transformation Curves",
        fontsize=16,
        fontweight="bold"
    )

    ax.set_xlabel("Normalized Input Intensity (r)")

    ax.set_ylabel("Normalized Output Intensity (s)")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.legend()

    ax.grid(
        True,
        linestyle="--",
        alpha=0.4
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "gamma_curves.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# Validate transformation algorithms
# ==========================================

def test_transformations() -> None:
    """
    Validate intensity transformations
    using known mathematical results.
    """

    print("\n" + "=" * 60)
    print("INTENSITY TRANSFORMATION TESTS")
    print("=" * 60)

    image = np.array(
        [
            [0, 64, 128],
            [150, 200, 255]
        ],
        dtype=np.uint8
    )

    # Test 1: Identity gamma
    result = gamma_correction(
        image,
        gamma=1.0
    )

    assert np.array_equal(result, image)

    print("Test 1 - Gamma identity: PASSED")

    # Test 2: Gamma less than one
    result = gamma_correction(
        image,
        gamma=0.5
    )

    assert result[0, 1] == 128

    print("Test 2 - Gamma brightening: PASSED")

    # Test 3: Gamma greater than one
    result = gamma_correction(
        image,
        gamma=2.0
    )

    assert result[0, 1] == 16

    print("Test 3 - Gamma darkening: PASSED")

    # Test 4: Contrast stretching
    low_contrast = np.array(
        [
            [80, 100],
            [120, 160]
        ],
        dtype=np.uint8
    )

    stretched = contrast_stretching(
        low_contrast
    )

    assert stretched.min() == 0

    assert stretched.max() == 255

    assert stretched[1, 0] == 128

    print("Test 4 - Contrast stretching: PASSED")

    # Test 5: Constant image
    constant_image = np.full(
        (5, 5),
        100,
        dtype=np.uint8
    )

    result = contrast_stretching(
        constant_image
    )

    assert np.array_equal(
        result,
        constant_image
    )

    print("Test 5 - Constant image: PASSED")

    # Test 6: Negative transformation
    result = negative_transformation(image)

    assert result[0, 0] == 255
    assert result[1, 2] == 0
    assert result[0, 1] == 191

    print("Test 6 - Negative transformation: PASSED")

    # Test 7: Double negative
    result = negative_transformation(
        negative_transformation(image)
    )

    assert np.array_equal(result, image)

    print("Test 7 - Double negative: PASSED")

    # Test 8: Log transformation
    result = log_transformation(image)

    assert result[0, 0] == 0

    assert result[1, 2] == 255

    assert result[0, 1] > 64

    print("Test 8 - Log transformation: PASSED")

    # Test 9: Invalid gamma
    try:

        gamma_correction(image, gamma=-1)

    except ValueError:

        print("Test 9 - Invalid gamma: PASSED")

    else:

        raise AssertionError(
            "Negative gamma was accepted."
        )

    # Test 10: Invalid contrast range
    try:

        contrast_stretching(
            image,
            output_min=200,
            output_max=100
        )

    except ValueError:

        print("Test 10 - Invalid contrast range: PASSED")

    else:

        raise AssertionError(
            "Invalid contrast range was accepted."
        )

    print("\nAll 10 transformation tests passed!")


# ==========================================
# Run controlled experiments
# ==========================================

def run_experiments() -> None:
    """
    Apply intensity transformations to all
    clean development images.
    """

    image_files = sorted(
        path for path in CLEAN_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not image_files:
        raise FileNotFoundError(
            "No clean images found."
        )

    statistics_list = []

    total_images = len(image_files)

    print("\n" + "=" * 60)
    print("INTENSITY TRANSFORMATION EXPERIMENT")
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

        # Load clean reference image
        reference = to_grayscale(
            load_image(image_path)
        )

        # Generate controlled low contrast
        low_contrast = generate_low_contrast(
            reference,
            minimum=80,
            maximum=160
        )

        # Load previously generated uneven illumination
        uneven_path = (
            SYNTHETIC_DIR /
            f"{image_name}_uneven_illumination.png"
        )

        uneven_illumination = to_grayscale(
            load_image(uneven_path)
        )

        # Define degradation cases
        degradation_cases = {
            "low_contrast": low_contrast,

            "uneven_illumination":
                uneven_illumination
        }

        for degradation_name, degraded_image in (
            degradation_cases.items()
        ):

            print(
                f"Analyzing: {degradation_name}"
            )

            results = apply_transformations(
                degraded_image
            )

            # Calculate statistics and quality metrics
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

                statistics_list.append(
                    {
                        "image_name": image_name,

                        "degradation": degradation_name,

                        "method": method,

                        "min_intensity":
                            statistics["min_intensity"],

                        "max_intensity":
                            statistics["max_intensity"],

                        "intensity_range":
                            statistics["intensity_range"],

                        "mean_intensity":
                            statistics["mean_intensity"],

                        "median_intensity":
                            statistics["median_intensity"],

                        "standard_deviation":
                            statistics["standard_deviation"],

                        "variance":
                            statistics["variance"],

                        "MSE": mse,

                        "PSNR_dB": psnr
                    }
                )

            # Save representative visual results
            if image_name == SAMPLE_IMAGE:

                save_transformed_images(
                    results,
                    degradation_name,
                    image_name
                )

                plot_gamma_comparison(
                    results,
                    degradation_name
                )

                plot_transformation_comparison(
                    reference,
                    results,
                    degradation_name
                )

                plot_histogram_comparison(
                    reference,
                    results,
                    degradation_name
                )

        print("Status: Success")

    # Save detailed statistics
    dataframe = pd.DataFrame(statistics_list)

    dataframe.to_csv(
        OUTPUT_DIR / "intensity_statistics.csv",
        index=False,
        float_format="%.4f"
    )

    # Calculate average results
    summary = (
        dataframe.groupby(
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
        OUTPUT_DIR / "intensity_summary.csv",
        index=False,
        float_format="%.4f"
    )

    # Display results
    print("\n" + "=" * 60)
    print("EXPERIMENT SUMMARY")
    print("=" * 60)

    print(f"Reference images: {total_images}")

    print("Degradation types: 2")

    print(f"Gamma values: {len(GAMMA_VALUES)}")

    print(
        "Total evaluation records:",
        len(dataframe)
    )

    print("\nAverage quality metrics:")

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

    # Validate algorithms
    test_transformations()

    # Generate mathematical curves
    plot_gamma_curves()

    # Run experiments
    run_experiments()

    print("\n" + "=" * 60)

    print(
        "INTENSITY EXPERIMENT COMPLETED SUCCESSFULLY"
    )

    print("=" * 60)

    print(f"Results directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()