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

from src.frequency import (
    compute_fft,
    compute_ifft,
    magnitude_spectrum,
    phase_spectrum,
    normalize_for_display,
    create_distance_matrix,
    create_frequency_filter,
    apply_frequency_mask,
    apply_frequency_filter,
    frequency_smoothing,
    frequency_edges,
    frequency_sharpening,
    verify_fft_reconstruction
)

from src.spatial import (
    mean_filter,
    median_filter,
    gaussian_filter
)

from experiments.experiment_04_spatial import (
    evaluate_image
)


# ==========================================
# Project directories
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

CLEAN_DIR = ROOT / "dataset/development/clean"

SYNTHETIC_DIR = ROOT / "dataset/development/synthetic"

OUTPUT_DIR = ROOT / "results/frequency"

IMAGES_DIR = OUTPUT_DIR / "images"

FIGURES_DIR = OUTPUT_DIR / "figures"

SPECTRUM_DIR = OUTPUT_DIR / "spectrums"


# ==========================================
# Experiment parameters
# ==========================================

SAMPLE_IMAGE = "001_001"

CUTOFF_VALUES = [
    10,
    30,
    50,
    100,
    150
]

BUTTERWORTH_ORDERS = [
    1,
    2,
    4,
    8
]

ALPHA_VALUES = [
    0.5,
    1.0,
    1.5,
    2.0
]

DEFAULT_CUTOFF = 50

DEFAULT_ORDER = 2

TIMING_REPEATS = 3

LOW_PASS_FILTERS = [
    "ideal_low",
    "gaussian_low",
    "butterworth_low"
]

HIGH_PASS_FILTERS = [
    "ideal_high",
    "gaussian_high",
    "butterworth_high"
]

SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff"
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

    # Warm-up execution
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
# Frequency domain validation tests
# ==========================================

def test_frequency_filters():

    print("\n" + "=" * 65)
    print("FREQUENCY DOMAIN VALIDATION TESTS")
    print("=" * 65)

    rng = np.random.default_rng(42)

    image = rng.integers(
        0,
        256,
        size=(64, 64),
        dtype=np.uint8
    )

    constant_image = np.full(
        (64, 64),
        120,
        dtype=np.uint8
    )

    shape = image.shape

    center = (
        shape[0] // 2,
        shape[1] // 2
    )

    # Test 1: FFT dimensions
    spectrum = compute_fft(image)

    assert spectrum.shape == image.shape

    print("Test 1 - FFT dimensions: PASSED")

    # Test 2: Complex spectrum
    assert np.iscomplexobj(spectrum)

    print("Test 2 - Complex spectrum: PASSED")

    # Test 3: FFT reconstruction
    reconstructed = compute_ifft(spectrum)

    assert np.allclose(
        reconstructed,
        image,
        atol=1e-8
    )

    print("Test 3 - FFT reconstruction: PASSED")

    # Test 4: Reconstruction verification
    verification = verify_fft_reconstruction(
        image
    )

    assert verification["identical_after_rounding"]

    print("Test 4 - Reconstruction verification: PASSED")

    # Test 5: Distance matrix center
    distance = create_distance_matrix(shape)

    assert distance[center] == 0

    print("Test 5 - Distance center: PASSED")

    # Test 6: Distance matrix dimensions
    assert distance.shape == shape

    print("Test 6 - Distance dimensions: PASSED")

    # Test 7: Ideal low-pass filter
    ideal_low = create_frequency_filter(
        shape,
        "ideal_low",
        10
    )

    assert ideal_low[center] == 1
    assert ideal_low[0, 0] == 0

    print("Test 7 - Ideal low-pass: PASSED")

    # Test 8: Ideal high-pass filter
    ideal_high = create_frequency_filter(
        shape,
        "ideal_high",
        10
    )

    assert ideal_high[center] == 0
    assert ideal_high[0, 0] == 1

    print("Test 8 - Ideal high-pass: PASSED")

    # Test 9: Complementary filters
    for filter_name in [
        "ideal",
        "gaussian",
        "butterworth"
    ]:

        low = create_frequency_filter(
            shape,
            f"{filter_name}_low",
            10
        )

        high = create_frequency_filter(
            shape,
            f"{filter_name}_high",
            10
        )

        assert np.allclose(
            low + high,
            1.0
        )

    print("Test 9 - Complementary filters: PASSED")

    # Test 10: Gaussian center
    gaussian_mask = create_frequency_filter(
        shape,
        "gaussian_low",
        10
    )

    assert np.isclose(
        gaussian_mask[center],
        1.0
    )

    print("Test 10 - Gaussian center: PASSED")

    # Test 11: Butterworth cutoff value
    butterworth = create_frequency_filter(
        shape,
        "butterworth_low",
        cutoff=10,
        order=2
    )

    assert np.isclose(
        butterworth[32, 42],
        0.5
    )

    print("Test 11 - Butterworth cutoff: PASSED")

    # Test 12: Constant image smoothing
    for filter_type in LOW_PASS_FILTERS:

        result = frequency_smoothing(
            constant_image,
            filter_type,
            cutoff=10
        )

        assert np.array_equal(
            result,
            constant_image
        )

    print("Test 12 - Constant image smoothing: PASSED")

    # Test 13: Constant image high-pass
    for filter_type in HIGH_PASS_FILTERS:

        result = apply_frequency_filter(
            constant_image,
            filter_type,
            cutoff=10
        )

        assert np.allclose(
            result,
            0,
            atol=1e-8
        )

    print("Test 13 - Constant high-pass: PASSED")

    # Test 14: Identity frequency mask
    identity_mask = np.ones(shape)

    identity_spectrum = apply_frequency_mask(
        spectrum,
        identity_mask
    )

    result = compute_ifft(identity_spectrum)

    assert np.allclose(
        result,
        image,
        atol=1e-8
    )

    print("Test 14 - Identity mask: PASSED")

    # Test 15: Zero frequency mask
    zero_mask = np.zeros(shape)

    zero_spectrum = apply_frequency_mask(
        spectrum,
        zero_mask
    )

    assert np.allclose(
        compute_ifft(zero_spectrum),
        0
    )

    print("Test 15 - Zero mask: PASSED")

    # Test 16: Magnitude spectrum
    magnitude = magnitude_spectrum(
        spectrum
    )

    assert magnitude.shape == shape

    assert magnitude.dtype == np.uint8

    print("Test 16 - Magnitude spectrum: PASSED")

    # Test 17: Phase spectrum
    phase = phase_spectrum(spectrum)

    assert np.all(phase >= -np.pi)

    assert np.all(phase <= np.pi)

    print("Test 17 - Phase spectrum: PASSED")

    # Test 18: Sharpening identity
    sharpened = frequency_sharpening(
        image,
        alpha=0
    )

    assert np.array_equal(
        sharpened,
        image
    )

    print("Test 18 - Sharpening identity: PASSED")

    # Test 19: Padding dimensions
    padded_result = frequency_smoothing(
        image,
        cutoff=10,
        padding=10
    )

    assert padded_result.shape == shape

    print("Test 19 - Padding dimensions: PASSED")

    # Test 20: Invalid cutoff
    try:

        create_frequency_filter(
            shape,
            "gaussian_low",
            cutoff=-10
        )

    except ValueError:

        print("Test 20 - Invalid cutoff: PASSED")

    else:

        raise AssertionError(
            "Negative cutoff was accepted."
        )

    # Test 21: Invalid Butterworth order
    try:

        create_frequency_filter(
            shape,
            "butterworth_low",
            cutoff=10,
            order=0
        )

    except ValueError:

        print("Test 21 - Invalid order: PASSED")

    else:

        raise AssertionError(
            "Invalid order was accepted."
        )

    # Test 22: Invalid filter selection
    try:

        create_frequency_filter(
            shape,
            "unknown_filter",
            cutoff=10
        )

    except ValueError:

        print("Test 22 - Invalid filter: PASSED")

    else:

        raise AssertionError(
            "Unknown filter was accepted."
        )

    # Test 23: Odd image dimensions
    odd_image = image[:63, :61]

    reconstructed = compute_ifft(
        compute_fft(odd_image)
    )

    assert np.allclose(
        reconstructed,
        odd_image,
        atol=1e-8
    )

    print("Test 23 - Odd dimensions: PASSED")

    # Test 24: Low-pass and high-pass reconstruction
    low_result = apply_frequency_filter(
        image,
        "gaussian_low",
        cutoff=10
    )

    high_result = apply_frequency_filter(
        image,
        "gaussian_high",
        cutoff=10
    )

    assert np.allclose(
        low_result + high_result,
        image,
        atol=1e-8
    )

    print("Test 24 - Complementary reconstruction: PASSED")

    # Test 25: Mask value range
    for filter_type in (
        LOW_PASS_FILTERS + HIGH_PASS_FILTERS
    ):

        mask = create_frequency_filter(
            shape,
            filter_type,
            cutoff=10
        )

        assert np.all(mask >= 0)

        assert np.all(mask <= 1)

    print("Test 25 - Mask range: PASSED")

    print("\nAll 25 frequency tests passed!")


# ==========================================
# FFT spectrum visualization
# ==========================================

def plot_fft_analysis(
    image: np.ndarray
) -> None:

    spectrum = compute_fft(image)

    magnitude = magnitude_spectrum(
        spectrum
    )

    phase = phase_spectrum(spectrum)

    phase_display = normalize_for_display(
        phase
    )

    reconstructed = compute_ifft(
        spectrum
    )

    reconstructed = np.clip(
        np.rint(reconstructed),
        0,
        255
    ).astype(np.uint8)

    save_image(
        magnitude,
        SPECTRUM_DIR / "magnitude_spectrum.png"
    )

    save_image(
        phase_display,
        SPECTRUM_DIR / "phase_spectrum.png"
    )

    save_image(
        reconstructed,
        SPECTRUM_DIR / "reconstructed_image.png"
    )

    images = {
        "Original Image": image,

        "Centered Magnitude Spectrum":
            magnitude,

        "Phase Spectrum":
            phase_display,

        "Reconstructed Image":
            reconstructed
    }

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(15, 11)
    )

    fig.suptitle(
        "Fourier Transform Analysis",
        fontsize=18,
        fontweight="bold"
    )

    for axis, (name, result) in zip(
        axes.flatten(),
        images.items()
    ):

        axis.imshow(
            result,
            cmap="gray",
            vmin=0,
            vmax=255
        )

        axis.set_title(name)

        axis.axis("off")

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "fft_analysis.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# Visualize frequency masks
# ==========================================

def plot_frequency_masks() -> None:

    shape = (512, 512)

    filters = (
        LOW_PASS_FILTERS + HIGH_PASS_FILTERS
    )

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(15, 10)
    )

    fig.suptitle(
        "Frequency Domain Filter Masks",
        fontsize=18,
        fontweight="bold"
    )

    for axis, filter_type in zip(
        axes.flatten(),
        filters
    ):

        mask = create_frequency_filter(
            shape,
            filter_type,
            cutoff=DEFAULT_CUTOFF,
            order=DEFAULT_ORDER
        )

        axis.imshow(
            mask,
            cmap="gray",
            vmin=0,
            vmax=1
        )

        axis.set_title(
            filter_type.replace(
                "_",
                " "
            ).title()
        )

        axis.axis("off")

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "frequency_masks.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# Plot filter transfer functions
# ==========================================

def plot_transfer_functions() -> None:

    distance = np.linspace(
        0,
        200,
        1000
    )

    cutoff = DEFAULT_CUTOFF

    ideal = (
        distance <= cutoff
    ).astype(np.float64)

    gaussian = np.exp(
        -(distance ** 2)
        / (2 * cutoff ** 2)
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(16, 6)
    )

    for axis, high_pass in zip(
        axes,
        [False, True]
    ):

        ideal_response = (
            1 - ideal if high_pass else ideal
        )

        gaussian_response = (
            1 - gaussian if high_pass else gaussian
        )

        axis.plot(
            distance,
            ideal_response,
            label="Ideal",
            linewidth=2
        )

        axis.plot(
            distance,
            gaussian_response,
            label="Gaussian",
            linewidth=2
        )

        for order in BUTTERWORTH_ORDERS:

            butterworth = 1 / (
                1 + (distance / cutoff) ** (2 * order)
            )

            if high_pass:

                butterworth = 1 - butterworth

            axis.plot(
                distance,
                butterworth,
                label=f"Butterworth n={order}"
            )

        axis.axvline(
            cutoff,
            color="black",
            linestyle="--",
            alpha=0.5
        )

        axis.set_title(
            "High-Pass Filters"
            if high_pass
            else "Low-Pass Filters"
        )

        axis.set_xlabel("Frequency Distance")

        axis.set_ylabel("Filter Response")

        axis.set_ylim(-0.05, 1.05)

        axis.grid(
            True,
            linestyle="--",
            alpha=0.3
        )

        axis.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "transfer_functions.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# Display frequency filtering stages
# ==========================================

def plot_filtering_stages(
    image: np.ndarray
) -> None:

    spectrum = compute_fft(image)

    mask = create_frequency_filter(
        image.shape,
        "gaussian_low",
        cutoff=DEFAULT_CUTOFF
    )

    filtered_spectrum = apply_frequency_mask(
        spectrum,
        mask
    )

    result = compute_ifft(
        filtered_spectrum
    )

    result = np.clip(
        np.rint(result),
        0,
        255
    ).astype(np.uint8)

    # Use a common spectrum display scale
    original_log = np.log1p(
        np.abs(spectrum)
    )

    filtered_log = np.log1p(
        np.abs(filtered_spectrum)
    )

    spectrum_max = max(
        original_log.max(),
        filtered_log.max(),
        1e-10
    )

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(18, 10)
    )

    axes[0, 0].imshow(
        image,
        cmap="gray",
        vmin=0,
        vmax=255
    )

    axes[0, 0].set_title("Noisy Image")

    axes[0, 1].imshow(
        original_log,
        cmap="gray",
        vmin=0,
        vmax=spectrum_max
    )

    axes[0, 1].set_title(
        "Centered Magnitude Spectrum"
    )

    axes[0, 2].imshow(
        mask,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[0, 2].set_title(
        "Gaussian Low-Pass Mask"
    )

    axes[1, 0].imshow(
        filtered_log,
        cmap="gray",
        vmin=0,
        vmax=spectrum_max
    )

    axes[1, 0].set_title(
        "Filtered Magnitude Spectrum"
    )

    axes[1, 1].imshow(
        result,
        cmap="gray",
        vmin=0,
        vmax=255
    )

    axes[1, 1].set_title("Filtered Image")

    difference = np.abs(
        image.astype(np.float64)
        - result.astype(np.float64)
    )

    axes[1, 2].imshow(
        difference,
        cmap="gray",
        vmin=0,
        vmax=255
    )

    axes[1, 2].set_title("Absolute Difference")

    for axis in axes.flatten():

        axis.axis("off")

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "frequency_filtering_stages.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# Cutoff frequency comparison
# ==========================================

def plot_cutoff_comparison(
    image: np.ndarray,
    noise_type: str
) -> None:

    fig, axes = plt.subplots(
        3,
        len(CUTOFF_VALUES),
        figsize=(24, 13)
    )

    fig.suptitle(
        f"Cutoff Frequency Comparison - {noise_type}",
        fontsize=18,
        fontweight="bold"
    )

    for row, filter_type in enumerate(
        LOW_PASS_FILTERS
    ):

        for col, cutoff in enumerate(
            CUTOFF_VALUES
        ):

            filtered = frequency_smoothing(
                image,
                filter_type=filter_type,
                cutoff=cutoff,
                order=DEFAULT_ORDER
            )

            axes[row, col].imshow(
                filtered,
                cmap="gray",
                vmin=0,
                vmax=255
            )

            axes[row, col].set_title(
                f"{filter_type}\n"
                f"D0 = {cutoff}"
            )

            axes[row, col].axis("off")

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR /
        f"{noise_type}_cutoff_comparison.png",
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# High-pass filter visualization
# ==========================================

def plot_high_pass_comparison(
    image: np.ndarray
) -> None:

    fig, axes = plt.subplots(
        3,
        3,
        figsize=(17, 15)
    )

    for row, filter_type in enumerate(
        HIGH_PASS_FILTERS
    ):

        mask = create_frequency_filter(
            image.shape,
            filter_type,
            cutoff=DEFAULT_CUTOFF,
            order=DEFAULT_ORDER
        )

        edges = frequency_edges(
            image,
            filter_type=filter_type,
            cutoff=DEFAULT_CUTOFF,
            order=DEFAULT_ORDER
        )

        sharpened = frequency_sharpening(
            image,
            filter_type=filter_type,
            cutoff=DEFAULT_CUTOFF,
            alpha=1.0,
            order=DEFAULT_ORDER
        )

        save_image(
            edges,
            IMAGES_DIR /
            "high_pass" /
            f"{filter_type}_edges.png"
        )

        save_image(
            sharpened,
            IMAGES_DIR /
            "high_pass" /
            f"{filter_type}_sharpened.png"
        )

        axes[row, 0].imshow(
            mask,
            cmap="gray",
            vmin=0,
            vmax=1
        )

        axes[row, 0].set_title(
            f"{filter_type} Mask"
        )

        axes[row, 1].imshow(
            edges,
            cmap="gray",
            vmin=0,
            vmax=255
        )

        axes[row, 1].set_title(
            "High-Frequency Details"
        )

        axes[row, 2].imshow(
            sharpened,
            cmap="gray",
            vmin=0,
            vmax=255
        )

        axes[row, 2].set_title(
            "Sharpened Image"
        )

    for axis in axes.flatten():

        axis.axis("off")

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "high_pass_comparison.png",
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# Ringing artifact experiment
# ==========================================

def run_ringing_experiment() -> None:
    """
    Analyze ringing using a synthetic
    step-edge image.

    Unclipped floating-point values are used
    to measure overshoot and undershoot.
    """

    image = np.zeros(
        (256, 512),
        dtype=np.uint8
    )

    # Create a sharp vertical edge
    image[:, 256:] = 255

    filter_configs = [
        ("ideal_low", 2),
        ("gaussian_low", 2),
        ("butterworth_low", 1),
        ("butterworth_low", 2),
        ("butterworth_low", 4),
        ("butterworth_low", 8)
    ]

    records = []

    start_col = 196

    end_col = 316

    fig, axis = plt.subplots(
        figsize=(14, 7)
    )

    positions = np.arange(
        start_col,
        end_col
    ) - 256

    axis.plot(
        positions,
        image[128, start_col:end_col],
        color="black",
        linestyle="--",
        linewidth=2,
        label="Original Step Edge"
    )

    for filter_type, order in filter_configs:

        filtered = apply_frequency_filter(
            image,
            filter_type=filter_type,
            cutoff=30,
            order=order
        )

        profile = filtered[
            128,
            start_col:end_col
        ]

        overshoot = max(
            0.0,
            float(profile.max()) - 255.0
        )

        undershoot = max(
            0.0,
            -float(profile.min())
        )

        ringing_percentage = (
            max(overshoot, undershoot)
            / 255.0
        ) * 100

        if filter_type == "butterworth_low":

            label = f"Butterworth n={order}"

        else:

            label = filter_type

        records.append(
            {
                "filter": filter_type,

                "order":
                    order
                    if filter_type == "butterworth_low"
                    else None,

                "cutoff": 30,

                "overshoot": overshoot,

                "undershoot": undershoot,

                "ringing_percentage":
                    ringing_percentage
            }
        )

        axis.plot(
            positions,
            profile,
            label=label,
            linewidth=1.8
        )

    axis.set_title(
        "Ringing Artifacts Around a Sharp Edge",
        fontsize=16
    )

    axis.set_xlabel(
        "Distance from Edge (Pixels)"
    )

    axis.set_ylabel("Intensity")

    axis.grid(
        True,
        linestyle="--",
        alpha=0.4
    )

    axis.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "ringing_analysis.png",
        dpi=250,
        bbox_inches="tight"
    )

    plt.close(fig)

    dataframe = pd.DataFrame(records)

    dataframe.to_csv(
        OUTPUT_DIR / "ringing_analysis.csv",
        index=False,
        float_format="%.8f"
    )

    print("\nRinging Experiment:\n")

    print(
        dataframe.round(4).to_string(
            index=False
        )
    )


# ==========================================
# Butterworth order experiment
# ==========================================

def run_order_experiment(
    reference: np.ndarray,
    noisy_image: np.ndarray,
    image_name: str
) -> list:

    records = []

    for order in BUTTERWORTH_ORDERS:

        filtered = frequency_smoothing(
            noisy_image,
            filter_type="butterworth_low",
            cutoff=DEFAULT_CUTOFF,
            order=order
        )

        metrics = evaluate_image(
            reference,
            filtered
        )

        records.append(
            {
                "image_name": image_name,

                "order": order,

                "cutoff": DEFAULT_CUTOFF,

                **metrics
            }
        )

        if image_name == SAMPLE_IMAGE:

            save_image(
                filtered,
                IMAGES_DIR /
                "butterworth_order" /
                f"order_{order}.png"
            )

    return records


# ==========================================
# Frequency sharpening experiment
# ==========================================

def run_sharpening_experiment(
    reference: np.ndarray,
    blurred_image: np.ndarray,
    image_name: str
) -> list:

    records = []

    for filter_type in HIGH_PASS_FILTERS:

        for alpha in ALPHA_VALUES:

            sharpened = frequency_sharpening(
                blurred_image,
                filter_type=filter_type,
                cutoff=DEFAULT_CUTOFF,
                alpha=alpha,
                order=DEFAULT_ORDER
            )

            metrics = evaluate_image(
                reference,
                sharpened
            )

            records.append(
                {
                    "image_name": image_name,

                    "filter": filter_type,

                    "cutoff": DEFAULT_CUTOFF,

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
                    "sharpening" /
                    f"{filter_type}_alpha_{alpha_name}.png"
                )

    return records


# ==========================================
# Execution time comparison
# ==========================================

def run_timing_experiment(
    image: np.ndarray
) -> list:

    records = []

    spatial_filters = {

        "Mean 3x3": (
            mean_filter,
            {"kernel_size": 3}
        ),

        "Median 3x3": (
            median_filter,
            {"kernel_size": 3}
        ),

        "Gaussian 3x3": (
            gaussian_filter,
            {
                "kernel_size": 3,
                "sigma": 1.5
            }
        ),

        "Gaussian 9x9": (
            gaussian_filter,
            {
                "kernel_size": 9,
                "sigma": 1.0
            }
        )
    }

    for name, (
        function,
        parameters
    ) in spatial_filters.items():

        execution_time = measure_execution_time(
            function,
            image,
            **parameters
        )

        records.append(
            {
                "domain": "Spatial",
                "filter": name,
                "cutoff": None,
                "execution_time_ms": execution_time
            }
        )

    for filter_type in LOW_PASS_FILTERS:

        for cutoff in CUTOFF_VALUES:

            execution_time = measure_execution_time(
                frequency_smoothing,
                image,
                filter_type=filter_type,
                cutoff=cutoff,
                order=DEFAULT_ORDER
            )

            records.append(
                {
                    "domain": "Frequency",

                    "filter": filter_type,

                    "cutoff": cutoff,

                    "execution_time_ms":
                        execution_time
                }
            )

    return records


# ==========================================
# Spatial vs frequency domain comparison
# ==========================================

def run_spatial_comparison(
    reference: np.ndarray,
    noisy_image: np.ndarray,
    image_name: str,
    noise_type: str
) -> list:

    records = []

    results = {

        "Noisy Input":
            noisy_image,

        "Mean 3x3":
            mean_filter(
                noisy_image,
                kernel_size=3
            ),

        "Median 3x3":
            median_filter(
                noisy_image,
                kernel_size=3
            ),

        "Gaussian 3x3":
            gaussian_filter(
                noisy_image,
                kernel_size=3,
                sigma=1.5
            ),

        "Gaussian 9x9":
            gaussian_filter(
                noisy_image,
                kernel_size=9,
                sigma=1.0
            )
    }

    for method, result in results.items():

        metrics = evaluate_image(
            reference,
            result
        )

        domain = (
            "Baseline"
            if method == "Noisy Input"
            else "Spatial"
        )

        records.append(
            {
                "image_name": image_name,

                "noise_type": noise_type,

                "domain": domain,

                "filter": method,

                "cutoff": None,

                **metrics
            }
        )

    return records


# ==========================================
# Plot quality metrics vs cutoff
# ==========================================

def plot_cutoff_effects(
    summary: pd.DataFrame,
    noise_type: str
) -> None:

    selected = summary[
        summary["noise_type"] == noise_type
    ]

    metrics = {

        "MSE": "Mean Squared Error",

        "PSNR_dB": "PSNR (dB)",

        "SSIM": "Structural Similarity",

        "edge_preservation":
            "Edge Preservation"
    }

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(15, 11)
    )

    fig.suptitle(
        f"Effect of Cutoff Frequency - {noise_type}",
        fontsize=18,
        fontweight="bold"
    )

    for axis, (metric, title) in zip(
        axes.flatten(),
        metrics.items()
    ):

        for filter_type in LOW_PASS_FILTERS:

            data = selected[
                selected["filter"] == filter_type
            ].sort_values("cutoff")

            axis.plot(
                data["cutoff"],
                data[metric],
                marker="o",
                linewidth=2,
                label=filter_type
            )

        axis.set_title(title)

        axis.set_xlabel("Cutoff Frequency")

        axis.set_ylabel(title)

        axis.set_xticks(CUTOFF_VALUES)

        axis.legend()

        axis.grid(
            True,
            linestyle="--",
            alpha=0.4
        )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR /
        f"{noise_type}_cutoff_metrics.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# Main frequency domain experiment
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

    frequency_records = []

    spatial_records = []

    reconstruction_records = []

    order_records = []

    sharpening_records = []

    timing_records = []

    total_images = len(image_files)

    print("\n" + "=" * 65)
    print("FREQUENCY DOMAIN EXPERIMENT")
    print("=" * 65)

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

        # Load Gaussian noise image
        gaussian_noise = to_grayscale(
            load_image(
                SYNTHETIC_DIR /
                f"{image_name}_gaussian_noise.png"
            )
        )

        # Load salt-and-pepper image
        salt_pepper = to_grayscale(
            load_image(
                SYNTHETIC_DIR /
                f"{image_name}_salt_pepper.png"
            )
        )

        # Load blurred image
        blurred_image = to_grayscale(
            load_image(
                SYNTHETIC_DIR /
                f"{image_name}_gaussian_blur.png"
            )
        )

        # FFT reconstruction verification
        verification = verify_fft_reconstruction(
            reference
        )

        reconstruction_records.append(
            {
                "image_name": image_name,

                **verification
            }
        )

        print(
            "FFT reconstruction match:",
            f"{verification['match_percentage']:.4f}%"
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

            # Spatial domain comparison
            spatial_records.extend(
                run_spatial_comparison(
                    reference,
                    noisy_image,
                    image_name,
                    noise_type
                )
            )

            # Frequency domain smoothing
            for filter_type in LOW_PASS_FILTERS:

                print(
                    f"    Filter: {filter_type}"
                )

                for cutoff in CUTOFF_VALUES:

                    filtered = frequency_smoothing(
                        noisy_image,
                        filter_type=filter_type,
                        cutoff=cutoff,
                        order=DEFAULT_ORDER
                    )

                    metrics = evaluate_image(
                        reference,
                        filtered
                    )

                    frequency_records.append(
                        {
                            "image_name":
                                image_name,

                            "noise_type":
                                noise_type,

                            "domain":
                                "Frequency",

                            "filter":
                                filter_type,

                            "cutoff":
                                cutoff,

                            "order":
                                DEFAULT_ORDER
                                if filter_type
                                == "butterworth_low"
                                else None,

                            "height":
                                reference.shape[0],

                            "width":
                                reference.shape[1],

                            **metrics
                        }
                    )

                    # Save representative images
                    if image_name == SAMPLE_IMAGE:

                        save_image(
                            filtered,
                            IMAGES_DIR /
                            noise_type /
                            f"{filter_type}_"
                            f"cutoff_{cutoff}.png"
                        )

            if image_name == SAMPLE_IMAGE:

                plot_cutoff_comparison(
                    noisy_image,
                    noise_type
                )

        # Butterworth order analysis
        order_records.extend(
            run_order_experiment(
                reference,
                gaussian_noise,
                image_name
            )
        )

        # High-pass sharpening analysis
        sharpening_records.extend(
            run_sharpening_experiment(
                reference,
                blurred_image,
                image_name
            )
        )

        # Representative visualizations
        if image_name == SAMPLE_IMAGE:

            print("  Generating FFT visualizations...")

            plot_fft_analysis(
                reference
            )

            plot_filtering_stages(
                gaussian_noise
            )

            plot_high_pass_comparison(
                blurred_image
            )

            print("  Measuring execution time...")

            timing_records.extend(
                run_timing_experiment(
                    gaussian_noise
                )
            )

        print("  Status: Success")

    # ======================================
    # Convert records to DataFrames
    # ======================================

    frequency_df = pd.DataFrame(
        frequency_records
    )

    spatial_df = pd.DataFrame(
        spatial_records
    )

    reconstruction_df = pd.DataFrame(
        reconstruction_records
    )

    order_df = pd.DataFrame(
        order_records
    )

    sharpening_df = pd.DataFrame(
        sharpening_records
    )

    timing_df = pd.DataFrame(
        timing_records
    )

    quality_columns = [
        "MSE",
        "PSNR_dB",
        "SSIM",
        "edge_preservation"
    ]

    # ======================================
    # Frequency filtering summary
    # ======================================

    frequency_summary = (
        frequency_df.groupby(
            [
                "noise_type",
                "filter",
                "cutoff"
            ],
            as_index=False
        )[quality_columns]
        .mean()
    )

    # ======================================
    # Butterworth order summary
    # ======================================

    order_summary = (
        order_df.groupby(
            "order",
            as_index=False
        )[quality_columns]
        .mean()
    )

    # ======================================
    # Sharpening summary
    # ======================================

    sharpening_summary = (
        sharpening_df.groupby(
            [
                "filter",
                "alpha"
            ],
            as_index=False
        )[quality_columns]
        .mean()
    )

    # ======================================
    # Spatial and frequency comparison
    # ======================================

    combined_df = pd.concat(
        [
            spatial_df,
            frequency_df
        ],
        ignore_index=True
    )

    combined_summary = (
        combined_df.groupby(
            [
                "noise_type",
                "domain",
                "filter",
                "cutoff"
            ],
            as_index=False,
            dropna=False
        )[quality_columns]
        .mean()
    )

    # ======================================
    # Best frequency filters
    # ======================================

    best_psnr = frequency_summary.loc[
        frequency_summary.groupby(
            "noise_type"
        )["PSNR_dB"].idxmax()
    ]

    best_ssim = frequency_summary.loc[
        frequency_summary.groupby(
            "noise_type"
        )["SSIM"].idxmax()
    ]

    # Best method per domain
    best_domain_ssim = combined_summary.loc[
        combined_summary.groupby(
            ["noise_type", "domain"]
        )["SSIM"].idxmax()
    ]

    # ======================================
    # Export CSV files
    # ======================================

    datasets = {

        "frequency_statistics.csv":
            frequency_df,

        "frequency_summary.csv":
            frequency_summary,

        "fft_reconstruction.csv":
            reconstruction_df,

        "butterworth_order.csv":
            order_df,

        "butterworth_summary.csv":
            order_summary,

        "sharpening_statistics.csv":
            sharpening_df,

        "sharpening_summary.csv":
            sharpening_summary,

        "execution_time.csv":
            timing_df,

        "spatial_vs_frequency.csv":
            combined_df,

        "spatial_vs_frequency_summary.csv":
            combined_summary,

        "best_frequency_psnr.csv":
            best_psnr,

        "best_frequency_ssim.csv":
            best_ssim,

        "best_domain_ssim.csv":
            best_domain_ssim
    }

    for file_name, dataframe in datasets.items():

        dataframe.to_csv(
            OUTPUT_DIR / file_name,
            index=False,
            float_format="%.12g"
        )

    # ======================================
    # Generate metric charts
    # ======================================

    for noise_type in [
        "gaussian_noise",
        "salt_pepper"
    ]:

        plot_cutoff_effects(
            frequency_summary,
            noise_type
        )

    # ======================================
    # Display results
    # ======================================

    print("\n" + "=" * 65)
    print("FREQUENCY DOMAIN EXPERIMENT SUMMARY")
    print("=" * 65)

    print(
        f"Reference images: {total_images}"
    )

    print(
        "FFT reconstruction tests:",
        len(reconstruction_df)
    )

    print(
        "Perfect reconstructions:",
        int(
            reconstruction_df[
                "identical_after_rounding"
            ].sum()
        )
    )

    print(
        "Frequency filtering records:",
        len(frequency_df)
    )

    print(
        "Butterworth order experiments:",
        len(order_df)
    )

    print(
        "Sharpening experiments:",
        len(sharpening_df)
    )

    print(
        "Timing comparisons:",
        len(timing_df)
    )

    print("\nBest Frequency Filters by PSNR:\n")

    print(
        best_psnr.round(4).to_string(
            index=False
        )
    )

    print("\nBest Frequency Filters by SSIM:\n")

    print(
        best_ssim.round(4).to_string(
            index=False
        )
    )

    print("\nButterworth Order Results:\n")

    print(
        order_summary.round(4).to_string(
            index=False
        )
    )

    print("\nHigh-Pass Sharpening Results:\n")

    print(
        sharpening_summary.round(4).to_string(
            index=False
        )
    )

    print("\nSpatial vs Frequency Comparison:\n")

    print(
        best_domain_ssim.round(4).to_string(
            index=False
        )
    )

    print("\nExecution Time Comparison:\n")

    print(
        timing_df.round(4).to_string(
            index=False
        )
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

    SPECTRUM_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Validate frequency algorithms
    test_frequency_filters()

    # Visualize filter masks
    plot_frequency_masks()

    # Visualize transfer functions
    plot_transfer_functions()

    # Investigate ringing artifacts
    run_ringing_experiment()

    # Run controlled experiments
    run_experiments()

    print("\n" + "=" * 65)

    print(
        "FREQUENCY DOMAIN EXPERIMENT "
        "COMPLETED SUCCESSFULLY"
    )

    print("=" * 65)

    print(f"Results directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()