"""
ClearDoc - Experiment 07
Integrated Image Processing Pipeline

Objectives:
    1. Validate the integrated pipeline.
    2. Evaluate all predefined presets.
    3. Compare single and multi-stage processing.
    4. Investigate processing order.
    5. Evaluate mixed degradation scenarios.
    6. Compare spatial and frequency filtering.
    7. Measure processing time.
    8. Generate quantitative and visual results.
"""

from pathlib import Path
import json
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================================================
# 1. Project Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.image_io import (
    load_image,
    save_image,
    to_grayscale
)

from src.degradation import (
    add_gaussian_noise,
    add_salt_pepper_noise,
    add_gaussian_blur,
    add_uneven_illumination
)

from src.pipeline import (
    get_available_operations,
    get_available_presets,
    get_experiment_preset as get_preset,
    validate_pipeline,
    apply_operation,
    run_pipeline,
    run_preset
)

from src.metrics import (
    evaluate_image
)


# ============================================================
# 2. Directory Configuration
# ============================================================

INPUT_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "development"
    / "clean"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "pipeline"
)

IMAGES_DIR = OUTPUT_DIR / "images"

FIGURES_DIR = OUTPUT_DIR / "figures"

TABLES_DIR = OUTPUT_DIR / "tables"

STAGES_DIR = OUTPUT_DIR / "stages"


# ============================================================
# 3. Experiment Configuration
# ============================================================

RANDOM_SEED = 42

EXPECTED_IMAGES = 12

SAVE_EXAMPLES = 3

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff"
}

QUALITY_COLUMNS = [
    "MSE",
    "PSNR_dB",
    "SSIM",
    "edge_preservation"
]


# ============================================================
# 4. Create Output Directories
# ============================================================

def create_directories():

    directories = [
        OUTPUT_DIR,
        IMAGES_DIR,
        FIGURES_DIR,
        TABLES_DIR,
        STAGES_DIR
    ]

    for directory in directories:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )


# ============================================================
# 5. Load Dataset Paths
# ============================================================

def get_image_paths():

    if not INPUT_DIR.exists():

        raise FileNotFoundError(
            f"Input directory not found: {INPUT_DIR}"
        )

    paths = sorted(

        path for path in INPUT_DIR.iterdir()

        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not paths:

        raise ValueError(
            "No valid development images found."
        )

    if len(paths) != EXPECTED_IMAGES:

        print(
            f"Warning: Expected {EXPECTED_IMAGES} images, "
            f"but found {len(paths)}."
        )

    return paths


# ============================================================
# 6. Low Contrast Generation
# ============================================================

def create_low_contrast(
    image,
    factor=0.4
):

    if not 0 < factor <= 1:

        raise ValueError(
            "Contrast factor must be in (0, 1]."
        )

    image_float = image.astype(np.float64)

    mean = np.mean(image_float)

    result = (
        mean
        + factor * (image_float - mean)
    )

    return np.clip(
        np.rint(result),
        0,
        255
    ).astype(np.uint8)


# ============================================================
# 7. Low Illumination Generation
# ============================================================

def create_low_light(
    image,
    factor=0.4
):

    if not 0 < factor <= 1:

        raise ValueError(
            "Illumination factor must be in (0, 1]."
        )

    result = image.astype(
        np.float64
    ) * factor

    return np.clip(
        np.rint(result),
        0,
        255
    ).astype(np.uint8)


# ============================================================
# 8. Generate Controlled Degradations
# ============================================================

def generate_degradations(
    image,
    seed
):

    gaussian_noise = add_gaussian_noise(
        image,
        sigma=20.0,
        seed=seed
    )

    salt_pepper = add_salt_pepper_noise(
        image,
        amount=0.05,
        seed=seed + 1000
    )

    gaussian_blur = add_gaussian_blur(
        image,
        kernel_size=7,
        sigma=1.5
    )

    uneven_illumination = add_uneven_illumination(
        image,
        strength=0.65
    )

    low_light = create_low_light(
        image,
        factor=0.4
    )

    low_contrast = create_low_contrast(
        image,
        factor=0.4
    )

    # Mixed degradation 1:
    # Low illumination + Gaussian noise

    noisy_low_light = add_gaussian_noise(
        low_light,
        sigma=15.0,
        seed=seed + 2000
    )

    # Mixed degradation 2:
    # Low contrast + Salt and Pepper noise

    noisy_low_contrast = add_salt_pepper_noise(
        low_contrast,
        amount=0.05,
        seed=seed + 3000
    )

    # Mixed degradation 3:
    # Gaussian blur + Gaussian noise

    noisy_blur = add_gaussian_noise(
        gaussian_blur,
        sigma=15.0,
        seed=seed + 4000
    )

    return {

        "gaussian_noise":
            gaussian_noise,

        "salt_pepper":
            salt_pepper,

        "gaussian_blur":
            gaussian_blur,

        "uneven_illumination":
            uneven_illumination,

        "low_light":
            low_light,

        "low_contrast":
            low_contrast,

        "noisy_low_light":
            noisy_low_light,

        "noisy_low_contrast":
            noisy_low_contrast,

        "noisy_blur":
            noisy_blur
    }


# ============================================================
# 9. Define Processing Configurations
# ============================================================

def build_configurations():

    configurations = {

        # ----------------------------------------------------
        # Gaussian noise
        # ----------------------------------------------------

        "gaussian_noise": {

            "Spatial Gaussian":
                get_preset("gaussian_noise"),

            "Spatial Median":
                get_preset("salt_pepper"),

            "Frequency Gaussian":
                get_preset("frequency_denoising"),

            "Hybrid":
                get_preset("hybrid")
        },

        # ----------------------------------------------------
        # Salt and pepper noise
        # ----------------------------------------------------

        "salt_pepper": {

            "Spatial Median":
                get_preset("salt_pepper"),

            "Spatial Gaussian":
                get_preset("gaussian_noise"),

            "Frequency Gaussian":
                get_preset("frequency_denoising"),

            "Hybrid":
                get_preset("hybrid")
        },

        # ----------------------------------------------------
        # Gaussian blur
        # ----------------------------------------------------

        "gaussian_blur": {

            "Spatial Sharpening":
                get_preset("blur"),

            "Frequency Sharpening":
                get_preset("frequency_sharpening"),

            "Hybrid":
                get_preset("hybrid")
        },

        # ----------------------------------------------------
        # Uneven illumination
        # ----------------------------------------------------

        "uneven_illumination": {

            "Gamma Correction":
                get_preset("low_light"),

            "Contrast Stretching":
                get_preset("low_contrast"),

            "Histogram Equalization":
                get_preset("histogram_enhancement"),

            "Document Enhancement":
                get_preset("document_enhancement")
        },

        # ----------------------------------------------------
        # Low illumination
        # ----------------------------------------------------

        "low_light": {

            "Gamma Correction":
                get_preset("low_light"),

            "Contrast Stretching":
                get_preset("low_contrast"),

            "Histogram Equalization":
                get_preset("histogram_enhancement"),

            "Log Transformation": [

                {
                    "name": "log",
                    "params": {}
                }
            ]
        },

        # ----------------------------------------------------
        # Low contrast
        # ----------------------------------------------------

        "low_contrast": {

            "Contrast Stretching":
                get_preset("low_contrast"),

            "Histogram Equalization":
                get_preset("histogram_enhancement"),

            "Gamma Correction":
                get_preset("low_light"),

            "Document Enhancement":
                get_preset("document_enhancement")
        },

        # ----------------------------------------------------
        # Gaussian noise + low illumination
        # ----------------------------------------------------

        "noisy_low_light": {

            "Gaussian Only":
                get_preset("gaussian_noise"),

            "Gamma Only":
                get_preset("low_light"),

            "Gaussian then Gamma":
                get_preset("noisy_low_light"),

            "Gamma then Gaussian":
                list(
                    reversed(
                        get_preset("noisy_low_light")
                    )
                ),

            "Frequency then Gamma": [

                {
                    "name": "frequency_low",
                    "params": {
                        "filter_type": "gaussian_low",
                        "cutoff": 100
                    }
                },

                {
                    "name": "gamma",
                    "params": {
                        "gamma": 0.5
                    }
                }
            ]
        },

        # ----------------------------------------------------
        # Salt and pepper + low contrast
        # ----------------------------------------------------

        "noisy_low_contrast": {

            "Median Only":
                get_preset("salt_pepper"),

            "Stretch Only":
                get_preset("low_contrast"),

            "Median then Stretch": [

                {
                    "name": "median",
                    "params": {
                        "kernel_size": 3
                    }
                },

                {
                    "name": "stretch",
                    "params": {}
                }
            ],

            "Stretch then Median": [

                {
                    "name": "stretch",
                    "params": {}
                },

                {
                    "name": "median",
                    "params": {
                        "kernel_size": 3
                    }
                }
            ],

            "Document Enhancement":
                get_preset("document_enhancement")
        },

        # ----------------------------------------------------
        # Gaussian blur + Gaussian noise
        # ----------------------------------------------------

        "noisy_blur": {

            "Gaussian Only":
                get_preset("gaussian_noise"),

            "Sharpening Only":
                get_preset("blur"),

            "Gaussian then Sharpen": [

                {
                    "name": "gaussian",
                    "params": {
                        "kernel_size": 3,
                        "sigma": 1.0
                    }
                },

                {
                    "name": "laplacian",
                    "params": {
                        "alpha": 0.25,
                        "connectivity": 4
                    }
                }
            ],

            "Sharpen then Gaussian": [

                {
                    "name": "laplacian",
                    "params": {
                        "alpha": 0.25,
                        "connectivity": 4
                    }
                },

                {
                    "name": "gaussian",
                    "params": {
                        "kernel_size": 3,
                        "sigma": 1.0
                    }
                }
            ],

            "Hybrid":
                get_preset("hybrid")
        }
    }

    return configurations


# ============================================================
# 10. Pipeline Validation Tests
# ============================================================

def test_pipeline():

    print("\n" + "=" * 65)

    print("PIPELINE VALIDATION TESTS")

    print("=" * 65)

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    image = rng.integers(
        0,
        256,
        size=(64, 64),
        dtype=np.uint8
    )

    original_copy = image.copy()

    test_count = 0

    def check(condition, message):

        nonlocal test_count

        test_count += 1

        if not condition:

            raise AssertionError(
                f"Test {test_count} failed: {message}"
            )

        print(
            f"Test {test_count} - {message}: PASSED"
        )

    def expect_error(
        function,
        expected_error,
        message
    ):

        try:

            function()

        except expected_error:

            check(True, message)

        else:

            check(False, message)

    # Test 1
    check(
        len(get_available_operations()) == 11,
        "Available operations"
    )

    # Test 2
    check(
        len(get_available_presets()) == 15,
        "Available presets"
    )

    # Test 3
    result = run_pipeline(
        image,
        []
    )

    check(
        np.array_equal(
            result["enhanced"],
            image
        ),
        "Empty pipeline preserves image"
    )

    # Test 4
    check(
        np.array_equal(
            image,
            original_copy
        ),
        "Original input preserved"
    )

    # Test 5
    result = run_pipeline(
        image,
        [
            {
                "name": "gamma",
                "params": {
                    "gamma": 1.0
                }
            }
        ]
    )

    check(
        np.array_equal(
            result["enhanced"],
            image
        ),
        "Identity gamma correction"
    )

    # Test 6
    result = run_pipeline(
        image,
        [
            {
                "name": "negative"
            },
            {
                "name": "negative"
            }
        ]
    )

    check(
        np.array_equal(
            result["enhanced"],
            image
        ),
        "Double negative transformation"
    )

    # Test 7
    check(
        result["executed_steps"] == 2,
        "Multiple operations execution"
    )

    # Test 8
    check(
        len(result["stages"]) == 2,
        "Intermediate stage storage"
    )

    # Test 9
    result = run_pipeline(
        image,
        [
            {
                "name": "negative",
                "enabled": False
            }
        ]
    )

    check(
        result["skipped_steps"] == 1,
        "Disabled operation skipped"
    )

    # Test 10
    check(
        np.array_equal(
            image,
            result["enhanced"]
        ),
        "Disabled operation preserves image"
    )

    # Test 11
    result = run_pipeline(
        image,
        [],
        reference=image
    )

    check(
        result["after"]["MSE"] == 0,
        "Identical image MSE"
    )

    # Test 12
    check(
        np.isinf(
            result["after"]["PSNR_dB"]
        ),
        "Identical image PSNR"
    )

    # Test 13
    check(
        np.isclose(
            result["after"]["SSIM"],
            1.0
        ),
        "Identical image SSIM"
    )

    # Test 14
    result = run_pipeline(
        image,
        [],
        reference=None
    )

    check(
        result["improvement"] is None,
        "No-reference processing"
    )

    # Test 15
    result = run_pipeline(
        image,
        [{"name": "median"}],
        keep_stages=False
    )

    check(
        result["stages"][0]["image"] is None,
        "Intermediate storage disabled"
    )

    # Test 16
    result = run_pipeline(
        image,
        [{"name": "median"}],
        evaluate_stages=True
    )

    check(
        result["stages"][0]["metrics"] is not None,
        "Intermediate stage evaluation"
    )

    # Test 17
    check(
        result["processing_time_ms"] >= 0,
        "Execution time measurement"
    )

    # Test 18
    check(
        result["enhanced"].dtype == np.uint8,
        "Output data type"
    )

    # Test 19
    check(
        result["enhanced"].shape == image.shape,
        "Output dimensions"
    )

    # Test 20
    check(
        result["enhanced"].min() >= 0
        and result["enhanced"].max() <= 255,
        "Output intensity range"
    )

    # Test 21
    expect_error(
        lambda: validate_pipeline(
            [{"name": "unknown"}]
        ),
        ValueError,
        "Invalid operation rejection"
    )

    # Test 22
    expect_error(
        lambda: get_preset("invalid_preset"),
        ValueError,
        "Invalid preset rejection"
    )

    # Test 23
    expect_error(
        lambda: run_pipeline(
            image,
            [],
            reference=np.zeros(
                (32, 32),
                dtype=np.uint8
            )
        ),
        ValueError,
        "Mismatched reference rejection"
    )

    # Test 24
    expect_error(
        lambda: validate_pipeline(
            [{"params": {}}]
        ),
        ValueError,
        "Missing operation name"
    )

    # Test 25
    expect_error(
        lambda: validate_pipeline(
            [{"name": "gamma", "params": 5}]
        ),
        TypeError,
        "Invalid parameters rejection"
    )

    # Test 26
    preset = get_preset("salt_pepper")

    preset[0]["params"]["kernel_size"] = 7

    check(
        get_preset("salt_pepper")[0]
        ["params"]["kernel_size"] == 3,
        "Independent preset configuration"
    )

    # Test 27
    manual_result = apply_operation(
        image,
        "median",
        {"kernel_size": 3}
    )

    pipeline_result = run_preset(
        image,
        "salt_pepper"
    )

    check(
        np.array_equal(
            manual_result,
            pipeline_result["enhanced"]
        ),
        "Single operation consistency"
    )

    # Test 28
    color = np.stack(
        [image, image, image],
        axis=2
    )

    result = run_pipeline(
        color,
        []
    )

    check(
        result["enhanced"].ndim == 2,
        "Color image conversion"
    )

    # Test all predefined presets
    for preset_name in get_available_presets():

        result = run_preset(
            image,
            preset_name
        )

        check(
            result["enhanced"].shape == image.shape
            and result["enhanced"].dtype == np.uint8,
            f"Preset {preset_name}"
        )

    check(
        np.array_equal(image, original_copy),
        "Input remains unchanged after all operations"
    )

    print(
        f"\nAll {test_count} pipeline tests passed!"
    )


# ============================================================
# 11. Save Visual Comparisons
# ============================================================

def save_visual_comparison(
    reference,
    degraded,
    processed_images,
    image_name,
    degradation_name
):

    images = [

        ("Reference", reference),

        ("Degraded", degraded)
    ]

    images.extend(
        processed_images.items()
    )

    columns = 3

    rows = int(
        np.ceil(len(images) / columns)
    )

    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(16, 4.5 * rows),
        squeeze=False
    )

    axes = axes.ravel()

    for index, (title, image) in enumerate(
        images
    ):

        axes[index].imshow(
            image,
            cmap="gray",
            vmin=0,
            vmax=255
        )

        axes[index].set_title(
            title,
            fontsize=11
        )

        axes[index].axis("off")

    for index in range(
        len(images),
        len(axes)
    ):

        axes[index].axis("off")

    figure.suptitle(
        f"{image_name} - {degradation_name}",
        fontsize=15,
        fontweight="bold"
    )

    figure.tight_layout(
        rect=(0, 0, 1, 0.95)
    )

    output_path = (
        FIGURES_DIR
        / f"{image_name}_{degradation_name}.png"
    )

    figure.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(figure)


# ============================================================
# 12. Save Intermediate Images
# ============================================================

def save_intermediate_images(
    result,
    image_name,
    degradation_name,
    method_name
):

    safe_method = method_name.lower().replace(
        " ",
        "_"
    )

    directory = (
        STAGES_DIR
        / image_name
        / degradation_name
        / safe_method
    )

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    save_image(
        result["original"],
        directory / "00_input.png"
    )

    for stage in result["stages"]:

        if stage["image"] is None:
            continue

        filename = (
            f"{stage['step']:02d}_"
            f"{stage['name']}.png"
        )

        save_image(
            stage["image"],
            directory / filename
        )

    save_image(
        result["enhanced"],
        directory / "final.png"
    )


# ============================================================
# 13. Determine Processing Domain
# ============================================================

def identify_domain(
    steps
):

    operation_names = {
        step["name"]
        for step in steps
        if step.get("enabled", True)
    }

    spatial_operations = {
        "mean",
        "median",
        "gaussian",
        "laplacian"
    }

    frequency_operations = {
        "frequency_low",
        "frequency_sharpen"
    }

    intensity_operations = {
        "gamma",
        "stretch",
        "log",
        "negative",
        "equalize"
    }

    has_spatial = bool(
        operation_names & spatial_operations
    )

    has_frequency = bool(
        operation_names & frequency_operations
    )

    has_intensity = bool(
        operation_names & intensity_operations
    )

    if has_spatial and has_frequency:
        return "Hybrid"

    if has_frequency and has_intensity:
        return "Frequency + Intensity"

    if has_spatial and has_intensity:
        return "Spatial + Intensity"

    if has_frequency:
        return "Frequency"

    if has_spatial:
        return "Spatial"

    if has_intensity:
        return "Intensity"

    return "Baseline"


# ============================================================
# 14. Baseline Measurement
# ============================================================

def create_baseline_record(
    reference,
    degraded,
    image_name,
    degradation_name
):

    scores = evaluate_image(
        reference,
        degraded
    )

    return {

        "image": image_name,

        "degradation": degradation_name,

        "method": "Input",

        "domain": "Baseline",

        "stage_count": 0,

        "MSE": scores["MSE"],

        "PSNR_dB": scores["PSNR_dB"],

        "SSIM": scores["SSIM"],

        "edge_preservation":
            scores["edge_preservation"],

        "MSE_reduction_percent": 0.0,

        "PSNR_gain_dB": 0.0,

        "SSIM_gain": 0.0,

        "edge_gain": 0.0,

        "processing_time_ms": 0.0,

        "total_time_ms": 0.0
    }


# ============================================================
# 15. Extract Pipeline Results
# ============================================================

def extract_record(
    result,
    image_name,
    degradation_name,
    method_name,
    steps
):

    after = result["after"]

    improvement = result["improvement"]

    return {

        "image": image_name,

        "degradation": degradation_name,

        "method": method_name,

        "domain": identify_domain(steps),

        "stage_count": result["executed_steps"],

        "MSE": after["MSE"],

        "PSNR_dB": after["PSNR_dB"],

        "SSIM": after["SSIM"],

        "edge_preservation":
            after["edge_preservation"],

        "MSE_reduction_percent":
            improvement["MSE_reduction_percent"],

        "PSNR_gain_dB":
            improvement["PSNR_gain_dB"],

        "SSIM_gain":
            improvement["SSIM_gain"],

        "edge_gain":
            improvement["edge_gain"],

        "processing_time_ms":
            result["processing_time_ms"],

        "total_time_ms":
            result["total_time_ms"]
    }


# ============================================================
# 16. Main Controlled Experiments
# ============================================================

def run_experiments():

    paths = get_image_paths()

    configurations = build_configurations()

    records = []

    stage_records = []

    print("\n" + "=" * 65)

    print("INTEGRATED PIPELINE EXPERIMENT")

    print("=" * 65)

    print(f"Development images: {len(paths)}")

    print(
        f"Degradation scenarios: "
        f"{len(configurations)}"
    )

    print(
        "Configurations per image:",
        sum(
            len(methods)
            for methods in configurations.values()
        )
    )

    # Save the experiment configurations
    with open(
        OUTPUT_DIR / "configurations.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            configurations,
            file,
            indent=4
        )

    for image_index, path in enumerate(paths):

        print(
            f"\n[{image_index + 1}/{len(paths)}] "
            f"Processing: {path.name}"
        )

        reference = to_grayscale(
            load_image(path)
        )

        seed = RANDOM_SEED + image_index

        degradations = generate_degradations(
            reference,
            seed
        )

        for degradation_name, degraded in (
            degradations.items()
        ):

            print(
                f"\n  Degradation: {degradation_name}"
            )

            baseline = create_baseline_record(
                reference,
                degraded,
                path.name,
                degradation_name
            )

            records.append(baseline)

            processed_images = {}

            methods = configurations[
                degradation_name
            ]

            for method_name, steps in methods.items():

                print(
                    f"    Processing: {method_name}"
                )

                save_example = (
                    image_index < SAVE_EXAMPLES
                )

                result = run_pipeline(

                    image=degraded,

                    steps=steps,

                    reference=reference,

                    keep_stages=save_example,

                    evaluate_stages=False
                )

                record = extract_record(
                    result,
                    path.name,
                    degradation_name,
                    method_name,
                    steps
                )

                records.append(record)

                print(
                    f"      PSNR: "
                    f"{record['PSNR_dB']:.4f} dB"
                )

                print(
                    f"      SSIM: "
                    f"{record['SSIM']:.4f}"
                )

                # Store individual stage timings
                for stage in result["stages"]:

                    stage_records.append({

                        "image": path.name,

                        "degradation":
                            degradation_name,

                        "method": method_name,

                        "step": stage["step"],

                        "operation": stage["name"],

                        "execution_time_ms":
                            stage["time_ms"]
                    })

                # Save selected examples only
                if save_example:

                    processed_images[
                        method_name
                    ] = result["enhanced"]

                    directory = (
                        IMAGES_DIR
                        / path.stem
                        / degradation_name
                    )

                    directory.mkdir(
                        parents=True,
                        exist_ok=True
                    )

                    safe_name = method_name.lower().replace(
                        " ",
                        "_"
                    )

                    save_image(
                        result["enhanced"],
                        directory / f"{safe_name}.png"
                    )

                    if len(steps) > 1:

                        save_intermediate_images(
                            result,
                            path.stem,
                            degradation_name,
                            method_name
                        )

            if image_index < SAVE_EXAMPLES:

                save_image(
                    reference,
                    directory / "reference.png"
                )

                save_image(
                    degraded,
                    directory / "degraded.png"
                )

                save_visual_comparison(
                    reference,
                    degraded,
                    processed_images,
                    path.stem,
                    degradation_name
                )

        # Save progress after each image
        pd.DataFrame(records).to_csv(
            TABLES_DIR / "pipeline_statistics.csv",
            index=False
        )

        pd.DataFrame(stage_records).to_csv(
            TABLES_DIR / "stage_execution_times.csv",
            index=False
        )

    return (
        pd.DataFrame(records),
        pd.DataFrame(stage_records)
    )


# ============================================================
# 17. Generate Statistical Summary
# ============================================================

def generate_summary(
    dataframe
):

    numerical_columns = [

        "MSE",

        "PSNR_dB",

        "SSIM",

        "edge_preservation",

        "MSE_reduction_percent",

        "PSNR_gain_dB",

        "SSIM_gain",

        "edge_gain",

        "processing_time_ms",

        "total_time_ms"
    ]

    summary = (

        dataframe.groupby(

            [
                "degradation",
                "method",
                "domain",
                "stage_count"
            ],

            as_index=False
        )[numerical_columns]

        .mean()
    )

    summary.to_csv(
        TABLES_DIR / "pipeline_summary.csv",
        index=False
    )

    # Standard deviation across images
    standard_deviation = (

        dataframe.groupby(

            [
                "degradation",
                "method"
            ],

            as_index=False
        )[numerical_columns]

        .std()
    )

    standard_deviation.to_csv(
        TABLES_DIR / "pipeline_std.csv",
        index=False
    )

    return summary


# ============================================================
# 18. Select Best Methods
# ============================================================

def find_best_methods(
    summary
):

    # Include unprocessed input to avoid selecting
    # a method that makes the image worse.

    best_psnr = summary.loc[

        summary.groupby(
            "degradation"
        )["PSNR_dB"].idxmax()

    ].reset_index(drop=True)

    best_ssim = summary.loc[

        summary.groupby(
            "degradation"
        )["SSIM"].idxmax()

    ].reset_index(drop=True)

    best_mse = summary.loc[

        summary.groupby(
            "degradation"
        )["MSE"].idxmin()

    ].reset_index(drop=True)

    best_psnr.to_csv(
        TABLES_DIR / "best_pipeline_psnr.csv",
        index=False
    )

    best_ssim.to_csv(
        TABLES_DIR / "best_pipeline_ssim.csv",
        index=False
    )

    best_mse.to_csv(
        TABLES_DIR / "best_pipeline_mse.csv",
        index=False
    )

    display_columns = [

        "degradation",

        "method",

        "MSE",

        "PSNR_dB",

        "SSIM",

        "edge_preservation"
    ]

    print("\n" + "=" * 65)

    print("BEST PIPELINES ACCORDING TO PSNR")

    print("=" * 65)

    print(

        best_psnr[display_columns]

        .round(4)

        .to_string(index=False)
    )

    print("\n" + "=" * 65)

    print("BEST PIPELINES ACCORDING TO SSIM")

    print("=" * 65)

    print(

        best_ssim[display_columns]

        .round(4)

        .to_string(index=False)
    )

    return best_psnr, best_ssim


# ============================================================
# 19. Processing Order Analysis
# ============================================================

def analyze_processing_order(
    summary
):

    comparisons = [

        (
            "noisy_low_light",
            "Gaussian then Gamma",
            "Gamma then Gaussian"
        ),

        (
            "noisy_low_contrast",
            "Median then Stretch",
            "Stretch then Median"
        ),

        (
            "noisy_blur",
            "Gaussian then Sharpen",
            "Sharpen then Gaussian"
        )
    ]

    records = []

    for degradation, method_a, method_b in comparisons:

        result_a = summary[

            (summary["degradation"] == degradation)

            & (summary["method"] == method_a)

        ].iloc[0]

        result_b = summary[

            (summary["degradation"] == degradation)

            & (summary["method"] == method_b)

        ].iloc[0]

        psnr_difference = (

            result_a["PSNR_dB"]
            - result_b["PSNR_dB"]
        )

        ssim_difference = (

            result_a["SSIM"]
            - result_b["SSIM"]
        )

        if np.isclose(
            ssim_difference,
            0.0,
            atol=1e-8
        ):

            winner = "Tie"

        elif ssim_difference > 0:

            winner = method_a

        else:

            winner = method_b

        records.append({

            "degradation": degradation,

            "method_A": method_a,

            "method_B": method_b,

            "PSNR_A": result_a["PSNR_dB"],

            "PSNR_B": result_b["PSNR_dB"],

            "SSIM_A": result_a["SSIM"],

            "SSIM_B": result_b["SSIM"],

            "PSNR_difference_A_minus_B":
                psnr_difference,

            "SSIM_difference_A_minus_B":
                ssim_difference,

            "best_order_SSIM": winner
        })

    order_results = pd.DataFrame(records)

    order_results.to_csv(
        TABLES_DIR / "processing_order.csv",
        index=False
    )

    print("\nProcessing Order Analysis:\n")

    print(
        order_results.round(4).to_string(
            index=False
        )
    )

    return order_results


# ============================================================
# 20. Single versus Multi-stage Processing
# ============================================================

def analyze_stage_count(
    summary
):

    mixed_degradations = [

        "noisy_low_light",

        "noisy_low_contrast",

        "noisy_blur"
    ]

    subset = summary[

        summary["degradation"].isin(
            mixed_degradations
        )

        & (summary["stage_count"] > 0)

    ].copy()

    subset["processing_type"] = np.where(

        subset["stage_count"] == 1,

        "Single-stage",

        "Multi-stage"
    )

    best_indices = subset.groupby(

        [
            "degradation",
            "processing_type"
        ]

    )["SSIM"].idxmax()

    stage_comparison = subset.loc[
        best_indices
    ].reset_index(drop=True)

    stage_comparison.to_csv(
        TABLES_DIR / "single_vs_multi_stage.csv",
        index=False
    )

    print("\nSingle vs Multi-stage Processing:\n")

    print(

        stage_comparison[

            [
                "degradation",
                "processing_type",
                "method",
                "PSNR_dB",
                "SSIM"
            ]

        ].round(4).to_string(index=False)
    )

    return stage_comparison


# ============================================================
# 21. Spatial versus Frequency versus Hybrid
# ============================================================

def compare_domains(
    summary
):

    selected = summary[

        summary["domain"].isin(

            [
                "Spatial",
                "Frequency",
                "Hybrid"
            ]
        )

        & summary["degradation"].isin(

            [
                "gaussian_noise",
                "salt_pepper",
                "gaussian_blur"
            ]
        )

    ].copy()

    best_indices = selected.groupby(

        [
            "degradation",
            "domain"
        ]

    )["SSIM"].idxmax()

    domain_summary = selected.loc[
        best_indices
    ].reset_index(drop=True)

    domain_summary.to_csv(
        TABLES_DIR / "domain_comparison.csv",
        index=False
    )

    print("\nDomain Comparison:\n")

    print(

        domain_summary[

            [
                "degradation",
                "domain",
                "method",
                "MSE",
                "PSNR_dB",
                "SSIM"
            ]

        ].round(4).to_string(index=False)
    )

    return domain_summary


# ============================================================
# 22. Execution Time Analysis
# ============================================================

def analyze_execution_time(
    dataframe,
    stage_dataframe
):

    processed = dataframe[
        dataframe["method"] != "Input"
    ]

    execution_summary = (

        processed.groupby(

            [
                "degradation",
                "method"
            ]

        )["processing_time_ms"]

        .agg(
            ["mean", "median", "std", "min", "max"]
        )

        .reset_index()
    )

    execution_summary.to_csv(
        TABLES_DIR / "execution_time_summary.csv",
        index=False
    )

    operation_summary = (

        stage_dataframe.groupby(
            "operation"
        )["execution_time_ms"]

        .agg(
            ["mean", "median", "std", "min", "max"]
        )

        .reset_index()
    )

    operation_summary.to_csv(
        TABLES_DIR / "operation_time_summary.csv",
        index=False
    )

    print("\nOperation Execution Times (ms):\n")

    print(
        operation_summary.round(4).to_string(
            index=False
        )
    )

    return execution_summary


# ============================================================
# 23. Quality Improvement Analysis
# ============================================================

def analyze_success_rate(
    dataframe
):

    processed = dataframe[
        dataframe["method"] != "Input"
    ].copy()

    processed["PSNR_improved"] = (
        processed["PSNR_gain_dB"] > 0
    )

    processed["SSIM_improved"] = (
        processed["SSIM_gain"] > 0
    )

    processed["both_improved"] = (

        processed["PSNR_improved"]

        & processed["SSIM_improved"]
    )

    success_rate = (

        processed.groupby(

            [
                "degradation",
                "method"
            ]

        )[

            [
                "PSNR_improved",
                "SSIM_improved",
                "both_improved"
            ]

        ].mean() * 100
    )

    success_rate = success_rate.reset_index()

    success_rate.to_csv(
        TABLES_DIR / "improvement_success_rate.csv",
        index=False
    )

    return success_rate


# ============================================================
# 24. Generate Quality Comparison Charts
# ============================================================

def plot_quality_comparisons(
    summary
):

    for degradation in summary["degradation"].unique():

        subset = summary[
            summary["degradation"] == degradation
        ].copy()

        subset = subset.sort_values(
            "SSIM",
            ascending=True
        )

        colors = [

            "#64748B" if method == "Input"
            else "#167D8D"

            for method in subset["method"]
        ]

        figure, axes = plt.subplots(
            1,
            2,
            figsize=(16, 6)
        )

        axes[0].barh(

            subset["method"],

            subset["PSNR_dB"],

            color=colors
        )

        axes[0].set_title(
            "PSNR Comparison"
        )

        axes[0].set_xlabel(
            "PSNR (dB)"
        )

        axes[0].grid(
            axis="x",
            alpha=0.3
        )

        axes[1].barh(

            subset["method"],

            subset["SSIM"],

            color=colors
        )

        axes[1].set_title(
            "SSIM Comparison"
        )

        axes[1].set_xlabel(
            "SSIM"
        )

        axes[1].set_xlim(
            min(0, subset["SSIM"].min() - 0.05),
            1.0
        )

        axes[1].grid(
            axis="x",
            alpha=0.3
        )

        figure.suptitle(

            degradation.replace(
                "_",
                " "
            ).title(),

            fontsize=16,

            fontweight="bold"
        )

        figure.tight_layout(
            rect=(0, 0, 1, 0.94)
        )

        figure.savefig(

            FIGURES_DIR
            / f"quality_{degradation}.png",

            dpi=200,

            bbox_inches="tight"
        )

        plt.close(figure)


# ============================================================
# 25. Generate Domain Comparison Chart
# ============================================================

def plot_domain_comparison(
    domain_summary
):

    pivot = domain_summary.pivot(

        index="degradation",

        columns="domain",

        values="SSIM"
    )

    axis = pivot.plot(

        kind="bar",

        figsize=(12, 7),

        color=[
            "#2563EB",
            "#F59E0B",
            "#059669"
        ],

        width=0.75
    )

    axis.set_title(
        "Spatial vs Frequency vs Hybrid Filtering",
        fontsize=15
    )

    axis.set_ylabel(
        "Mean SSIM"
    )

    axis.set_xlabel(
        "Degradation Type"
    )

    axis.set_ylim(
        min(0, domain_summary["SSIM"].min() - 0.05),
        1.0
    )

    axis.tick_params(
        axis="x",
        rotation=0
    )

    axis.grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(

        FIGURES_DIR / "domain_comparison.png",

        dpi=200,

        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 26. Generate Single vs Multi-stage Chart
# ============================================================

def plot_stage_comparison(
    stage_comparison
):

    pivot = stage_comparison.pivot(

        index="degradation",

        columns="processing_type",

        values="SSIM"
    )

    axis = pivot.plot(

        kind="bar",

        figsize=(12, 7),

        color=[
            "#0D9488",
            "#6366F1"
        ],

        width=0.7
    )

    axis.set_title(
        "Best Single-stage vs Multi-stage Pipelines",
        fontsize=15
    )

    axis.set_ylabel("Mean SSIM")

    axis.set_xlabel("Mixed Degradation")

    axis.set_ylim(
        min(0, stage_comparison["SSIM"].min() - 0.05),
        1.0
    )

    axis.tick_params(
        axis="x",
        rotation=0
    )

    axis.grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(

        FIGURES_DIR / "single_vs_multi_stage.png",

        dpi=200,

        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 27. Generate Processing Order Chart
# ============================================================

def plot_processing_order(
    order_results
):

    figure, axes = plt.subplots(

        1,

        len(order_results),

        figsize=(18, 6),

        squeeze=False
    )

    axes = axes.ravel()

    for index, row in order_results.iterrows():

        labels = [

            row["method_A"],

            row["method_B"]
        ]

        values = [

            row["SSIM_A"],

            row["SSIM_B"]
        ]

        bars = axes[index].bar(

            labels,

            values,

            color=[
                "#2563EB",
                "#F59E0B"
            ]
        )

        axes[index].set_title(
            row["degradation"].replace(
                "_",
                " "
            ).title()
        )

        axes[index].set_ylabel("Mean SSIM")

        axes[index].set_ylim(
            min(0, min(values) - 0.05),
            1.05
        )

        axes[index].tick_params(
            axis="x",
            rotation=15
        )

        axes[index].bar_label(
            bars,
            fmt="%.4f",
            padding=3
        )

        axes[index].grid(
            axis="y",
            alpha=0.3
        )

    figure.suptitle(
        "Effect of Processing Order",
        fontsize=16,
        fontweight="bold"
    )

    figure.tight_layout(
        rect=(0, 0, 1, 0.93)
    )

    figure.savefig(

        FIGURES_DIR / "processing_order.png",

        dpi=200,

        bbox_inches="tight"
    )

    plt.close(figure)


# ============================================================
# 28. Generate Execution Time Chart
# ============================================================

def plot_execution_times(
    stage_dataframe
):

    times = (

        stage_dataframe.groupby(
            "operation"
        )["execution_time_ms"]

        .median()

        .sort_values()
    )

    figure, axis = plt.subplots(
        figsize=(11, 6)
    )

    bars = axis.barh(

        times.index,

        times.values,

        color="#167D8D"
    )

    axis.bar_label(
        bars,
        fmt="%.2f",
        padding=4
    )

    axis.set_xlim(
        0,
        max(times.max() * 1.2, 1)
    )

    axis.set_title(
        "Median Operation Execution Time"
    )

    axis.set_xlabel(
        "Execution Time (ms)"
    )

    axis.grid(
        axis="x",
        alpha=0.3
    )

    figure.tight_layout()

    figure.savefig(

        FIGURES_DIR / "execution_times.png",

        dpi=200,

        bbox_inches="tight"
    )

    plt.close(figure)


# ============================================================
# 29. Validate Experiment Completeness
# ============================================================

def validate_experiment_results(
    dataframe,
    image_count
):

    configurations = build_configurations()

    methods_per_image = sum(

        len(methods)

        for methods in configurations.values()
    )

    baseline_count = len(configurations)

    expected_records = image_count * (

        methods_per_image + baseline_count
    )

    if len(dataframe) != expected_records:

        raise AssertionError(

            f"Expected {expected_records} records, "

            f"but obtained {len(dataframe)}."
        )

    if dataframe.duplicated(

        subset=[
            "image",
            "degradation",
            "method"
        ]

    ).any():

        raise AssertionError(
            "Duplicate experiment records detected."
        )

    if dataframe[QUALITY_COLUMNS].isna().any().any():

        raise AssertionError(
            "Missing quality metrics detected."
        )

    if not dataframe["SSIM"].between(
        -1,
        1
    ).all():

        raise AssertionError(
            "SSIM values are out of range."
        )

    if not dataframe["edge_preservation"].between(
        0,
        1
    ).all():

        raise AssertionError(
            "Invalid edge preservation values."
        )

    if (dataframe["MSE"] < 0).any():

        raise AssertionError(
            "Negative MSE detected."
        )

    print("\n" + "=" * 65)

    print("EXPERIMENT VALIDATION")

    print("=" * 65)

    print(
        f"Input images: {image_count}"
    )

    print(
        f"Degradation types: {baseline_count}"
    )

    print(
        f"Processing configurations per image: "
        f"{methods_per_image}"
    )

    print(
        f"Total processed cases: "
        f"{methods_per_image * image_count}"
    )

    print(
        f"Total baseline cases: "
        f"{baseline_count * image_count}"
    )

    print(
        f"Expected records: {expected_records}"
    )

    print(
        f"Actual records: {len(dataframe)}"
    )

    print("Status: PASSED")


# ============================================================
# 30. Main Function
# ============================================================

def main():

    create_directories()

    # Validate integrated processing pipeline
    test_pipeline()

    # Run controlled experiments
    dataframe, stage_dataframe = run_experiments()

    # Validate collected results
    validate_experiment_results(

        dataframe,

        len(get_image_paths())
    )

    # Generate statistical tables
    summary = generate_summary(
        dataframe
    )

    # Find best methods
    find_best_methods(
        summary
    )

    # Analyze processing order
    order_results = analyze_processing_order(
        summary
    )

    # Compare single and multi-stage methods
    stage_comparison = analyze_stage_count(
        summary
    )

    # Compare filtering domains
    domain_summary = compare_domains(
        summary
    )

    # Analyze processing speed
    analyze_execution_time(
        dataframe,
        stage_dataframe
    )

    # Calculate success rates
    analyze_success_rate(
        dataframe
    )

    # Generate report figures
    plot_quality_comparisons(
        summary
    )

    plot_domain_comparison(
        domain_summary
    )

    plot_stage_comparison(
        stage_comparison
    )

    plot_processing_order(
        order_results
    )

    plot_execution_times(
        stage_dataframe
    )

    print("\n" + "=" * 65)

    print(
        "INTEGRATED PIPELINE EXPERIMENT "
        "COMPLETED SUCCESSFULLY"
    )

    print("=" * 65)

    print(
        f"Results directory: {OUTPUT_DIR}"
    )

    print("=" * 65)


if __name__ == "__main__":
    main()