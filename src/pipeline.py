"""
ClearDoc - Integrated Image Processing Pipeline
===============================================

Updated using the development results of Experiment 07.

Features:
    - Configurable processing operations
    - Experiment-based processing presets
    - Spatial domain filtering
    - Frequency domain filtering
    - Hybrid image processing
    - Intermediate result storage
    - Image quality evaluation
    - Execution time measurement
    - Reproducible experiment configurations
"""

from copy import deepcopy
from time import perf_counter

import numpy as np

from src import intensity
from src import histogram
from src import spatial
from src import frequency
from src import metrics

from src.analysis import get_image_statistics

from src.image_io import (
    load_image,
    save_image,
    to_grayscale
)


# ============================================================
# 1. Available Processing Operations
# ============================================================

OPERATIONS = {

    # Intensity transformations
    "gamma": intensity.gamma_correction,

    "stretch": intensity.contrast_stretching,

    "log": intensity.log_transformation,

    "negative": intensity.negative_transformation,

    # Histogram processing
    "equalize": histogram.histogram_equalization,

    # Spatial filtering
    "mean": spatial.mean_filter,

    "median": spatial.median_filter,

    "gaussian": spatial.gaussian_filter,

    "laplacian": spatial.laplacian_sharpening,

    # Frequency filtering
    "frequency_low": frequency.frequency_smoothing,

    "frequency_sharpen": frequency.frequency_sharpening
}


# ============================================================
# 2. Operation Categories
# ============================================================

OPERATION_CATEGORIES = {

    "Intensity Transformations": [
        "gamma",
        "stretch",
        "log",
        "negative"
    ],

    "Histogram Processing": [
        "equalize"
    ],

    "Spatial Filtering": [
        "mean",
        "median",
        "gaussian",
        "laplacian"
    ],

    "Frequency Filtering": [
        "frequency_low",
        "frequency_sharpen"
    ]
}


# ============================================================
# 3. Processing Step Builder
# ============================================================

def step(
    name,
    **params
):
    """
    Create a processing step configuration.
    """

    return {
        "name": name,
        "params": params
    }


# ============================================================
# 4. Original Experiment Presets
# ============================================================

# These configurations are preserved to reproduce
# the original results of Experiment 07.

EXPERIMENT_PRESETS = {

    # --------------------------------------------------------
    # Original low illumination preset
    # --------------------------------------------------------

    "low_light": [

        step(
            "gamma",
            gamma=0.5
        )
    ],

    # --------------------------------------------------------
    # Low contrast
    # --------------------------------------------------------

    "low_contrast": [

        step(
            "stretch",
            output_min=0,
            output_max=255
        )
    ],

    # --------------------------------------------------------
    # Histogram enhancement
    # --------------------------------------------------------

    "histogram_enhancement": [

        step("equalize")
    ],

    # --------------------------------------------------------
    # Gaussian noise removal
    # --------------------------------------------------------

    "gaussian_noise": [

        step(
            "gaussian",
            kernel_size=5,
            sigma=1.0
        )
    ],

    # --------------------------------------------------------
    # Salt and pepper noise removal
    # --------------------------------------------------------

    "salt_pepper": [

        step(
            "median",
            kernel_size=3
        )
    ],

    # --------------------------------------------------------
    # Spatial sharpening
    # --------------------------------------------------------

    "blur": [

        step(
            "laplacian",
            alpha=0.5,
            connectivity=8
        )
    ],

    # --------------------------------------------------------
    # Frequency domain smoothing
    # --------------------------------------------------------

    "frequency_denoising": [

        step(
            "frequency_low",
            filter_type="gaussian_low",
            cutoff=100,
            order=2
        )
    ],

    # --------------------------------------------------------
    # Frequency domain sharpening
    # --------------------------------------------------------

    "frequency_sharpening": [

        step(
            "frequency_sharpen",
            filter_type="gaussian_high",
            cutoff=50,
            alpha=0.5,
            order=2
        )
    ],

    # --------------------------------------------------------
    # Document enhancement
    # --------------------------------------------------------

    "document_enhancement": [

        step(
            "median",
            kernel_size=3
        ),

        step(
            "stretch",
            output_min=0,
            output_max=255
        ),

        step(
            "laplacian",
            alpha=0.25,
            connectivity=4
        )
    ],

    # --------------------------------------------------------
    # Original noisy low-light configuration
    # --------------------------------------------------------

    "noisy_low_light": [

        step(
            "gaussian",
            kernel_size=3,
            sigma=1.0
        ),

        step(
            "gamma",
            gamma=0.5
        )
    ],

    # --------------------------------------------------------
    # Hybrid spatial and frequency processing
    # --------------------------------------------------------

    "hybrid": [

        step(
            "median",
            kernel_size=3
        ),

        step(
            "frequency_sharpen",
            filter_type="gaussian_high",
            cutoff=50,
            alpha=0.5,
            order=2
        )
    ]
}


# ============================================================
# 5. Original Experiment Preset Retrieval
# ============================================================

def get_experiment_preset(
    preset_name
):
    """
    Retrieve an original experimental preset.

    This function preserves the configurations
    used in Experiment 07.
    """

    if preset_name not in EXPERIMENT_PRESETS:

        raise ValueError(
            f"Unknown experiment preset: {preset_name}"
        )

    return deepcopy(
        EXPERIMENT_PRESETS[preset_name]
    )


# ============================================================
# 6. Updated Application Presets
# ============================================================

# Create an independent copy so application updates
# do not modify the original experiment presets.

PRESETS = deepcopy(
    EXPERIMENT_PRESETS
)


# Update and extend configurations according to
# the best mean SSIM results on development images.

PRESETS.update({

    # --------------------------------------------------------
    # Low illumination
    #
    # Selected method: Contrast Stretching
    # Development SSIM: 0.9927
    # --------------------------------------------------------

    "low_light": get_experiment_preset(
        "low_contrast"
    ),

    # --------------------------------------------------------
    # Uneven illumination
    #
    # Selected method: Gamma Correction
    # Gamma = 0.5
    # Development SSIM: 0.9160
    # --------------------------------------------------------

    "uneven_illumination": get_experiment_preset(
        "low_light"
    ),

    # --------------------------------------------------------
    # Low illumination with Gaussian noise
    #
    # Selected order:
    # Gamma Correction -> Gaussian Filtering
    #
    # Development SSIM: 0.6357
    # --------------------------------------------------------

    "noisy_low_light": get_experiment_preset(
        "noisy_low_light"
    )[::-1],

    # --------------------------------------------------------
    # Gaussian blur with Gaussian noise
    #
    # Selected method: Gaussian Filtering
    # Development SSIM: 0.6453
    # --------------------------------------------------------

    "noisy_blur": get_experiment_preset(
        "gaussian_noise"
    ),

    # --------------------------------------------------------
    # Low contrast with salt and pepper noise
    #
    # Selected method: Document Enhancement
    # Development SSIM: 0.8300
    # --------------------------------------------------------

    "noisy_low_contrast": get_experiment_preset(
        "document_enhancement"
    ),

    # --------------------------------------------------------
    # Gaussian blur
    #
    # Selected method: Laplacian Sharpening
    # Development SSIM: 0.8789
    # --------------------------------------------------------

    "gaussian_blur": get_experiment_preset(
        "blur"
    )
})


# ============================================================
# 7. Available Operations and Presets
# ============================================================

def get_available_operations():
    """
    Return all supported processing operations.
    """

    return list(
        OPERATIONS.keys()
    )


def get_available_presets():
    """
    Return all available application presets.
    """

    return list(
        PRESETS.keys()
    )


def get_operation_categories():
    """
    Return processing operation categories.
    """

    return deepcopy(
        OPERATION_CATEGORIES
    )


def get_preset(
    preset_name
):
    """
    Return an independent copy of a processing preset.
    """

    if not isinstance(preset_name, str):

        raise TypeError(
            "Expected a preset name."
        )

    if preset_name not in PRESETS:

        raise ValueError(
            f"Unknown preset: {preset_name}"
        )

    return deepcopy(
        PRESETS[preset_name]
    )


# ============================================================
# 8. Image Preparation
# ============================================================

def prepare_image(
    image
):
    """
    Prepare an input image for processing.

    Supported inputs:
        - Grayscale
        - BGR
        - BGRA

    Returns:
        A grayscale uint8 image.
    """

    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
    ):

        raise TypeError(
            "Expected a uint8 NumPy image."
        )

    gray = to_grayscale(image)

    metrics.validate_image(gray)

    return gray.copy()


# ============================================================
# 9. Pipeline Configuration Validation
# ============================================================

def validate_pipeline(
    steps
):
    """
    Validate processing configuration structure.
    """

    if not isinstance(steps, list):

        raise TypeError(
            "Expected a list of steps."
        )

    for index, current_step in enumerate(
        steps,
        start=1
    ):

        if not isinstance(current_step, dict):

            raise TypeError(
                f"Invalid step {index}."
            )

        if current_step.get("name") not in OPERATIONS:

            raise ValueError(
                f"Missing or unknown operation "
                f"at step {index}."
            )

        if not isinstance(
            current_step.get("params", {}),
            dict
        ):

            raise TypeError(
                f"Invalid parameters at step {index}."
            )

        if not isinstance(
            current_step.get("enabled", True),
            bool
        ):

            raise TypeError(
                f"Invalid enabled flag at step {index}."
            )


# ============================================================
# 10. Image Analysis
# ============================================================

def analyze_image(
    image,
    reference=None
):
    """
    Calculate image statistics.

    Full-reference metrics are calculated only
    when a clean reference image is provided.
    """

    gray = prepare_image(image)

    information = get_image_statistics(
        gray
    )

    if reference is None:

        information.update(

            metrics.evaluate_no_reference(
                gray
            )
        )

    else:

        reference_gray = prepare_image(
            reference
        )

        information.update(

            metrics.evaluate_all_metrics(
                reference_gray,
                gray
            )
        )

    return information


# ============================================================
# 11. Single Operation Execution
# ============================================================

def apply_operation(
    image,
    operation_name,
    parameters=None
):
    """
    Execute one image processing operation.
    """

    configuration = {

        "name": operation_name,

        "params": (
            {}
            if parameters is None
            else parameters
        )
    }

    validate_pipeline(
        [configuration]
    )

    gray = prepare_image(image)

    operation = OPERATIONS[
        operation_name
    ]

    output = operation(
        gray,
        **configuration["params"]
    )

    metrics.validate_image_pair(
        gray,
        output
    )

    return np.rint(output).astype(
        np.uint8
    )


# ============================================================
# 12. Quality Improvement Calculation
# ============================================================

def _improvement(
    before,
    after
):
    """
    Calculate quality improvement using previously
    computed metrics.

    Avoids repeating expensive SSIM and gradient
    calculations.
    """

    mse_before = before["MSE"]

    mse_after = after["MSE"]

    # Calculate percentage reduction
    if mse_before == 0:

        mse_reduction = None

    else:

        mse_reduction = (

            100.0

            * (mse_before - mse_after)

            / mse_before
        )

    # Avoid infinity minus infinity
    if mse_before == mse_after:

        psnr_gain = 0.0

    else:

        psnr_gain = (

            after["PSNR_dB"]

            - before["PSNR_dB"]
        )

    ssim_gain = (

        after["SSIM"]

        - before["SSIM"]
    )

    edge_gain = (

        after["edge_preservation"]

        - before["edge_preservation"]
    )

    return {

        "MSE_before":
            mse_before,

        "MSE_after":
            mse_after,

        "MSE_reduction_percent":
            mse_reduction,

        "PSNR_before_dB":
            before["PSNR_dB"],

        "PSNR_after_dB":
            after["PSNR_dB"],

        "PSNR_gain_dB":
            psnr_gain,

        "SSIM_before":
            before["SSIM"],

        "SSIM_after":
            after["SSIM"],

        "SSIM_gain":
            ssim_gain,

        "edge_before":
            before["edge_preservation"],

        "edge_after":
            after["edge_preservation"],

        "edge_gain":
            edge_gain
    }


# ============================================================
# 13. Integrated Processing Pipeline
# ============================================================

def run_pipeline(
    image,
    steps,
    reference=None,
    keep_stages=True,
    evaluate_stages=False
):
    """
    Execute an ordered sequence of image
    processing operations.

    Parameters
    ----------
    image:
        Input image.

    steps:
        List of processing operations.

    reference:
        Optional clean reference image.

    keep_stages:
        Store intermediate output images.

    evaluate_stages:
        Calculate quality metrics after each stage.

    Returns
    -------
    Dictionary containing:
        - Original image
        - Enhanced image
        - Processing stages
        - Before and after statistics
        - Quality improvement
        - Execution times
        - Processing configuration
    """

    start_total = perf_counter()

    # Validate configuration
    validate_pipeline(steps)

    # Prepare original image
    original = prepare_image(image)

    # Prepare reference if available
    reference_gray = (

        None

        if reference is None

        else prepare_image(reference)
    )

    # Analyze original input
    before_statistics = analyze_image(
        original,
        reference_gray
    )

    current = original.copy()

    stages = []

    # --------------------------------------------------------
    # Execute processing stages
    # --------------------------------------------------------

    for index, current_step in enumerate(
        steps,
        start=1
    ):

        # Skip disabled operations
        if not current_step.get(
            "enabled",
            True
        ):

            continue

        operation_name = current_step[
            "name"
        ]

        parameters = deepcopy(

            current_step.get(
                "params",
                {}
            )
        )

        start_operation = perf_counter()

        try:

            current = apply_operation(

                current,

                operation_name,

                parameters
            )

        except (TypeError, ValueError) as error:

            raise ValueError(

                f"Step {index} "

                f"({operation_name}): {error}"

            ) from error

        # Measure operation execution time
        elapsed_ms = (

            perf_counter()

            - start_operation

        ) * 1000.0

        # ----------------------------------------------------
        # Store intermediate results
        # ----------------------------------------------------

        stage_information = {

            "step": index,

            "name": operation_name,

            "params": parameters,

            "time_ms": elapsed_ms,

            "image": (

                current.copy()

                if keep_stages

                else None
            ),

            "metrics": (

                analyze_image(
                    current,
                    reference_gray
                )

                if evaluate_stages

                else None
            )
        }

        stages.append(
            stage_information
        )

    # --------------------------------------------------------
    # Analyze final processed image
    # --------------------------------------------------------

    after_statistics = analyze_image(
        current,
        reference_gray
    )

    # --------------------------------------------------------
    # Calculate quality improvement
    # --------------------------------------------------------

    improvement = (

        None

        if reference_gray is None

        else _improvement(
            before_statistics,
            after_statistics
        )
    )

    # --------------------------------------------------------
    # Calculate execution statistics
    # --------------------------------------------------------

    processing_time_ms = sum(

        stage["time_ms"]

        for stage in stages
    )

    total_time_ms = (

        perf_counter()

        - start_total

    ) * 1000.0

    # --------------------------------------------------------
    # Return all results
    # --------------------------------------------------------

    return {

        "original":
            original,

        "enhanced":
            current,

        "stages":
            stages,

        "before":
            before_statistics,

        "after":
            after_statistics,

        "improvement":
            improvement,

        "has_reference":
            reference_gray is not None,

        "configuration":
            deepcopy(steps),

        "total_steps":
            len(steps),

        "executed_steps":
            len(stages),

        "skipped_steps":
            len(steps) - len(stages),

        "processing_time_ms":
            processing_time_ms,

        "total_time_ms":
            total_time_ms
    }


# ============================================================
# 14. Predefined Pipeline Execution
# ============================================================

def run_preset(
    image,
    preset_name,
    reference=None,
    keep_stages=True,
    evaluate_stages=False
):
    """
    Execute one of the updated application presets.
    """

    result = run_pipeline(

        image=image,

        steps=get_preset(
            preset_name
        ),

        reference=reference,

        keep_stages=keep_stages,

        evaluate_stages=evaluate_stages
    )

    result["preset_name"] = preset_name

    return result


# ============================================================
# 15. Process an Image From File
# ============================================================

def process_image_file(
    input_path,
    steps,
    output_path=None,
    reference_path=None,
    keep_stages=True,
    evaluate_stages=False
):
    """
    Load, process and optionally save an image.
    """

    image = load_image(
        input_path
    )

    reference = (

        load_image(reference_path)

        if reference_path is not None

        else None
    )

    result = run_pipeline(

        image=image,

        steps=steps,

        reference=reference,

        keep_stages=keep_stages,

        evaluate_stages=evaluate_stages
    )

    if output_path is not None:

        save_image(

            result["enhanced"],

            output_path
        )

    return result


# ============================================================
# 16. Compare Multiple Pipelines
# ============================================================

def compare_pipelines(
    image,
    pipelines,
    reference=None,
    keep_stages=False
):
    """
    Compare multiple custom processing pipelines.

    Each pipeline starts with the same input image.
    """

    if (
        not isinstance(pipelines, dict)
        or not pipelines
    ):

        raise ValueError(
            "Expected a nonempty dictionary "
            "of pipelines."
        )

    results = {}

    for name, steps in pipelines.items():

        results[name] = run_pipeline(

            image=image,

            steps=steps,

            reference=reference,

            keep_stages=keep_stages
        )

    return results


# ============================================================
# 17. Compare Multiple Presets
# ============================================================

def compare_presets(
    image,
    preset_names,
    reference=None
):
    """
    Compare multiple predefined processing presets.
    """

    if (
        not isinstance(preset_names, list)
        or not preset_names
    ):

        raise ValueError(
            "Expected a nonempty list of presets."
        )

    results = {}

    for name in preset_names:

        results[name] = run_preset(

            image=image,

            preset_name=name,

            reference=reference,

            keep_stages=False
        )

    return results


# ============================================================
# 18. Generate Pipeline Summary
# ============================================================

def get_pipeline_summary(
    result
):
    """
    Extract numerical results without storing
    image arrays.

    Suitable for CSV export and Streamlit tables.
    """

    keys = (

        "total_steps",

        "executed_steps",

        "skipped_steps",

        "processing_time_ms",

        "total_time_ms",

        "has_reference"
    )

    summary = {

        key: result[key]

        for key in keys
    }

    summary["preset"] = result.get(
        "preset_name",
        "custom"
    )

    # Include before and after statistics
    for side in (
        "before",
        "after"
    ):

        for key, value in result[side].items():

            summary[
                f"{side}_{key}"
            ] = value

    # Include improvement statistics
    summary.update(
        result["improvement"] or {}
    )

    return summary


# ============================================================
# 19. Print Processing Summary
# ============================================================

def print_pipeline_summary(
    result
):
    """
    Display pipeline results in the terminal.
    """

    print("\n" + "=" * 65)

    print("CLEARDOC PROCESSING PIPELINE")

    print("=" * 65)

    print(
        "Preset:",
        result.get("preset_name", "custom")
    )

    print(
        "Total steps:",
        result["total_steps"]
    )

    print(
        "Executed steps:",
        result["executed_steps"]
    )

    print(
        "Skipped steps:",
        result["skipped_steps"]
    )

    print(
        "Reference available:",
        result["has_reference"]
    )

    # --------------------------------------------------------
    # Processing stages
    # --------------------------------------------------------

    print("\nProcessing Stages")

    print("-" * 65)

    for stage in result["stages"]:

        print(
            f"Step {stage['step']}: "
            f"{stage['name']}"
        )

        print(
            f"Parameters: {stage['params']}"
        )

        print(
            f"Execution time: "
            f"{stage['time_ms']:.4f} ms"
        )

        print("-" * 65)

    # --------------------------------------------------------
    # Image statistics
    # --------------------------------------------------------

    print("\nImage Statistics")

    print("-" * 65)

    metric_names = [

        "brightness",

        "rms_contrast",

        "entropy",

        "MSE",

        "RMSE",

        "MAE",

        "PSNR_dB",

        "SSIM",

        "edge_preservation"
    ]

    print(
        f"{'Metric':<25}"
        f"{'Before':>15}"
        f"{'After':>15}"
    )

    for metric_name in metric_names:

        if (

            metric_name in result["before"]

            and metric_name in result["after"]
        ):

            before = result["before"][
                metric_name
            ]

            after = result["after"][
                metric_name
            ]

            print(

                f"{metric_name:<25}"

                f"{before:>15.4f}"

                f"{after:>15.4f}"
            )

    # --------------------------------------------------------
    # Quality improvement
    # --------------------------------------------------------

    if result["improvement"] is not None:

        improvement = result[
            "improvement"
        ]

        print("\nQuality Improvement")

        print("-" * 65)

        mse_reduction = improvement[
            "MSE_reduction_percent"
        ]

        if mse_reduction is not None:

            print(
                f"MSE reduction: "
                f"{mse_reduction:.4f}%"
            )

        else:

            print(
                "MSE reduction: Undefined"
            )

        print(

            f"PSNR gain: "

            f"{improvement['PSNR_gain_dB']:.4f} dB"
        )

        print(

            f"SSIM gain: "

            f"{improvement['SSIM_gain']:.4f}"
        )

        print(

            f"Edge preservation gain: "

            f"{improvement['edge_gain']:.4f}"
        )

    # --------------------------------------------------------
    # Execution time
    # --------------------------------------------------------

    print("\nExecution Time")

    print("-" * 65)

    print(
        f"Processing time: "
        f"{result['processing_time_ms']:.4f} ms"
    )

    print(
        f"Total time: "
        f"{result['total_time_ms']:.4f} ms"
    )

    print("=" * 65)