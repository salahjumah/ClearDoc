"""
ClearDoc - Image Quality Metrics
================================

Implementation of classical image quality assessment
metrics using Python and NumPy.

Full-reference metrics:
    - Mean Squared Error (MSE)
    - Root Mean Squared Error (RMSE)
    - Mean Absolute Error (MAE)
    - Peak Signal-to-Noise Ratio (PSNR)
    - Structural Similarity Index (SSIM)
    - Edge Preservation Score

No-reference statistics:
    - Shannon Entropy
    - RMS Contrast
    - Mean Brightness

All image inputs are expected to be grayscale
images with intensity values in the range [0, 255].
"""

import numpy as np


# ============================================================
# Constants
# ============================================================

MAX_INTENSITY = 255.0

EPSILON = 1e-10

DEFAULT_WINDOW_SIZE = 7

DEFAULT_EDGE_THRESHOLD = 20.0


# ============================================================
# 1. Image Validation
# ============================================================

def validate_image(
    image: np.ndarray
) -> None:
    """
    Validate a grayscale image.
    """

    if not isinstance(image, np.ndarray):
        raise TypeError(
            "Image must be a NumPy array."
        )

    if image.size == 0:
        raise ValueError(
            "Image cannot be empty."
        )

    if image.ndim != 2:
        raise ValueError(
            "Image must be a 2D grayscale image."
        )

    if image.dtype.kind not in "uif":
        raise TypeError(
            "Image must contain real numeric values."
        )

    if not np.all(np.isfinite(image)):
        raise ValueError(
            "Image contains NaN or infinite values."
        )

    if np.min(image) < 0 or np.max(image) > 255:
        raise ValueError(
            "Image intensities must be in [0, 255]."
        )


def validate_image_pair(
    reference: np.ndarray,
    processed: np.ndarray
) -> None:
    """
    Validate two images before comparison.
    """

    validate_image(reference)
    validate_image(processed)

    if reference.shape != processed.shape:
        raise ValueError(
            "Reference and processed images "
            "must have identical dimensions."
        )


# ============================================================
# 2. Mean Squared Error (MSE)
# ============================================================

def calculate_mse(
    reference: np.ndarray,
    processed: np.ndarray
) -> float:
    """
    Calculate Mean Squared Error.

    MSE = mean((reference - processed)^2)

    Lower values indicate smaller reconstruction errors.
    """

    validate_image_pair(
        reference,
        processed
    )

    reference_float = reference.astype(np.float64)

    processed_float = processed.astype(np.float64)

    difference = reference_float - processed_float

    squared_error = difference ** 2

    mse = np.mean(squared_error)

    return float(mse)


# ============================================================
# 3. Root Mean Squared Error (RMSE)
# ============================================================

def calculate_rmse(
    reference: np.ndarray,
    processed: np.ndarray
) -> float:
    """
    Calculate Root Mean Squared Error.
    """

    mse = calculate_mse(
        reference,
        processed
    )

    return float(np.sqrt(mse))


# ============================================================
# 4. Mean Absolute Error (MAE)
# ============================================================

def calculate_mae(
    reference: np.ndarray,
    processed: np.ndarray
) -> float:
    """
    Calculate Mean Absolute Error.
    """

    validate_image_pair(
        reference,
        processed
    )

    reference_float = reference.astype(np.float64)

    processed_float = processed.astype(np.float64)

    absolute_error = np.abs(
        reference_float - processed_float
    )

    return float(np.mean(absolute_error))


# ============================================================
# 5. Peak Signal-to-Noise Ratio (PSNR)
# ============================================================

def calculate_psnr(
    mse: float,
    max_intensity: float = MAX_INTENSITY
) -> float:
    """
    Calculate Peak Signal-to-Noise Ratio in decibels.

    PSNR = 10 * log10(MAX^2 / MSE)

    Identical images produce infinite PSNR.
    """

    if not np.isfinite(mse) or mse < 0:
        raise ValueError(
            "MSE must be finite and non-negative."
        )

    if (
        not np.isfinite(max_intensity)
        or max_intensity <= 0
    ):
        raise ValueError(
            "Maximum intensity must be positive."
        )

    if mse == 0:
        return float("inf")

    psnr = 10.0 * np.log10(
        (max_intensity ** 2) / mse
    )

    return float(psnr)


# ============================================================
# 6. Local Mean Using Integral Images
# ============================================================

def _local_mean(
    image: np.ndarray,
    window_size: int
) -> np.ndarray:
    """
    Compute local means using an integral image.

    Only complete windows are evaluated.
    """

    image_float = image.astype(
        np.float64,
        copy=False
    )

    integral = np.pad(
        image_float,
        ((1, 0), (1, 0)),
        mode="constant",
        constant_values=0
    )

    integral = np.cumsum(
        integral,
        axis=0
    )

    integral = np.cumsum(
        integral,
        axis=1
    )

    k = window_size

    window_sums = (
        integral[k:, k:]
        - integral[:-k, k:]
        - integral[k:, :-k]
        + integral[:-k, :-k]
    )

    return window_sums / (k ** 2)


# ============================================================
# 7. Structural Similarity Index (SSIM)
# ============================================================

def calculate_ssim(
    reference: np.ndarray,
    processed: np.ndarray,
    window_size: int = DEFAULT_WINDOW_SIZE,
    k1: float = 0.01,
    k2: float = 0.03,
    data_range: float = MAX_INTENSITY
) -> float:
    """
    Calculate local Structural Similarity Index.

    Uses a uniform sliding window and sample covariance.

    Default configuration:
        Window size = 7 x 7
        K1 = 0.01
        K2 = 0.03
        Data range = 255

    The final score is the mean of all valid
    local SSIM values.
    """

    validate_image_pair(
        reference,
        processed
    )

    if not isinstance(
        window_size,
        (int, np.integer)
    ):
        raise TypeError(
            "Window size must be an integer."
        )

    if window_size < 3 or window_size % 2 == 0:
        raise ValueError(
            "Window size must be odd and at least 3."
        )

    if window_size > min(reference.shape):
        raise ValueError(
            "Window size exceeds image dimensions."
        )

    if (
        not np.isfinite(k1)
        or not np.isfinite(k2)
        or k1 <= 0
        or k2 <= 0
    ):
        raise ValueError(
            "K1 and K2 must be positive and finite."
        )

    if not np.isfinite(data_range) or data_range <= 0:
        raise ValueError(
            "Data range must be positive and finite."
        )

    x = reference.astype(np.float64)

    y = processed.astype(np.float64)

    # Stabilization constants
    c1 = (k1 * data_range) ** 2

    c2 = (k2 * data_range) ** 2

    # Local means
    mu_x = _local_mean(
        x,
        window_size
    )

    mu_y = _local_mean(
        y,
        window_size
    )

    # Squared means
    mu_x_squared = mu_x ** 2

    mu_y_squared = mu_y ** 2

    mu_xy = mu_x * mu_y

    # Sample covariance correction
    number_of_pixels = window_size ** 2

    covariance_factor = (
        number_of_pixels
        / (number_of_pixels - 1)
    )

    # Local variances
    variance_x = covariance_factor * (
        _local_mean(x ** 2, window_size)
        - mu_x_squared
    )

    variance_y = covariance_factor * (
        _local_mean(y ** 2, window_size)
        - mu_y_squared
    )

    # Prevent small negative values caused by
    # floating-point rounding
    variance_x = np.maximum(
        variance_x,
        0.0
    )

    variance_y = np.maximum(
        variance_y,
        0.0
    )

    # Local covariance
    covariance_xy = covariance_factor * (
        _local_mean(x * y, window_size)
        - mu_xy
    )

    # SSIM numerator
    numerator = (
        (2 * mu_xy + c1)
        * (2 * covariance_xy + c2)
    )

    # SSIM denominator
    denominator = (
        (mu_x_squared + mu_y_squared + c1)
        * (variance_x + variance_y + c2)
    )

    # Local SSIM map
    ssim_map = numerator / denominator

    # Mean structural similarity
    ssim_value = np.mean(ssim_map)

    return float(
        np.clip(ssim_value, -1.0, 1.0)
    )


# ============================================================
# 8. Sobel Gradient Magnitude
# ============================================================

def calculate_gradient_magnitude(
    image: np.ndarray
) -> np.ndarray:
    """
    Calculate Sobel gradient magnitude from scratch.

    Reflection padding is used to handle boundaries.
    """

    validate_image(image)

    image_float = image.astype(np.float64)

    padded = np.pad(
        image_float,
        pad_width=1,
        mode="reflect"
    )

    # Horizontal Sobel gradient
    gx = (
        -padded[:-2, :-2]
        + padded[:-2, 2:]
        - 2 * padded[1:-1, :-2]
        + 2 * padded[1:-1, 2:]
        - padded[2:, :-2]
        + padded[2:, 2:]
    )

    # Vertical Sobel gradient
    gy = (
        -padded[:-2, :-2]
        - 2 * padded[:-2, 1:-1]
        - padded[:-2, 2:]
        + padded[2:, :-2]
        + 2 * padded[2:, 1:-1]
        + padded[2:, 2:]
    )

    magnitude = np.sqrt(
        gx ** 2 + gy ** 2
    )

    return magnitude


# ============================================================
# 9. Edge Preservation Score
# ============================================================

def calculate_edge_preservation(
    reference: np.ndarray,
    processed: np.ndarray,
    threshold: float = DEFAULT_EDGE_THRESHOLD
) -> float:
    """
    Calculate edge preservation using Sobel gradients.

    The score compares gradient magnitudes at
    meaningful reference edges.

    A score closer to 1 indicates better
    gradient magnitude preservation.
    """

    validate_image_pair(
        reference,
        processed
    )

    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError(
            "Edge threshold must be non-negative."
        )

    reference_gradient = (
        calculate_gradient_magnitude(reference)
    )

    processed_gradient = (
        calculate_gradient_magnitude(processed)
    )

    numerator = (
        2 * reference_gradient * processed_gradient
        + EPSILON
    )

    denominator = (
        reference_gradient ** 2
        + processed_gradient ** 2
        + EPSILON
    )

    similarity = numerator / denominator

    edge_mask = reference_gradient > threshold

    if np.any(edge_mask):

        score = np.mean(
            similarity[edge_mask]
        )

    else:

        score = np.mean(similarity)

    return float(
        np.clip(score, 0.0, 1.0)
    )


# ============================================================
# 10. Shannon Entropy
# ============================================================

def calculate_entropy(
    image: np.ndarray
) -> float:
    """
    Calculate Shannon entropy in bits.

    Floating-point intensities are rounded to
    the nearest 8-bit intensity level.

    Entropy = -sum(p * log2(p))
    """

    validate_image(image)

    image_uint8 = np.rint(image).astype(np.uint8)

    histogram = np.bincount(
        image_uint8.ravel(),
        minlength=256
    )

    probabilities = (
        histogram.astype(np.float64)
        / image_uint8.size
    )

    # Ignore zero probabilities
    probabilities = probabilities[
        probabilities > 0
    ]

    entropy = -np.sum(
        probabilities * np.log2(probabilities)
    )

    return float(entropy)


# ============================================================
# 11. RMS Contrast
# ============================================================

def calculate_rms_contrast(
    image: np.ndarray
) -> float:
    """
    Calculate RMS contrast using the standard
    deviation of image intensities.
    """

    validate_image(image)

    image_float = image.astype(np.float64)

    mean_intensity = np.mean(image_float)

    variance = np.mean(
        (image_float - mean_intensity) ** 2
    )

    return float(np.sqrt(variance))


# ============================================================
# 12. Mean Brightness
# ============================================================

def calculate_brightness(
    image: np.ndarray
) -> float:
    """
    Calculate average image intensity.
    """

    validate_image(image)

    return float(
        np.mean(image, dtype=np.float64)
    )


# ============================================================
# 13. Basic Image Quality Evaluation
# ============================================================

def evaluate_image(
    reference: np.ndarray,
    processed: np.ndarray
) -> dict:
    """
    Calculate the four primary comparison metrics.

    Compatible with the previous spatial
    filtering experiment.
    """

    validate_image_pair(
        reference,
        processed
    )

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


# ============================================================
# 14. No-Reference Image Evaluation
# ============================================================

def evaluate_no_reference(
    image: np.ndarray
) -> dict:
    """
    Calculate image statistics without requiring
    a clean reference image.
    """

    validate_image(image)

    return {
        "entropy": calculate_entropy(image),
        "rms_contrast": calculate_rms_contrast(image),
        "brightness": calculate_brightness(image)
    }


# ============================================================
# 15. Complete Image Quality Evaluation
# ============================================================

def evaluate_all_metrics(
    reference: np.ndarray,
    processed: np.ndarray
) -> dict:
    """
    Calculate all implemented quality metrics.
    """

    metrics = evaluate_image(
        reference,
        processed
    )

    metrics["RMSE"] = float(
        np.sqrt(metrics["MSE"])
    )

    metrics["MAE"] = calculate_mae(
        reference,
        processed
    )

    metrics.update(
        evaluate_no_reference(processed)
    )

    return metrics


# ============================================================
# 16. Enhancement Improvement Analysis
# ============================================================

def calculate_improvement(
    reference: np.ndarray,
    degraded: np.ndarray,
    enhanced: np.ndarray
) -> dict:
    """
    Compare image quality before and after enhancement.

    Positive improvement values indicate
    improvement for the corresponding metric.
    """

    validate_image_pair(
        reference,
        degraded
    )

    validate_image_pair(
        reference,
        enhanced
    )

    before = evaluate_image(
        reference,
        degraded
    )

    after = evaluate_image(
        reference,
        enhanced
    )

    mse_before = before["MSE"]

    mse_after = after["MSE"]

    # Percentage reduction is undefined
    # when the original error is zero
    if mse_before == 0:

        mse_reduction = None

    else:

        mse_reduction = (
            (mse_before - mse_after)
            / mse_before
        ) * 100.0

    # Avoid infinity minus infinity
    if mse_before == 0 and mse_after == 0:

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
        "MSE_before": mse_before,
        "MSE_after": mse_after,
        "MSE_reduction_percent": mse_reduction,

        "PSNR_before_dB": before["PSNR_dB"],
        "PSNR_after_dB": after["PSNR_dB"],
        "PSNR_gain_dB": psnr_gain,

        "SSIM_before": before["SSIM"],
        "SSIM_after": after["SSIM"],
        "SSIM_gain": ssim_gain,

        "edge_before": before["edge_preservation"],
        "edge_after": after["edge_preservation"],
        "edge_gain": edge_gain
    }