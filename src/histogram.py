import cv2
import numpy as np

from src.analysis import calculate_histogram


def _validate_image(image: np.ndarray) -> None:
    """
    Validate that the input is a non-empty
    8-bit grayscale image.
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
            "Image must be grayscale."
        )

    if image.dtype != np.uint8:
        raise ValueError(
            "Image must be of type uint8."
        )


def calculate_pdf(
    image: np.ndarray
) -> np.ndarray:
    """
    Calculate the Probability Density Function
    of grayscale intensity levels.
    """

    _validate_image(image)

    histogram = calculate_histogram(image)

    total_pixels = image.size

    pdf = histogram.astype(np.float64) / total_pixels

    return pdf


def calculate_cdf(
    image: np.ndarray
) -> np.ndarray:
    """
    Calculate the Cumulative Distribution Function
    manually from the normalized histogram.
    """

    _validate_image(image)

    pdf = calculate_pdf(image)

    cdf = np.zeros(256, dtype=np.float64)

    cumulative_probability = 0.0

    for intensity in range(256):

        cumulative_probability += pdf[intensity]

        cdf[intensity] = cumulative_probability

    return cdf


def calculate_mapping(
    image: np.ndarray
) -> np.ndarray:
    """
    Calculate the histogram equalization
    transformation lookup table.

    Uses CDF minimum normalization to match
    OpenCV's equalization approach.
    """

    _validate_image(image)

    histogram = calculate_histogram(image)

    # Calculate cumulative pixel counts
    cumulative_counts = np.zeros(
        256,
        dtype=np.int64
    )

    cumulative_sum = 0

    for intensity in range(256):

        cumulative_sum += histogram[intensity]

        cumulative_counts[intensity] = (
            cumulative_sum
        )

    # Find the first non-zero intensity
    nonzero_levels = np.flatnonzero(histogram)

    first_level = nonzero_levels[0]

    cdf_min = cumulative_counts[first_level]

    total_pixels = image.size

    # Handle constant images
    if total_pixels == cdf_min:

        return np.arange(
            256,
            dtype=np.uint8
        )

    # Create lookup table
    mapping = np.zeros(
        256,
        dtype=np.uint8
    )

    # Calculate scaling factor
    scale = np.float32(
        255.0 / (total_pixels - cdf_min)
    )

    for intensity in range(first_level, 256):

        value = (
            cumulative_counts[intensity]
            - cdf_min
        )

        transformed_value = (
            np.float32(value) * scale
        )

        mapping[intensity] = np.clip(
            np.rint(transformed_value),
            0,
            255
        )

    return mapping


def histogram_equalization(
    image: np.ndarray
) -> np.ndarray:
    """
    Perform histogram equalization from scratch
    using NumPy.

    No built-in histogram equalization function
    is used in this implementation.
    """

    _validate_image(image)

    # Calculate intensity transformation mapping
    mapping = calculate_mapping(image)

    # Apply mapping to every pixel
    equalized_image = mapping[image]

    return equalized_image


def histogram_equalization_opencv(
    image: np.ndarray
) -> np.ndarray:
    """
    Perform histogram equalization using OpenCV.

    This implementation is used for comparison
    with the manual implementation.
    """

    _validate_image(image)

    equalized_image = cv2.equalizeHist(image)

    return equalized_image


def compare_equalization(
    image: np.ndarray
) -> dict:
    """
    Compare manual histogram equalization
    with OpenCV histogram equalization.
    """

    _validate_image(image)

    # Manual implementation
    manual_result = histogram_equalization(
        image
    )

    # OpenCV implementation
    opencv_result = histogram_equalization_opencv(
        image
    )

    # Convert before subtraction to avoid
    # unsigned integer overflow
    difference = np.abs(
        manual_result.astype(np.int16)
        - opencv_result.astype(np.int16)
    )

    # Calculate comparison statistics
    total_pixels = image.size

    different_pixels = int(
        np.count_nonzero(difference)
    )

    matching_pixels = (
        total_pixels - different_pixels
    )

    match_percentage = (
        matching_pixels / total_pixels
    ) * 100

    max_difference = int(
        np.max(difference)
    )

    mean_difference = float(
        np.mean(difference)
    )

    mse = float(
        np.mean(
            difference.astype(np.float64) ** 2
        )
    )

    identical = np.array_equal(
        manual_result,
        opencv_result
    )

    comparison = {
        "total_pixels": int(total_pixels),

        "matching_pixels": int(matching_pixels),

        "different_pixels": different_pixels,

        "match_percentage": float(
            match_percentage
        ),

        "max_difference": max_difference,

        "mean_absolute_difference":
            mean_difference,

        "mse": mse,

        "identical": bool(identical)
    }

    return comparison