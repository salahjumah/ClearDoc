import numpy as np


def _validate_image(image: np.ndarray) -> None:
    """
    Validate that the input image is a non-empty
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
            "Image must be a grayscale image."
        )

    if image.dtype != np.uint8:
        raise ValueError(
            "Image must be of type uint8."
        )


def _to_uint8(image: np.ndarray) -> np.ndarray:
    """
    Round and clip intensity values to [0, 255]
    before converting them to uint8.
    """

    return np.clip(
        np.rint(image),
        0,
        255
    ).astype(np.uint8)


def gamma_correction(
    image: np.ndarray,
    gamma: float = 1.0,
    c: float = 1.0
) -> np.ndarray:
    """
    Apply power-law (gamma) transformation.

    Formula:
        s = c * (r ** gamma)

    Parameters:
        image: Input grayscale image.
        gamma: Gamma exponent.
        c: Scaling constant.

    Returns:
        Gamma-corrected grayscale image.
    """

    _validate_image(image)

    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError(
            "Gamma must be finite and greater than zero."
        )

    if not np.isfinite(c) or c <= 0:
        raise ValueError(
            "Scaling constant must be finite and positive."
        )

    # Convert image to floating-point values
    image_float = image.astype(np.float64)

    # Normalize intensity values to [0, 1]
    normalized_image = image_float / 255.0

    # Apply gamma transformation
    corrected_image = c * np.power(
        normalized_image,
        gamma
    )

    # Restore intensity range to [0, 255]
    corrected_image = corrected_image * 255.0

    return _to_uint8(corrected_image)


def contrast_stretching(
    image: np.ndarray,
    output_min: int = 0,
    output_max: int = 255
) -> np.ndarray:
    """
    Apply linear contrast stretching.

    Formula:
        s = ((r - r_min) / (r_max - r_min))
            * (s_max - s_min) + s_min

    Parameters:
        image: Input grayscale image.
        output_min: Minimum output intensity.
        output_max: Maximum output intensity.

    Returns:
        Contrast-stretched grayscale image.
    """

    _validate_image(image)

    if not (
        0 <= output_min < output_max <= 255
    ):
        raise ValueError(
            "Output range must satisfy "
            "0 <= output_min < output_max <= 255."
        )

    # Convert to floating-point values
    image_float = image.astype(np.float64)

    # Calculate minimum and maximum intensities
    input_min = np.min(image_float)
    input_max = np.max(image_float)

    # Avoid division by zero for constant images
    if input_min == input_max:
        return image.copy()

    # Normalize the original intensity range
    normalized_image = (
        (image_float - input_min)
        / (input_max - input_min)
    )

    # Stretch intensity values to the output range
    stretched_image = (
        normalized_image
        * (output_max - output_min)
        + output_min
    )

    return _to_uint8(stretched_image)


def negative_transformation(
    image: np.ndarray
) -> np.ndarray:
    """
    Apply negative intensity transformation.

    Formula:
        s = (L - 1) - r

    For an 8-bit image:
        s = 255 - r

    Parameters:
        image: Input grayscale image.

    Returns:
        Negative grayscale image.
    """

    _validate_image(image)

    negative_image = 255 - image

    return negative_image


def log_transformation(
    image: np.ndarray,
    c: float | None = None
) -> np.ndarray:
    """
    Apply logarithmic intensity transformation.

    Formula:
        s = c * log(1 + r)

    Parameters:
        image: Input grayscale image.
        c: Logarithmic scaling constant.
           If None, calculate it automatically.

    Returns:
        Log-transformed grayscale image.
    """

    _validate_image(image)

    # Convert to floating-point values
    image_float = image.astype(np.float64)

    # Calculate the default scaling constant
    if c is None:

        c = 255.0 / np.log1p(255.0)

    if not np.isfinite(c) or c <= 0:
        raise ValueError(
            "Scaling constant must be finite and positive."
        )

    # Apply logarithmic transformation
    log_image = c * np.log1p(image_float)

    return _to_uint8(log_image)