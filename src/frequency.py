import numpy as np


# ==========================================
# Image validation
# ==========================================

def _validate_image(image: np.ndarray) -> None:
    """
    Validate a non-empty 8-bit grayscale image.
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


# ==========================================
# Shape validation
# ==========================================

def _validate_shape(
    shape: tuple[int, int]
) -> None:
    """
    Validate frequency filter dimensions.
    """

    if not isinstance(shape, tuple) or len(shape) != 2:
        raise ValueError(
            "Shape must contain height and width."
        )

    for dimension in shape:

        if not isinstance(
            dimension,
            (int, np.integer)
        ) or dimension <= 0:

            raise ValueError(
                "Dimensions must be positive integers."
            )


# ==========================================
# Cutoff frequency validation
# ==========================================

def _validate_cutoff(
    cutoff: float
) -> None:
    """
    Validate the cutoff frequency.
    """

    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError(
            "Cutoff frequency must be finite "
            "and greater than zero."
        )


# ==========================================
# Butterworth order validation
# ==========================================

def _validate_order(
    order: int
) -> None:
    """
    Validate the Butterworth filter order.
    """

    if type(order) is not int or order < 1:
        raise ValueError(
            "Filter order must be a positive integer."
        )


# ==========================================
# Convert image to uint8
# ==========================================

def _to_uint8(
    image: np.ndarray
) -> np.ndarray:
    """
    Round and clip intensity values
    to the range [0, 255].
    """

    return np.clip(
        np.rint(image),
        0,
        255
    ).astype(np.uint8)


# ==========================================
# Normalize image for visualization
# ==========================================

def normalize_for_display(
    image: np.ndarray
) -> np.ndarray:
    """
    Normalize a real-valued array to [0, 255]
    for visualization purposes only.
    """

    if not isinstance(image, np.ndarray):
        raise TypeError(
            "Input must be a NumPy array."
        )

    if image.size == 0:
        raise ValueError(
            "Input cannot be empty."
        )

    if np.iscomplexobj(image):
        raise ValueError(
            "Input must contain real values."
        )

    image_float = image.astype(np.float64)

    if not np.all(np.isfinite(image_float)):
        raise ValueError(
            "Input contains non-finite values."
        )

    minimum = np.min(image_float)

    maximum = np.max(image_float)

    if np.isclose(maximum, minimum):

        return np.zeros(
            image.shape,
            dtype=np.uint8
        )

    normalized = (
        (image_float - minimum)
        / (maximum - minimum)
    ) * 255.0

    return _to_uint8(normalized)


# ==========================================
# Forward Fourier Transform
# ==========================================

def compute_fft(
    image: np.ndarray
) -> np.ndarray:
    """
    Compute the two-dimensional Fourier transform
    and center the zero-frequency component.
    """

    _validate_image(image)

    image_float = image.astype(np.float64)

    # Apply 2D FFT
    frequency_image = np.fft.fft2(
        image_float
    )

    # Move zero frequency to the center
    centered_fft = np.fft.fftshift(
        frequency_image
    )

    return centered_fft


# ==========================================
# Inverse Fourier Transform
# ==========================================

def compute_ifft(
    centered_fft: np.ndarray
) -> np.ndarray:
    """
    Convert a centered Fourier spectrum
    back to the spatial domain.

    Returns signed floating-point values.
    """

    if not isinstance(centered_fft, np.ndarray):
        raise TypeError(
            "Spectrum must be a NumPy array."
        )

    if centered_fft.ndim != 2:
        raise ValueError(
            "Spectrum must be two-dimensional."
        )

    if centered_fft.size == 0:
        raise ValueError(
            "Spectrum cannot be empty."
        )

    # Restore zero frequency position
    unshifted_fft = np.fft.ifftshift(
        centered_fft
    )

    # Apply inverse FFT
    spatial_image = np.fft.ifft2(
        unshifted_fft
    )

    # Discard numerical imaginary residuals
    return np.real(spatial_image)


# ==========================================
# Magnitude spectrum
# ==========================================

def magnitude_spectrum(
    centered_fft: np.ndarray,
    logarithmic: bool = True
) -> np.ndarray:
    """
    Calculate and normalize the magnitude
    spectrum for visualization.
    """

    if not isinstance(centered_fft, np.ndarray):
        raise TypeError(
            "Spectrum must be a NumPy array."
        )

    if centered_fft.ndim != 2:
        raise ValueError(
            "Spectrum must be two-dimensional."
        )

    if centered_fft.size == 0:
        raise ValueError(
            "Spectrum cannot be empty."
        )

    # Calculate magnitude
    magnitude = np.abs(centered_fft)

    # Logarithmic compression
    if logarithmic:

        magnitude = np.log1p(magnitude)

    return normalize_for_display(
        magnitude
    )


# ==========================================
# Phase spectrum
# ==========================================

def phase_spectrum(
    centered_fft: np.ndarray
) -> np.ndarray:
    """
    Calculate the phase spectrum in radians.
    """

    if not isinstance(centered_fft, np.ndarray):
        raise TypeError(
            "Spectrum must be a NumPy array."
        )

    if centered_fft.ndim != 2:
        raise ValueError(
            "Spectrum must be two-dimensional."
        )

    if centered_fft.size == 0:
        raise ValueError(
            "Spectrum cannot be empty."
        )

    return np.angle(centered_fft)


# ==========================================
# Frequency distance matrix
# ==========================================

def create_distance_matrix(
    shape: tuple[int, int]
) -> np.ndarray:
    """
    Calculate the Euclidean distance from
    each frequency coordinate to the center.

    Distances are measured in frequency bins.
    """

    _validate_shape(shape)

    height, width = shape

    center_row = height // 2

    center_col = width // 2

    rows = np.arange(
        height,
        dtype=np.float64
    ) - center_row

    cols = np.arange(
        width,
        dtype=np.float64
    ) - center_col

    distance = np.sqrt(
        rows[:, np.newaxis] ** 2
        + cols[np.newaxis, :] ** 2
    )

    return distance


# ==========================================
# Ideal Low-Pass Filter (ILPF)
# ==========================================

def ideal_low_pass_filter(
    shape: tuple[int, int],
    cutoff: float
) -> np.ndarray:
    """
    Create an Ideal Low-Pass Filter.

    H(u,v) = 1 when D(u,v) <= D0
    H(u,v) = 0 otherwise
    """

    _validate_shape(shape)

    _validate_cutoff(cutoff)

    distance = create_distance_matrix(
        shape
    )

    mask = (
        distance <= cutoff
    ).astype(np.float64)

    return mask


# ==========================================
# Gaussian Low-Pass Filter (GLPF)
# ==========================================

def gaussian_low_pass_filter(
    shape: tuple[int, int],
    cutoff: float
) -> np.ndarray:
    """
    Create a Gaussian Low-Pass Filter.

    H(u,v) = exp(-D^2 / (2 * D0^2))
    """

    _validate_shape(shape)

    _validate_cutoff(cutoff)

    distance = create_distance_matrix(
        shape
    )

    mask = np.exp(
        -(distance ** 2)
        / (2.0 * cutoff ** 2)
    )

    return mask


# ==========================================
# Butterworth Low-Pass Filter (BLPF)
# ==========================================

def butterworth_low_pass_filter(
    shape: tuple[int, int],
    cutoff: float,
    order: int = 2
) -> np.ndarray:
    """
    Create a Butterworth Low-Pass Filter.

    H(u,v) = 1 / (1 + (D / D0)^(2n))
    """

    _validate_shape(shape)

    _validate_cutoff(cutoff)

    _validate_order(order)

    distance = create_distance_matrix(
        shape
    )

    ratio = distance / cutoff

    with np.errstate(over="ignore"):

        mask = 1.0 / (
            1.0 + np.power(
                ratio,
                2 * order
            )
        )

    return mask


# ==========================================
# Ideal High-Pass Filter (IHPF)
# ==========================================

def ideal_high_pass_filter(
    shape: tuple[int, int],
    cutoff: float
) -> np.ndarray:
    """
    Create an Ideal High-Pass Filter.
    """

    low_pass = ideal_low_pass_filter(
        shape,
        cutoff
    )

    high_pass = 1.0 - low_pass

    return high_pass


# ==========================================
# Gaussian High-Pass Filter (GHPF)
# ==========================================

def gaussian_high_pass_filter(
    shape: tuple[int, int],
    cutoff: float
) -> np.ndarray:
    """
    Create a Gaussian High-Pass Filter.
    """

    low_pass = gaussian_low_pass_filter(
        shape,
        cutoff
    )

    high_pass = 1.0 - low_pass

    return high_pass


# ==========================================
# Butterworth High-Pass Filter (BHPF)
# ==========================================

def butterworth_high_pass_filter(
    shape: tuple[int, int],
    cutoff: float,
    order: int = 2
) -> np.ndarray:
    """
    Create a Butterworth High-Pass Filter.
    """

    low_pass = butterworth_low_pass_filter(
        shape,
        cutoff,
        order
    )

    high_pass = 1.0 - low_pass

    return high_pass


# ==========================================
# Frequency filter selection
# ==========================================

def create_frequency_filter(
    shape: tuple[int, int],
    filter_type: str,
    cutoff: float,
    order: int = 2
) -> np.ndarray:
    """
    Create a frequency-domain filter
    based on the selected filter type.

    Supported filters:
        ideal_low
        gaussian_low
        butterworth_low
        ideal_high
        gaussian_high
        butterworth_high
    """

    _validate_shape(shape)

    _validate_cutoff(cutoff)

    if not isinstance(filter_type, str):
        raise TypeError(
            "Filter type must be a string."
        )

    filter_type = filter_type.lower().strip()

    if filter_type == "ideal_low":

        return ideal_low_pass_filter(
            shape,
            cutoff
        )

    elif filter_type == "gaussian_low":

        return gaussian_low_pass_filter(
            shape,
            cutoff
        )

    elif filter_type == "butterworth_low":

        return butterworth_low_pass_filter(
            shape,
            cutoff,
            order
        )

    elif filter_type == "ideal_high":

        return ideal_high_pass_filter(
            shape,
            cutoff
        )

    elif filter_type == "gaussian_high":

        return gaussian_high_pass_filter(
            shape,
            cutoff
        )

    elif filter_type == "butterworth_high":

        return butterworth_high_pass_filter(
            shape,
            cutoff,
            order
        )

    else:

        raise ValueError(
            f"Unsupported filter type: {filter_type}"
        )


# ==========================================
# Apply mask to frequency spectrum
# ==========================================

def apply_frequency_mask(
    centered_fft: np.ndarray,
    mask: np.ndarray
) -> np.ndarray:
    """
    Multiply a centered Fourier spectrum
    by a frequency-domain filter mask.
    """

    if not isinstance(centered_fft, np.ndarray):
        raise TypeError(
            "Spectrum must be a NumPy array."
        )

    if not isinstance(mask, np.ndarray):
        raise TypeError(
            "Mask must be a NumPy array."
        )

    if centered_fft.ndim != 2 or mask.ndim != 2:
        raise ValueError(
            "Spectrum and mask must be two-dimensional."
        )

    if centered_fft.shape != mask.shape:
        raise ValueError(
            "Spectrum and mask must have "
            "the same dimensions."
        )

    if not np.all(np.isfinite(mask)):
        raise ValueError(
            "Mask contains non-finite values."
        )

    filtered_spectrum = centered_fft * mask

    return filtered_spectrum


# ==========================================
# General frequency domain filtering
# ==========================================

def apply_frequency_filter(
    image: np.ndarray,
    filter_type: str,
    cutoff: float,
    order: int = 2,
    padding: int = 0
) -> np.ndarray:
    """
    Apply frequency-domain filtering.

    Returns floating-point spatial output
    without clipping.

    Optional reflected padding reduces
    boundary discontinuities.
    """

    _validate_image(image)

    if type(padding) is not int or padding < 0:
        raise ValueError(
            "Padding must be a non-negative integer."
        )

    height, width = image.shape

    # Optional boundary padding
    if padding > 0:

        working_image = np.pad(
            image,
            pad_width=padding,
            mode="reflect"
        )

    else:

        working_image = image

    # Step 1: Fourier transform
    centered_fft = compute_fft(
        working_image
    )

    # Step 2: Create frequency mask
    mask = create_frequency_filter(
        shape=working_image.shape,
        filter_type=filter_type,
        cutoff=cutoff,
        order=order
    )

    # Step 3: Apply filter
    filtered_fft = apply_frequency_mask(
        centered_fft,
        mask
    )

    # Step 4: Inverse Fourier transform
    filtered_image = compute_ifft(
        filtered_fft
    )

    # Step 5: Remove padding
    if padding > 0:

        filtered_image = filtered_image[
            padding:padding + height,
            padding:padding + width
        ]

    return filtered_image


# ==========================================
# Frequency domain smoothing
# ==========================================

def frequency_smoothing(
    image: np.ndarray,
    filter_type: str = "gaussian_low",
    cutoff: float = 50,
    order: int = 2,
    padding: int = 0
) -> np.ndarray:
    """
    Smooth an image using a low-pass filter.

    Returns a uint8 grayscale image.
    """

    _validate_image(image)

    if not isinstance(filter_type, str):
        raise TypeError(
            "Filter type must be a string."
        )

    filter_type = filter_type.lower().strip()

    supported_filters = {
        "ideal_low",
        "gaussian_low",
        "butterworth_low"
    }

    if filter_type not in supported_filters:

        raise ValueError(
            "A low-pass filter is required."
        )

    smoothed_image = apply_frequency_filter(
        image=image,
        filter_type=filter_type,
        cutoff=cutoff,
        order=order,
        padding=padding
    )

    return _to_uint8(smoothed_image)


# ==========================================
# Frequency domain edge extraction
# ==========================================

def frequency_edges(
    image: np.ndarray,
    filter_type: str = "gaussian_high",
    cutoff: float = 50,
    order: int = 2,
    padding: int = 0
) -> np.ndarray:
    """
    Extract high-frequency details.

    Return normalized absolute responses
    for visualization.
    """

    _validate_image(image)

    if not isinstance(filter_type, str):
        raise TypeError(
            "Filter type must be a string."
        )

    filter_type = filter_type.lower().strip()

    supported_filters = {
        "ideal_high",
        "gaussian_high",
        "butterworth_high"
    }

    if filter_type not in supported_filters:

        raise ValueError(
            "A high-pass filter is required."
        )

    high_frequency = apply_frequency_filter(
        image=image,
        filter_type=filter_type,
        cutoff=cutoff,
        order=order,
        padding=padding
    )

    absolute_response = np.abs(
        high_frequency
    )

    return normalize_for_display(
        absolute_response
    )


# ==========================================
# Frequency domain sharpening
# ==========================================

def frequency_sharpening(
    image: np.ndarray,
    filter_type: str = "gaussian_high",
    cutoff: float = 50,
    alpha: float = 1.0,
    order: int = 2,
    padding: int = 0
) -> np.ndarray:
    """
    Sharpen an image by adding high-frequency
    details to the original image.

    Formula:
        g(x,y) = f(x,y) + alpha * h(x,y)
    """

    _validate_image(image)

    if not np.isfinite(alpha) or alpha < 0:

        raise ValueError(
            "Alpha must be finite and non-negative."
        )

    if not isinstance(filter_type, str):
        raise TypeError(
            "Filter type must be a string."
        )

    filter_type = filter_type.lower().strip()

    supported_filters = {
        "ideal_high",
        "gaussian_high",
        "butterworth_high"
    }

    if filter_type not in supported_filters:

        raise ValueError(
            "A high-pass filter is required."
        )

    high_frequency = apply_frequency_filter(
        image=image,
        filter_type=filter_type,
        cutoff=cutoff,
        order=order,
        padding=padding
    )

    original_float = image.astype(
        np.float64
    )

    sharpened_image = (
        original_float
        + alpha * high_frequency
    )

    return _to_uint8(sharpened_image)


# ==========================================
# FFT reconstruction verification
# ==========================================

def verify_fft_reconstruction(
    image: np.ndarray
) -> dict:
    """
    Verify that applying FFT followed by IFFT
    recovers the original image.
    """

    _validate_image(image)

    centered_fft = compute_fft(image)

    reconstructed = compute_ifft(
        centered_fft
    )

    reconstructed_uint8 = _to_uint8(
        reconstructed
    )

    original_float = image.astype(
        np.float64
    )

    difference = np.abs(
        original_float - reconstructed
    )

    mean_error = float(
        np.mean(difference)
    )

    maximum_error = float(
        np.max(difference)
    )

    mse = float(
        np.mean(difference ** 2)
    )

    identical = np.array_equal(
        image,
        reconstructed_uint8
    )

    different_pixels = int(
        np.count_nonzero(
            image != reconstructed_uint8
        )
    )

    total_pixels = image.size

    match_percentage = (
        (total_pixels - different_pixels)
        / total_pixels
    ) * 100

    return {

        "total_pixels":
            int(total_pixels),

        "different_pixels":
            different_pixels,

        "match_percentage":
            float(match_percentage),

        "mean_error":
            mean_error,

        "maximum_error":
            maximum_error,

        "mse":
            mse,

        "identical_after_rounding":
            bool(identical)
    }