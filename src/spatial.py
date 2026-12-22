import cv2
import numpy as np

from numpy.lib.stride_tricks import sliding_window_view


# ==========================================
# Image validation
# ==========================================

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


# ==========================================
# Kernel size validation
# ==========================================

def _validate_kernel_size(
    kernel_size: int
) -> None:
    """
    Validate that the kernel size is
    a positive odd integer.
    """

    if type(kernel_size) is not int:
        raise TypeError(
            "Kernel size must be an integer."
        )

    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError(
            "Kernel size must be a positive odd integer."
        )


# ==========================================
# Convert output to uint8
# ==========================================

def _to_uint8(image: np.ndarray) -> np.ndarray:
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
# Boundary handling
# ==========================================

def pad_image(
    image: np.ndarray,
    padding: int,
    mode: str = "reflect"
) -> np.ndarray:
    """
    Apply explicit boundary padding.

    Supported modes:
        reflect: Mirror pixels without repeating
                 the boundary pixel.
        replicate: Repeat boundary pixels.
        zero: Add zero-valued pixels.
    """

    _validate_image(image)

    if type(padding) is not int or padding < 0:
        raise ValueError(
            "Padding must be a non-negative integer."
        )

    if mode == "reflect":

        padded_image = np.pad(
            image,
            pad_width=padding,
            mode="reflect"
        )

    elif mode == "replicate":

        padded_image = np.pad(
            image,
            pad_width=padding,
            mode="edge"
        )

    elif mode == "zero":

        padded_image = np.pad(
            image,
            pad_width=padding,
            mode="constant",
            constant_values=0
        )

    else:

        raise ValueError(
            "Unsupported padding mode."
        )

    return padded_image


# ==========================================
# OpenCV boundary mode mapping
# ==========================================

def _get_opencv_border(
    mode: str
) -> int:
    """
    Convert padding mode to its
    equivalent OpenCV border type.
    """

    border_types = {
        "reflect": cv2.BORDER_REFLECT_101,
        "replicate": cv2.BORDER_REPLICATE,
        "zero": cv2.BORDER_CONSTANT
    }

    if mode not in border_types:
        raise ValueError(
            "Unsupported padding mode."
        )

    return border_types[mode]


# ==========================================
# 2D convolution from scratch
# ==========================================

def convolution_2d(
    image: np.ndarray,
    kernel: np.ndarray,
    padding_mode: str = "reflect"
) -> np.ndarray:
    """
    Perform 2D convolution from scratch
    using NumPy operations.

    The kernel is flipped horizontally
    and vertically before convolution.

    Returns:
        Floating-point convolution result
        without clipping negative values.
    """

    _validate_image(image)

    if not isinstance(kernel, np.ndarray):
        raise TypeError(
            "Kernel must be a NumPy array."
        )

    if kernel.ndim != 2:
        raise ValueError(
            "Kernel must be two-dimensional."
        )

    kernel_height, kernel_width = kernel.shape

    if kernel_height != kernel_width:
        raise ValueError(
            "Kernel must be square."
        )

    _validate_kernel_size(kernel_height)

    if not np.all(np.isfinite(kernel)):
        raise ValueError(
            "Kernel must contain finite values."
        )

    height, width = image.shape

    padding = kernel_height // 2

    # Handle image boundaries
    padded_image = pad_image(
        image,
        padding,
        mode=padding_mode
    ).astype(np.float64)

    # Flip kernel for true convolution
    flipped_kernel = kernel[::-1, ::-1].astype(
        np.float64
    )

    # Initialize output image
    output = np.zeros(
        (height, width),
        dtype=np.float64
    )

    # Perform convolution manually
    for i in range(kernel_height):

        for j in range(kernel_width):

            weight = flipped_kernel[i, j]

            if weight == 0:
                continue

            region = padded_image[
                i:i + height,
                j:j + width
            ]

            output += region * weight

    return output


# ==========================================
# Mean kernel generation
# ==========================================

def create_mean_kernel(
    kernel_size: int = 3
) -> np.ndarray:
    """
    Generate a normalized averaging kernel.
    """

    _validate_kernel_size(kernel_size)

    kernel = np.ones(
        (kernel_size, kernel_size),
        dtype=np.float64
    )

    kernel = kernel / (kernel_size ** 2)

    return kernel


# ==========================================
# Mean filter from scratch
# ==========================================

def mean_filter(
    image: np.ndarray,
    kernel_size: int = 3,
    padding_mode: str = "reflect"
) -> np.ndarray:
    """
    Apply an arithmetic mean filter
    using manual 2D convolution.
    """

    _validate_image(image)

    _validate_kernel_size(kernel_size)

    kernel = create_mean_kernel(
        kernel_size
    )

    filtered_image = convolution_2d(
        image,
        kernel,
        padding_mode
    )

    return _to_uint8(filtered_image)


# ==========================================
# Median filter using NumPy
# ==========================================

def median_filter(
    image: np.ndarray,
    kernel_size: int = 3,
    padding_mode: str = "replicate"
) -> np.ndarray:
    """
    Apply a nonlinear median filter.

    Process the image in row batches
    to reduce temporary memory usage.
    """

    _validate_image(image)

    _validate_kernel_size(kernel_size)

    height, width = image.shape

    padding = kernel_size // 2

    padded_image = pad_image(
        image,
        padding,
        mode=padding_mode
    )

    filtered_image = np.empty_like(image)

    batch_size = 64

    for start_row in range(
        0,
        height,
        batch_size
    ):

        end_row = min(
            start_row + batch_size,
            height
        )

        batch = padded_image[
            start_row:end_row + 2 * padding,
            :
        ]

        windows = sliding_window_view(
            batch,
            (kernel_size, kernel_size)
        )

        median_values = np.median(
            windows,
            axis=(-2, -1)
        )

        filtered_image[
            start_row:end_row,
            :
        ] = median_values.astype(np.uint8)

    return filtered_image


# ==========================================
# Gaussian kernel generation from scratch
# ==========================================

def create_gaussian_kernel(
    kernel_size: int = 3,
    sigma: float = 1.0
) -> np.ndarray:
    """
    Generate a normalized 2D Gaussian kernel.

    Formula:
        G(x,y) = exp(-(x^2 + y^2) / (2*sigma^2))
    """

    _validate_kernel_size(kernel_size)

    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError(
            "Sigma must be finite and positive."
        )

    radius = kernel_size // 2

    coordinates = np.arange(
        -radius,
        radius + 1,
        dtype=np.float64
    )

    x, y = np.meshgrid(
        coordinates,
        coordinates
    )

    # Calculate Gaussian weights
    kernel = np.exp(
        -(x ** 2 + y ** 2)
        / (2 * sigma ** 2)
    )

    # Normalize kernel
    kernel = kernel / np.sum(kernel)

    return kernel


# ==========================================
# Gaussian filter
# ==========================================

def gaussian_filter(
    image: np.ndarray,
    kernel_size: int = 3,
    sigma: float = 1.0,
    padding_mode: str = "reflect"
) -> np.ndarray:
    """
    Apply Gaussian smoothing using
    a manually generated Gaussian kernel
    and manual convolution.
    """

    _validate_image(image)

    kernel = create_gaussian_kernel(
        kernel_size,
        sigma
    )

    filtered_image = convolution_2d(
        image,
        kernel,
        padding_mode
    )

    return _to_uint8(filtered_image)


# ==========================================
# Laplacian kernel generation
# ==========================================

def create_laplacian_kernel(
    connectivity: int = 4
) -> np.ndarray:
    """
    Generate a Laplacian kernel using
    either 4-neighbor or 8-neighbor connectivity.
    """

    if connectivity == 4:

        kernel = np.array(
            [
                [0, 1, 0],
                [1, -4, 1],
                [0, 1, 0]
            ],
            dtype=np.float64
        )

    elif connectivity == 8:

        kernel = np.array(
            [
                [1, 1, 1],
                [1, -8, 1],
                [1, 1, 1]
            ],
            dtype=np.float64
        )

    else:

        raise ValueError(
            "Connectivity must be either 4 or 8."
        )

    return kernel


# ==========================================
# Laplacian filter
# ==========================================

def laplacian_filter(
    image: np.ndarray,
    connectivity: int = 4,
    padding_mode: str = "reflect"
) -> np.ndarray:
    """
    Apply the Laplacian operator
    to detect intensity changes.

    Returns signed floating-point values.
    """

    _validate_image(image)

    kernel = create_laplacian_kernel(
        connectivity
    )

    laplacian = convolution_2d(
        image,
        kernel,
        padding_mode
    )

    return laplacian


# ==========================================
# Laplacian edge visualization
# ==========================================

def laplacian_edges(
    image: np.ndarray,
    connectivity: int = 4,
    padding_mode: str = "reflect"
) -> np.ndarray:
    """
    Convert the absolute Laplacian response
    to an 8-bit image for visualization.
    """

    laplacian = laplacian_filter(
        image,
        connectivity,
        padding_mode
    )

    absolute_laplacian = np.abs(laplacian)

    maximum = np.max(absolute_laplacian)

    if maximum == 0:

        return np.zeros_like(image)

    normalized_edges = (
        absolute_laplacian / maximum
    ) * 255.0

    return _to_uint8(normalized_edges)


# ==========================================
# Laplacian sharpening
# ==========================================

def laplacian_sharpening(
    image: np.ndarray,
    alpha: float = 1.0,
    connectivity: int = 4,
    padding_mode: str = "reflect"
) -> np.ndarray:
    """
    Sharpen an image using the Laplacian.

    Formula:
        g(x,y) = f(x,y) - alpha * Laplacian(f)
    """

    _validate_image(image)

    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError(
            "Alpha must be finite and non-negative."
        )

    laplacian = laplacian_filter(
        image,
        connectivity,
        padding_mode
    )

    sharpened_image = (
        image.astype(np.float64)
        - alpha * laplacian
    )

    return _to_uint8(sharpened_image)


# ==========================================
# OpenCV mean filter
# ==========================================

def mean_filter_opencv(
    image: np.ndarray,
    kernel_size: int = 3,
    padding_mode: str = "reflect"
) -> np.ndarray:
    """
    Apply OpenCV mean filtering
    for comparison.
    """

    _validate_image(image)

    _validate_kernel_size(kernel_size)

    border_type = _get_opencv_border(
        padding_mode
    )

    return cv2.blur(
        image,
        (kernel_size, kernel_size),
        borderType=border_type
    )


# ==========================================
# OpenCV median filter
# ==========================================

def median_filter_opencv(
    image: np.ndarray,
    kernel_size: int = 3
) -> np.ndarray:
    """
    Apply OpenCV median filtering.

    OpenCV uses replicated boundary pixels.
    """

    _validate_image(image)

    _validate_kernel_size(kernel_size)

    if kernel_size == 1:
        return image.copy()

    return cv2.medianBlur(
        image,
        kernel_size
    )


# ==========================================
# OpenCV Gaussian filter
# ==========================================

def gaussian_filter_opencv(
    image: np.ndarray,
    kernel_size: int = 3,
    sigma: float = 1.0,
    padding_mode: str = "reflect"
) -> np.ndarray:
    """
    Apply OpenCV Gaussian filtering
    for comparison.
    """

    _validate_image(image)

    _validate_kernel_size(kernel_size)

    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError(
            "Sigma must be finite and positive."
        )

    border_type = _get_opencv_border(
        padding_mode
    )

    return cv2.GaussianBlur(
        image,
        (kernel_size, kernel_size),
        sigmaX=sigma,
        sigmaY=sigma,
        borderType=border_type
    )


# ==========================================
# OpenCV Laplacian filter
# ==========================================

def laplacian_filter_opencv(
    image: np.ndarray,
    connectivity: int = 4,
    padding_mode: str = "reflect"
) -> np.ndarray:
    """
    Apply the Laplacian kernel using OpenCV
    for comparison with manual convolution.
    """

    _validate_image(image)

    kernel = create_laplacian_kernel(
        connectivity
    )

    border_type = _get_opencv_border(
        padding_mode
    )

    return cv2.filter2D(
        image,
        ddepth=cv2.CV_64F,
        kernel=kernel,
        borderType=border_type
    )


# ==========================================
# Compare manual and OpenCV implementations
# ==========================================

def compare_filter_results(
    manual_result: np.ndarray,
    opencv_result: np.ndarray
) -> dict:
    """
    Compare the outputs of manual
    and OpenCV filtering implementations.
    """

    if manual_result.shape != opencv_result.shape:
        raise ValueError(
            "Both images must have the same dimensions."
        )

    if manual_result.size == 0:
        raise ValueError(
            "Images cannot be empty."
        )

    manual_float = manual_result.astype(
        np.float64
    )

    opencv_float = opencv_result.astype(
        np.float64
    )

    difference = np.abs(
        manual_float - opencv_float
    )

    total_pixels = difference.size

    matching_pixels = int(
        np.count_nonzero(difference == 0)
    )

    different_pixels = (
        total_pixels - matching_pixels
    )

    match_percentage = (
        matching_pixels / total_pixels
    ) * 100

    maximum_difference = float(
        np.max(difference)
    )

    mean_difference = float(
        np.mean(difference)
    )

    mse = float(
        np.mean(difference ** 2)
    )

    identical = np.array_equal(
        manual_result,
        opencv_result
    )

    comparison = {

        "total_pixels":
            int(total_pixels),

        "matching_pixels":
            matching_pixels,

        "different_pixels":
            int(different_pixels),

        "match_percentage":
            float(match_percentage),

        "max_difference":
            maximum_difference,

        "mean_absolute_difference":
            mean_difference,

        "mse":
            mse,

        "identical":
            bool(identical)
    }

    return comparison