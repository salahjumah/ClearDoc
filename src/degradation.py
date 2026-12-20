import numpy as np
from scipy.ndimage import gaussian_filter


def _validate(image: np.ndarray) -> None:
    """
    Validate that the image is a non-empty
    8-bit grayscale image.
    """

    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 2
        or image.size == 0
        or image.dtype != np.uint8
    ):
        raise ValueError(
            "Expected a non-empty uint8 grayscale image."
        )


def _uint8(values: np.ndarray) -> np.ndarray:
    """
    Clip pixel values to the range [0, 255]
    and convert them to uint8.
    """

    return np.clip(
        np.rint(values), 0, 255
    ).astype(np.uint8)


def add_gaussian_noise(
    image: np.ndarray,
    sigma: float = 20.0,
    seed: int | None = 42
) -> np.ndarray:
    """
    Add Gaussian noise to a grayscale image.

    Parameters:
        image: Original grayscale image.
        sigma: Standard deviation of the noise.
        seed: Random seed for reproducibility.

    Returns:
        Noisy grayscale image.
    """

    _validate(image)

    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError(
            "Sigma must be finite and non-negative."
        )

    rng = np.random.default_rng(seed)

    noise = rng.normal(
        loc=0,
        scale=sigma,
        size=image.shape
    )

    noisy_image = image.astype(np.float32) + noise

    return _uint8(noisy_image)


def add_salt_pepper_noise(
    image: np.ndarray,
    amount: float = 0.05,
    seed: int | None = 42
) -> np.ndarray:
    """
    Add salt-and-pepper noise to a grayscale image.

    Parameters:
        image: Original grayscale image.
        amount: Probability of corrupting each pixel.
        seed: Random seed for reproducibility.

    Returns:
        Image containing salt-and-pepper noise.
    """

    _validate(image)

    if not 0 <= amount <= 1:
        raise ValueError(
            "Amount must be between 0 and 1."
        )

    rng = np.random.default_rng(seed)

    random_values = rng.random(image.shape)

    noisy_image = image.copy()

    # Pepper noise (black pixels)
    noisy_image[random_values < amount / 2] = 0

    # Salt noise (white pixels)
    noisy_image[
        (random_values >= amount / 2)
        & (random_values < amount)
    ] = 255

    return noisy_image


def add_uneven_illumination(
    image: np.ndarray,
    strength: float = 0.65
) -> np.ndarray:
    """
    Simulate uneven illumination using
    a horizontal intensity gradient.

    Parameters:
        image: Original grayscale image.
        strength: Maximum darkness strength.

    Returns:
        Image with uneven illumination.
    """

    _validate(image)

    if not 0 <= strength <= 1:
        raise ValueError(
            "Strength must be between 0 and 1."
        )

    width = image.shape[1]

    illumination_mask = np.linspace(
        1 - strength,
        1,
        width
    )

    degraded_image = image * illumination_mask

    return _uint8(degraded_image)


def add_gaussian_blur(
    image: np.ndarray,
    kernel_size: int = 7,
    sigma: float = 1.5
) -> np.ndarray:
    """
    Apply Gaussian blur to a grayscale image.

    Parameters:
        image: Original grayscale image.
        kernel_size: Size of the Gaussian kernel.
        sigma: Standard deviation of the Gaussian.

    Returns:
        Blurred grayscale image.
    """

    _validate(image)

    if (
        type(kernel_size) is not int
        or kernel_size < 1
        or kernel_size % 2 == 0
    ):
        raise ValueError(
            "Kernel size must be a positive odd integer."
        )

    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError(
            "Sigma must be finite and positive."
        )

    blurred_image = gaussian_filter(
        image.astype(np.float32),
        sigma=sigma,
        radius=kernel_size // 2,
        mode="reflect"
    )

    return _uint8(blurred_image)