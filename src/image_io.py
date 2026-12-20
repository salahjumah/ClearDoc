from pathlib import Path

import cv2
import numpy as np


def load_image(image_path: str | Path) -> np.ndarray:
    """
    Load an image from the specified path in BGR format.
    """

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image file not found: {image_path}"
        )

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError(
            f"Unable to read image: {image_path}"
        )

    return image


def save_image(image: np.ndarray, output_path: str | Path) -> None:
    """
    Save an image to the specified path.
    Create missing directories automatically.
    """

    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Invalid or empty image.")

    if image.dtype != np.uint8:
        raise ValueError("Image must be of type uint8.")

    output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        success = cv2.imwrite(str(output_path), image)
    except cv2.error as error:
        raise IOError(
            f"Unable to save image: {output_path}"
        ) from error

    if not success:
        raise IOError(
            f"Failed to save image: {output_path}"
        )


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """
    Convert a BGR or BGRA image to grayscale.
    """

    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Invalid or empty image.")

    if image.ndim == 2:
        return image.copy()

    if image.ndim == 3:

        if image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        if image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)

    raise ValueError("Unsupported image format.")