from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


def _validate_image(image: np.ndarray) -> None:
    """
    Validate that the input is a non-empty
    8-bit grayscale image.
    """

    if not isinstance(image, np.ndarray):
        raise TypeError("Image must be a NumPy array.")

    if image.size == 0:
        raise ValueError("Image cannot be empty.")

    if image.ndim != 2:
        raise ValueError("Image must be grayscale.")

    if image.dtype != np.uint8:
        raise ValueError("Image must be of type uint8.")


def _validate_coordinates(
    image: np.ndarray,
    row: int,
    col: int
) -> None:
    """
    Validate pixel coordinates.
    """

    if not isinstance(row, (int, np.integer)):
        raise TypeError("Row must be an integer.")

    if not isinstance(col, (int, np.integer)):
        raise TypeError("Column must be an integer.")

    height, width = image.shape

    if not (0 <= row < height):
        raise IndexError("Row is outside image boundaries.")

    if not (0 <= col < width):
        raise IndexError("Column is outside image boundaries.")


def get_image_statistics(image: np.ndarray) -> dict:
    """
    Calculate basic statistical properties
    of a grayscale image.
    """

    _validate_image(image)

    height, width = image.shape

    minimum = int(np.min(image))
    maximum = int(np.max(image))

    statistics = {
        "height": height,
        "width": width,
        "total_pixels": int(image.size),
        "data_type": str(image.dtype),
        "min_intensity": minimum,
        "max_intensity": maximum,
        "intensity_range": maximum - minimum,
        "mean_intensity": float(np.mean(image)),
        "median_intensity": float(np.median(image)),
        "standard_deviation": float(np.std(image)),
        "variance": float(np.var(image))
    }

    return statistics


def calculate_histogram(image: np.ndarray) -> np.ndarray:
    """
    Calculate the histogram of a grayscale image
    without using OpenCV histogram functions.

    Returns an array containing 256 intensity counts.
    """

    _validate_image(image)

    histogram = np.zeros(256, dtype=np.int64)

    for pixel in image.ravel():
        histogram[pixel] += 1

    return histogram


def calculate_normalized_histogram(
    image: np.ndarray
) -> np.ndarray:
    """
    Calculate the probability distribution
    of grayscale intensity levels.
    """

    _validate_image(image)

    histogram = calculate_histogram(image)

    normalized_histogram = histogram / image.size

    return normalized_histogram


def plot_histogram(
    image: np.ndarray,
    title: str = "Image Histogram",
    output_path: str | Path | None = None,
    show: bool = True
) -> None:
    """
    Plot and optionally save the image histogram.
    """

    _validate_image(image)

    histogram = calculate_histogram(image)

    intensity_levels = np.arange(256)

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(
        intensity_levels,
        histogram,
        width=1.0,
        color="steelblue"
    )

    ax.set_title(title)
    ax.set_xlabel("Intensity Level")
    ax.set_ylabel("Number of Pixels")

    ax.set_xlim(0, 255)

    ax.grid(
        True,
        linestyle="--",
        alpha=0.3
    )

    fig.tight_layout()

    if output_path is not None:

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        fig.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight"
        )

    if show:
        plt.show()

    plt.close(fig)


def plot_image_and_histogram(
    image: np.ndarray,
    title: str = "Image Analysis",
    output_path: str | Path | None = None,
    show: bool = True
) -> None:
    """
    Display a grayscale image alongside
    its intensity histogram.
    """

    _validate_image(image)

    histogram = calculate_histogram(image)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 6)
    )

    fig.suptitle(
        title,
        fontsize=16,
        fontweight="bold"
    )

    # Display grayscale image
    axes[0].imshow(
        image,
        cmap="gray",
        vmin=0,
        vmax=255
    )

    axes[0].set_title("Grayscale Image")
    axes[0].axis("off")

    # Display histogram
    axes[1].bar(
        np.arange(256),
        histogram,
        width=1.0,
        color="steelblue"
    )

    axes[1].set_title("Intensity Histogram")
    axes[1].set_xlabel("Intensity Level")
    axes[1].set_ylabel("Number of Pixels")

    axes[1].set_xlim(0, 255)

    axes[1].grid(
        True,
        linestyle="--",
        alpha=0.3
    )

    fig.tight_layout()

    if output_path is not None:

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        fig.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight"
        )

    if show:
        plt.show()

    plt.close(fig)


def get_neighborhood(
    image: np.ndarray,
    row: int,
    col: int,
    size: int = 3
) -> np.ndarray:
    """
    Extract a square neighborhood around a pixel.

    Boundary handling: reflect padding.
    """

    _validate_image(image)

    _validate_coordinates(image, row, col)

    if (
        type(size) is not int
        or size < 1
        or size % 2 == 0
    ):
        raise ValueError(
            "Neighborhood size must be a positive odd integer."
        )

    radius = size // 2

    padded_image = np.pad(
        image,
        pad_width=radius,
        mode="reflect"
    )

    neighborhood = padded_image[
        row:row + size,
        col:col + size
    ]

    return neighborhood.copy()


def get_4_neighbors(
    image: np.ndarray,
    row: int,
    col: int
) -> dict:
    """
    Return the four horizontal and vertical
    neighbors of a pixel.

    Only valid image coordinates are included.
    """

    _validate_image(image)

    _validate_coordinates(image, row, col)

    height, width = image.shape

    neighbors = {}

    directions = [
        (-1, 0),   # Top
        (1, 0),    # Bottom
        (0, -1),   # Left
        (0, 1)     # Right
    ]

    for dr, dc in directions:

        new_row = int(row) + dr
        new_col = int(col) + dc

        if (
            0 <= new_row < height
            and 0 <= new_col < width
        ):

            neighbors[(new_row, new_col)] = int(
                image[new_row, new_col]
            )

    return neighbors


def get_diagonal_neighbors(
    image: np.ndarray,
    row: int,
    col: int
) -> dict:
    """
    Return the diagonal neighbors of a pixel.
    """

    _validate_image(image)

    _validate_coordinates(image, row, col)

    height, width = image.shape

    neighbors = {}

    directions = [
        (-1, -1),  # Top-left
        (-1, 1),   # Top-right
        (1, -1),   # Bottom-left
        (1, 1)     # Bottom-right
    ]

    for dr, dc in directions:

        new_row = int(row) + dr
        new_col = int(col) + dc

        if (
            0 <= new_row < height
            and 0 <= new_col < width
        ):

            neighbors[(new_row, new_col)] = int(
                image[new_row, new_col]
            )

    return neighbors


def get_8_neighbors(
    image: np.ndarray,
    row: int,
    col: int
) -> dict:
    """
    Return all eight neighbors of a pixel.
    """

    neighbors = get_4_neighbors(
        image,
        row,
        col
    )

    diagonal_neighbors = get_diagonal_neighbors(
        image,
        row,
        col
    )

    neighbors.update(diagonal_neighbors)

    return neighbors


def check_4_adjacency(
    image: np.ndarray,
    p: tuple[int, int],
    q: tuple[int, int],
    V: set[int]
) -> bool:
    """
    Check whether two pixels are 4-adjacent.

    Both pixel intensities must belong to V.
    """

    _validate_image(image)

    _validate_coordinates(image, *p)
    _validate_coordinates(image, *q)

    if int(image[p]) not in V:
        return False

    if int(image[q]) not in V:
        return False

    neighbors = get_4_neighbors(
        image,
        p[0],
        p[1]
    )

    return q in neighbors


def check_8_adjacency(
    image: np.ndarray,
    p: tuple[int, int],
    q: tuple[int, int],
    V: set[int]
) -> bool:
    """
    Check whether two pixels are 8-adjacent.

    Both pixel intensities must belong to V.
    """

    _validate_image(image)

    _validate_coordinates(image, *p)
    _validate_coordinates(image, *q)

    if int(image[p]) not in V:
        return False

    if int(image[q]) not in V:
        return False

    neighbors = get_8_neighbors(
        image,
        p[0],
        p[1]
    )

    return q in neighbors


def check_m_adjacency(
    image: np.ndarray,
    p: tuple[int, int],
    q: tuple[int, int],
    V: set[int]
) -> bool:
    """
    Check mixed adjacency between two pixels.

    Diagonal adjacency is allowed only when
    no common 4-neighbor has an intensity in V.
    """

    _validate_image(image)

    _validate_coordinates(image, *p)
    _validate_coordinates(image, *q)

    if int(image[p]) not in V:
        return False

    if int(image[q]) not in V:
        return False

    # Case 1: Direct 4-adjacency
    if check_4_adjacency(image, p, q, V):
        return True

    # Case 2: Diagonal adjacency
    diagonal_neighbors = get_diagonal_neighbors(
        image,
        p[0],
        p[1]
    )

    if q not in diagonal_neighbors:
        return False

    p_neighbors = get_4_neighbors(
        image,
        p[0],
        p[1]
    )

    q_neighbors = get_4_neighbors(
        image,
        q[0],
        q[1]
    )

    common_neighbors = (
        set(p_neighbors.keys())
        & set(q_neighbors.keys())
    )

    for neighbor in common_neighbors:

        if int(image[neighbor]) in V:
            return False

    return True