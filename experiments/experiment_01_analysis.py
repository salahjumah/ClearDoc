from pathlib import Path

import numpy as np
import pandas as pd

from src.image_io import (
    load_image,
    to_grayscale
)

from src.analysis import (
    get_image_statistics,
    calculate_histogram,
    calculate_normalized_histogram,
    plot_image_and_histogram,
    get_neighborhood,
    get_4_neighbors,
    get_diagonal_neighbors,
    get_8_neighbors,
    check_4_adjacency,
    check_8_adjacency,
    check_m_adjacency
)


# Project directories
ROOT = Path(__file__).resolve().parent.parent

CLEAN_DIR = ROOT / "dataset/development/clean"

SYNTHETIC_DIR = ROOT / "dataset/development/synthetic"

OUTPUT_DIR = ROOT / "results/analysis"

HISTOGRAM_DIR = OUTPUT_DIR / "histograms"


def analyze_images():
    """
    Analyze the original image and its four
    degraded versions.
    """

    images = {
        "Original":
            CLEAN_DIR / "001_001.jpg",

        "Gaussian Noise":
            SYNTHETIC_DIR / "001_001_gaussian_noise.png",

        "Salt and Pepper Noise":
            SYNTHETIC_DIR / "001_001_salt_pepper.png",

        "Uneven Illumination":
            SYNTHETIC_DIR / "001_001_uneven_illumination.png",

        "Gaussian Blur":
            SYNTHETIC_DIR / "001_001_gaussian_blur.png"
    }

    statistics_list = []

    print("=" * 60)
    print("IMAGE STATISTICS AND HISTOGRAM ANALYSIS")
    print("=" * 60)

    for name, path in images.items():

        print(f"\nAnalyzing: {name}")

        # Load image
        image = load_image(path)

        # Convert image to grayscale
        gray_image = to_grayscale(image)

        # Calculate image statistics
        statistics = get_image_statistics(gray_image)

        statistics["image_name"] = name

        statistics_list.append(statistics)

        # Display statistics
        for key, value in statistics.items():

            if isinstance(value, float):
                print(f"{key}: {value:.4f}")

            else:
                print(f"{key}: {value}")

        # Calculate histogram
        histogram = calculate_histogram(gray_image)

        # Calculate normalized histogram
        normalized_histogram = (
            calculate_normalized_histogram(gray_image)
        )

        # Validate histogram
        assert histogram.sum() == gray_image.size

        assert np.isclose(
            normalized_histogram.sum(),
            1.0
        )

        print("Histogram validation: PASSED")

        # Generate output filename
        file_name = name.lower().replace(" ", "_")

        output_path = (
            HISTOGRAM_DIR / f"{file_name}.png"
        )

        # Save image and histogram
        plot_image_and_histogram(
            image=gray_image,
            title=name,
            output_path=output_path,
            show=False
        )

        print("Histogram saved successfully!")

        print("-" * 60)

    # Convert statistics to DataFrame
    dataframe = pd.DataFrame(statistics_list)

    # Arrange columns
    dataframe = dataframe[
        [
            "image_name",
            "height",
            "width",
            "total_pixels",
            "data_type",
            "min_intensity",
            "max_intensity",
            "intensity_range",
            "mean_intensity",
            "median_intensity",
            "standard_deviation",
            "variance"
        ]
    ]

    # Save statistics as CSV
    csv_path = OUTPUT_DIR / "image_statistics.csv"

    dataframe.to_csv(
        csv_path,
        index=False,
        float_format="%.4f"
    )

    print("\nStatistics saved successfully!")

    print(f"CSV file: {csv_path}")


def analyze_pixel_relationships():
    """
    Analyze pixel neighborhoods and adjacency
    using a real document image.
    """

    image_path = CLEAN_DIR / "001_001.jpg"

    image = load_image(image_path)

    gray_image = to_grayscale(image)

    height, width = gray_image.shape

    # Select center pixel
    row = height // 2
    col = width // 2

    p = (row, col)

    q = (row, col + 1)

    r = (row + 1, col + 1)

    # Define accepted intensity values
    V = set(range(128))

    # Extract neighborhood
    neighborhood = get_neighborhood(
        gray_image,
        row,
        col,
        size=3
    )

    # Extract neighbors
    neighbors_4 = get_4_neighbors(
        gray_image,
        row,
        col
    )

    diagonal_neighbors = get_diagonal_neighbors(
        gray_image,
        row,
        col
    )

    neighbors_8 = get_8_neighbors(
        gray_image,
        row,
        col
    )

    # Check adjacency
    adjacency_4 = check_4_adjacency(
        gray_image,
        p,
        q,
        V
    )

    adjacency_8 = check_8_adjacency(
        gray_image,
        p,
        r,
        V
    )

    adjacency_m = check_m_adjacency(
        gray_image,
        p,
        r,
        V
    )

    # Prepare analysis report
    report = f"""
============================================================
PIXEL RELATIONSHIPS ANALYSIS
============================================================

Image: 001_001.jpg

Image Height: {height}
Image Width: {width}

Center Pixel P: {p}
Center Pixel Intensity: {gray_image[p]}

Pixel Q: {q}
Pixel Q Intensity: {gray_image[q]}

Pixel R: {r}
Pixel R Intensity: {gray_image[r]}

Accepted Intensity Set V: [0, 127]

------------------------------------------------------------
3x3 Neighborhood
------------------------------------------------------------

{neighborhood}

------------------------------------------------------------
4-Neighbors N4(P)
------------------------------------------------------------

{neighbors_4}

Number of 4-neighbors: {len(neighbors_4)}

------------------------------------------------------------
Diagonal Neighbors ND(P)
------------------------------------------------------------

{diagonal_neighbors}

Number of diagonal neighbors: {len(diagonal_neighbors)}

------------------------------------------------------------
8-Neighbors N8(P)
------------------------------------------------------------

{neighbors_8}

Number of 8-neighbors: {len(neighbors_8)}

------------------------------------------------------------
Adjacency Results
------------------------------------------------------------

4-Adjacency between P and Q: {adjacency_4}

8-Adjacency between P and R: {adjacency_8}

M-Adjacency between P and R: {adjacency_m}

============================================================
"""

    print(report)

    # Save analysis report
    report_path = (
        OUTPUT_DIR / "pixel_relationships.txt"
    )

    report_path.write_text(
        report,
        encoding="utf-8"
    )

    print("Pixel relationships saved successfully!")


def test_adjacency():
    """
    Test adjacency functions using small matrices
    with known expected results.
    """

    print("\n" + "=" * 60)
    print("ADJACENCY VALIDATION TESTS")
    print("=" * 60)

    V = {1}

    # Test matrix
    image = np.array(
        [
            [0, 1, 0],
            [1, 1, 0],
            [0, 0, 1]
        ],
        dtype=np.uint8
    )

    p = (1, 1)

    # Test 1: Valid 4-adjacency
    assert check_4_adjacency(
        image, p, (0, 1), V
    )

    print("Test 1 - Valid 4-adjacency: PASSED")

    # Test 2: Invalid 4-adjacency
    assert not check_4_adjacency(
        image, p, (2, 2), V
    )

    print("Test 2 - Invalid 4-adjacency: PASSED")

    # Test 3: Valid 8-adjacency
    assert check_8_adjacency(
        image, p, (2, 2), V
    )

    print("Test 3 - Valid 8-adjacency: PASSED")

    # Test 4: Valid mixed adjacency
    assert check_m_adjacency(
        image, p, (2, 2), V
    )

    print("Test 4 - Valid M-adjacency: PASSED")

    # Test 5: Pixel intensity outside V
    assert not check_8_adjacency(
        image, p, (1, 2), V
    )

    print("Test 5 - Intensity outside V: PASSED")

    # Test 6: Invalid mixed adjacency
    image_2 = np.array(
        [
            [1, 1],
            [0, 1]
        ],
        dtype=np.uint8
    )

    assert not check_m_adjacency(
        image_2,
        (0, 0),
        (1, 1),
        V
    )

    print("Test 6 - Invalid M-adjacency: PASSED")

    # Test 7: 4-neighbors of center pixel
    assert len(
        get_4_neighbors(image, 1, 1)
    ) == 4

    print("Test 7 - Center 4-neighbors: PASSED")

    # Test 8: 8-neighbors of center pixel
    assert len(
        get_8_neighbors(image, 1, 1)
    ) == 8

    print("Test 8 - Center 8-neighbors: PASSED")

    # Test 9: 4-neighbors of corner pixel
    assert len(
        get_4_neighbors(image, 0, 0)
    ) == 2

    print("Test 9 - Corner 4-neighbors: PASSED")

    # Test 10: 8-neighbors of corner pixel
    assert len(
        get_8_neighbors(image, 0, 0)
    ) == 3

    print("Test 10 - Corner 8-neighbors: PASSED")

    print("\nAll 10 adjacency tests passed!")


def main():

    # Create output directories
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    HISTOGRAM_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Run experiments
    analyze_images()

    analyze_pixel_relationships()

    test_adjacency()

    print("\n" + "=" * 60)
    print("IMAGE ANALYSIS COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print(f"Results directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()