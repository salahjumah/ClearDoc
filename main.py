from pathlib import Path

from src.image_io import (
    load_image,
    save_image,
    to_grayscale
)

from src.degradation import (
    add_gaussian_noise,
    add_salt_pepper_noise,
    add_uneven_illumination,
    add_gaussian_blur
)


ROOT = Path(__file__).resolve().parent

INPUT_DIR = ROOT / "dataset/development/clean"
OUTPUT_DIR = ROOT / "dataset/development/synthetic"

SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff"
}


def process_image(image_path: Path, seed: int) -> int:
    """
    Generate four degraded versions of one image.
    """

    image = load_image(image_path)

    gray_image = to_grayscale(image)

    image_name = image_path.stem

    degraded_images = {

        "gaussian_noise": add_gaussian_noise(
            gray_image,
            sigma=20,
            seed=seed
        ),

        "salt_pepper": add_salt_pepper_noise(
            gray_image,
            amount=0.05,
            seed=seed + 1
        ),

        "uneven_illumination": add_uneven_illumination(
            gray_image,
            strength=0.65
        ),

        "gaussian_blur": add_gaussian_blur(
            gray_image,
            kernel_size=7,
            sigma=1.5
        )
    }

    for degradation_type, degraded_image in degraded_images.items():

        output_path = (
            OUTPUT_DIR /
            f"{image_name}_{degradation_type}.png"
        )

        save_image(degraded_image, output_path)

    return len(degraded_images)


def main():

    print("=" * 55)
    print("ClearDoc - Image Degradation Generator")
    print("=" * 55)

    if not INPUT_DIR.is_dir():
        raise FileNotFoundError(
            f"Input directory not found: {INPUT_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    image_files = sorted(
        path for path in INPUT_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not image_files:
        print("No images found.")
        return

    total_images = len(image_files)

    successful_images = 0
    failed_images = 0
    generated_images = 0

    print(f"Total input images: {total_images}\n")

    for index, image_path in enumerate(image_files, start=1):

        print(
            f"[{index}/{total_images}] "
            f"Processing: {image_path.name}"
        )

        try:

            seed = 42 + (index - 1) * 2

            count = process_image(image_path, seed)

            generated_images += count
            successful_images += 1

            print("Status: Success\n")

        except (OSError, ValueError) as error:

            failed_images += 1

            print(f"Status: Failed - {error}\n")

    print("=" * 55)
    print("Processing Summary")
    print("=" * 55)

    print(f"Total input images: {total_images}")
    print(f"Successfully processed: {successful_images}")
    print(f"Failed images: {failed_images}")
    print(f"Generated images: {generated_images}")

    print(f"\nOutput directory: {OUTPUT_DIR}")

    print("=" * 55)


if __name__ == "__main__":
    main()