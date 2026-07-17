import sys
import warnings

from PIL import Image, UnidentifiedImageError

from utils.local_paths import resolve_local_directory, resolve_path_under_root
# ImageFile.LOAD_TRUNCATED_IMAGES = True


class ImageLoader:
    """Load images from a configured local filesystem root.

    Dataset image references must be relative to ``image_root``. Absolute paths,
    URLs, and paths that escape the root are rejected.

    ``image_root`` must be provided explicitly by the dataset loader so every
    training run has a single, visible local data boundary.
    """

    def __init__(
        self,
        image_root,
        max_image_pixels=100_000_000,
    ):
        self.image_root = resolve_local_directory(image_root, "Image root")
        self.max_image_pixels = max_image_pixels

    def download_image(self, img_path, num_retries=3):
        img = None
        for i in range(num_retries):
            try:
                img = self._load_local_image(self.resolve_path(img_path))

                if img is not None:
                    break

            except (
                Image.DecompressionBombError,
                Image.DecompressionBombWarning,
                OSError,
                UnidentifiedImageError,
                ValueError,
            ) as error:
                if i == num_retries - 1:
                    print(
                        f"Load image failed: {_safe_image_reference(img_path)!r}: {error}",
                        file=sys.stderr,
                        flush=True,
                    )
        return img

    def resolve_path(self, filename):
        """Resolve a dataset image reference beneath ``image_root``."""
        return resolve_path_under_root(self.image_root, filename, "Dataset image path")

    def _load_local_image(self, image_path):
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(image_path) as opened_image:
                self._validate_image_size(opened_image)
                opened_image.verify()
            with Image.open(image_path) as opened_image:
                self._validate_image_size(opened_image)
                return opened_image.convert("RGB")

    @staticmethod
    def _get_image_pixels(opened_image):
        width, height = opened_image.size
        return width * height

    def _validate_image_size(self, opened_image):
        if self._get_image_pixels(opened_image) > self.max_image_pixels:
            raise ValueError(
                f"Image exceeds the {self.max_image_pixels} pixel decoding limit."
            )


def _safe_image_reference(image_reference):
    return "<local image>"
