import random

import torch
from torch.utils.data import Dataset
from torchvision import transforms

from .csv_utils import read_csv_records
from utils.image_loader import ImageLoader
from .image_text import crop_to_image_bounds


def get_data_list(file_path):
    """Load local original-image training records from a CSV file."""
    return read_csv_records(file_path, required_columns=("class_id", "image"))


class OriImageDataset(Dataset):
    """v3 original-image dataset (optionally cropped to a bounding box)."""

    def __init__(self, list_path, image_root, local_rank, max_load_attempts=10):
        super(OriImageDataset, self).__init__()

        self.list_path = list_path
        self.image_loader = ImageLoader(image_root)
        self.local_rank = local_rank
        self.max_load_attempts = max_load_attempts

        self.data_list = get_data_list(list_path)

    def __getitem__(self, index):
        out_img = None
        out_id = None

        for _ in range(self.max_load_attempts):
            try:
                sample = self.data_list[index]
                img_url = sample['image']
                class_id = sample['class_id']

                img = self.image_loader.download_image(img_url)

                # Crop to the bounding box when one is provided.
                xyxy = sample.get('xyxy')
                if xyxy:
                    img = crop_to_image_bounds(img, xyxy)

                out_img = self.image_processor(img)
                out_id = torch.tensor(int(class_id), dtype=torch.long)

                if out_img is not None and out_id is not None:
                    return out_img, out_id

            except (KeyError, TypeError, ValueError, AttributeError):
                pass
            index = random.randrange(len(self.data_list))

        raise RuntimeError(
            f"Unable to load a valid original-image sample after {self.max_load_attempts} attempts."
        )

    @staticmethod
    def image_processor(img):
        transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.RandomApply(
                    [transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1)], p=0.2),
                transforms.ToTensor(),
                transforms.Normalize((0.48145466, 0.4578275, 0.40821073),
                                     (0.26862954, 0.26130258, 0.27577711)),
            ])
        return transform(img)

    def __len__(self):
        return len(self.data_list)


