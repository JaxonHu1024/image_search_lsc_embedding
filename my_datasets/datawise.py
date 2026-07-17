import random

import torch
from torch.utils.data import Dataset
from torchvision import transforms

from .csv_utils import read_csv_records
from utils.image_loader import ImageLoader


def get_data_list(file_path):
    """Read local training records with ``class_id`` and ``image`` columns."""
    return read_csv_records(file_path, required_columns=("class_id", "image"))


class ImageDataset(Dataset):
    def __init__(self, list_path, image_root, local_rank, max_load_attempts=10):
        super(ImageDataset, self).__init__()

        self.transform = transforms.Compose(
            [
                transforms.Resize((240, 240)),
                transforms.RandomCrop(224),
                transforms.RandomHorizontalFlip(),
                transforms.RandomApply([transforms.RandomRotation(10)], p=0.1),
                transforms.RandomApply(
                    [transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1)], p=0.1),
                transforms.ToTensor(),
                transforms.Normalize((0.48145466, 0.4578275, 0.40821073),
                                     (0.26862954, 0.26130258, 0.27577711)),
            ])

        self.list_path = list_path
        self.image_loader = ImageLoader(image_root)
        self.local_rank = local_rank
        self.max_load_attempts = max_load_attempts

        self.query_list = get_data_list(list_path)

    def __getitem__(self, index):
        for _ in range(self.max_load_attempts):
            img_dict = self.query_list[index]

            try:
                class_id = torch.tensor(int(img_dict["class_id"]), dtype=torch.long)
                img_name = img_dict["image"]
            except (KeyError, ValueError) as error:
                raise ValueError(
                    "Each training CSV row must contain integer class_id and image values."
                ) from error

            img = self.image_loader.download_image(img_name)

            if img is not None:
                out_img = self.transform(img)
                return out_img, class_id
            index = random.randrange(len(self.query_list))

        raise RuntimeError(
            f"Unable to load a valid image after {self.max_load_attempts} attempts."
        )

    def __len__(self):
        return len(self.query_list)
