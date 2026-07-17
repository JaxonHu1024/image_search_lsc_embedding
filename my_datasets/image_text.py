import csv
import os
import random
import re

import torch
from torch.utils.data import Dataset
from torchvision import transforms

from .csv_utils import read_csv_records
from utils.image_loader import ImageLoader


def get_query_list_token(path_csv):
    """Load extra tokens (one per line / first CSV column) from a local file.

    Returns an empty list when ``path_csv`` is falsy or missing, so importing
    this module never requires any external resource.
    """
    if not path_csv or not os.path.isfile(path_csv):
        return []

    query_list = []
    with open(path_csv, 'r', encoding='utf-8') as f:
        for line in f:
            token = line.strip().split(',')[0]
            if len(token) >= 2:
                query_list.append(token)
    return query_list


# Optional list of extra tokens to add to the tokenizer vocabulary. Point the
# ``EXTRA_TOKENS_FILE`` environment variable at a local file to enable it.
need_add_tokens = get_query_list_token(os.environ.get("EXTRA_TOKENS_FILE", ""))


def get_data_list(file_path):
    """Load local image-text records from a CSV file."""
    return read_csv_records(
        file_path,
        required_columns=("class_id", "url", "subject"),
    )


class ImageTextDataset(Dataset):
    def __init__(self, list_path, image_root, local_rank, max_load_attempts=10):
        super(ImageTextDataset, self).__init__()

        self.list_path = list_path
        self.image_loader = ImageLoader(image_root)
        self.local_rank = local_rank
        self.max_load_attempts = max_load_attempts

        self.data_list = get_data_list(list_path)

    def __getitem__(self, index):
        out_img = None
        out_text = None
        out_id = None

        for _ in range(self.max_load_attempts):
            try:
                sample = self.data_list[index]
                img_url = sample['url']
                title = sample['subject']
                class_id = sample['class_id']

                img = self.image_loader.download_image(img_url)
                xyxy = sample.get("xyxy")
                crop_img = crop_to_image_bounds(img, xyxy) if xyxy else img
                out_img = self.image_processor(crop_img)

                out_id = torch.tensor(int(class_id), dtype=torch.long)
                out_text = self.text_processor(title)

                if out_img is not None and out_text is not None and out_id is not None:
                    return out_img, out_text, out_id

            except (KeyError, TypeError, ValueError, AttributeError):
                pass
            index = random.randrange(len(self.data_list))

        raise RuntimeError(
            f"Unable to load a valid image-text sample after {self.max_load_attempts} attempts."
        )

    @staticmethod
    def text_processor(caption, max_words=50):
        caption = re.sub(
            r"([.!\"()*#:;~])",
            " ",
            caption.lower(),
        )
        caption = re.sub(
            r"\s{2,}",
            " ",
            caption,
        )
        caption = caption.rstrip("\n")
        caption = caption.strip(" ")

        # truncate caption
        caption_words = caption.split(" ")
        if len(caption_words) > max_words:
            caption = " ".join(caption_words[: max_words])

        return caption

    @staticmethod
    def image_processor(img):
        transform = transforms.Compose(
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
        return transform(img)

    def __len__(self):
        return len(self.data_list)


def crop_to_image_bounds(img, xyxy):
    coordinates = [int(float(value)) for value in xyxy.split(',')]
    if len(coordinates) != 4:
        raise ValueError("xyxy must contain exactly four coordinates.")

    left, top, right, bottom = coordinates
    width, height = img.size
    left = min(max(left, 0), width)
    top = min(max(top, 0), height)
    right = min(max(right, 0), width)
    bottom = min(max(bottom, 0), height)
    if left >= right or top >= bottom:
        raise ValueError("xyxy must define a non-empty region inside the image.")
    return img.crop((left, top, right, bottom))
