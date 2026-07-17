import csv
import json
from pathlib import Path

import torch
import torchvision.transforms as transforms
from PIL import Image

from utils.local_paths import resolve_local_file, resolve_path_under_root


class Eval_Dataset_V1(torch.utils.data.Dataset):
    def __init__(self, list_path, img_prefix, transform=None):
        self.prefix = Path(img_prefix).resolve()
        if not self.prefix.is_dir():
            raise FileNotFoundError(f"Evaluation image directory does not exist: {self.prefix}")
        if transform:
            self.transform = transform
        else:
            print('use default data transform')
            self.transform = transforms.Compose(
                [
                    transforms.Resize(224),
                    transforms.ToTensor(),
                    transforms.Normalize((0.48145466, 0.4578275, 0.40821073),(0.26862954, 0.26130258, 0.27577711))
                ])
        self.query_list = self.get_data_list(list_path)
        if len(self.query_list) <= 1:
            raise ValueError("Evaluation list must contain at least two image paths.")
        print(f'total samples: {len(self.query_list)}')

    def get_img_list(self):
        return [self.query_list[index].split('/')[-1] for index in range(len(self.query_list))]

    @staticmethod
    def get_data_list(file_path):
        path = resolve_local_file(file_path, "Evaluation list")
        with path.open("r", newline="", encoding="utf-8-sig") as file:
            rows = list(csv.reader(file))

        query_list = []
        for row in rows:
            if len(row) == 3 and row[1].strip():
                query_list.append(row[1].strip())
        return query_list

    def __getitem__(self, index):
        img_reference = self.query_list[index]
        img_path = resolve_path_under_root(
            self.prefix,
            img_reference,
            "Evaluation image path",
        )
        with Image.open(img_path) as image:
            out_img = self.transform(image.convert("RGB"))
        return out_img, Path(img_reference).name

    def __len__(self):
        return len(self.query_list)


class Eval_Dataset_V2(torch.utils.data.Dataset):
    def __init__(self, list_path, img_prefix, transform=None):
        self.prefix = Path(img_prefix).resolve()
        if not self.prefix.is_dir():
            raise FileNotFoundError(f"Evaluation image directory does not exist: {self.prefix}")
        if transform:
            self.transform = transform
        else:
            self.transform = transforms.Compose(
                [
                    transforms.Resize([224,224]),
                    transforms.ToTensor(),
                    transforms.Normalize((0.48145466, 0.4578275, 0.40821073),(0.26862954, 0.26130258, 0.27577711))
                ])
        self.query_list = self.get_data_list(list_path)
        if len(self.query_list) <= 1:
            raise ValueError("Evaluation list must contain at least two image paths.")
        print(f'total samples: {len(self.query_list)}')

    def get_img_list(self):
        return self.query_list

    @staticmethod
    def get_data_list(file_path):
        path = resolve_local_file(file_path, "Evaluation list")
        with path.open('r', encoding='utf-8') as file:
            query_list = json.load(file)
        if not isinstance(query_list, list) or not all(isinstance(item, str) for item in query_list):
            raise ValueError("Evaluation JSON list must contain only relative image paths.")
        return query_list

    def __getitem__(self, index):
        img_id = self.query_list[index]
        img_path = resolve_path_under_root(self.prefix, img_id, "Evaluation image path")
        with Image.open(img_path) as image:
            out_img = self.transform(image.convert("RGB"))
        return out_img, img_id

    def __len__(self):
        return len(self.query_list)
