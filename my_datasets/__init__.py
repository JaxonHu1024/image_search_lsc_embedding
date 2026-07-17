from typing import Iterable
from functools import partial

from torch.utils.data import DataLoader

from utils.utils_distributed_sampler import DistributedSampler, get_dist_info, worker_init_fn


def get_dataloader(
    name,
    train_file,
    image_root,
    local_rank,
    batch_size,
    seed=2048,
    num_workers=50,
) -> Iterable:

    train_set = None

    if name == 'datawise':
        from .datawise import ImageDataset
        train_set = ImageDataset(train_file, image_root, local_rank)
    elif name == 'image_text':
        from .image_text import ImageTextDataset
        train_set = ImageTextDataset(train_file, image_root, local_rank)
    elif name == 'local_global_v2':
        from .local_global_v2 import LocalGlobalDataset
        train_set = LocalGlobalDataset(train_file, image_root, local_rank)
    elif name == 'lsc_v3_ori_img':
        from .lsc_v3_ori_img import OriImageDataset
        train_set = OriImageDataset(train_file, image_root, local_rank)
    else:
        raise ValueError(f"unknown dataset: {name}")

    rank, world_size = get_dist_info()
    train_sampler = DistributedSampler(
        train_set, num_replicas=world_size, rank=rank, shuffle=True, seed=seed)

    if seed is None:
        init_fn = None
    else:
        init_fn = partial(worker_init_fn, num_workers=num_workers, rank=rank, seed=seed)

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        sampler=train_sampler,
        worker_init_fn=init_fn,
        shuffle=False,
        drop_last=True,
    )

    return train_loader
