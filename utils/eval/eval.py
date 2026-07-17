#-*- coding:utf-8 -*-
import sys
import numpy as np
import torch
import torchvision.transforms as transforms
import torch.nn.functional as F
from tqdm import tqdm
import torch.nn as nn
from io import StringIO
import io
import os
from PIL import Image
import random
from .utils import *
import csv
from pprint import pprint
import argparse
from datetime import datetime
from .datasets import *
from .metrics import *
from utils.local_paths import resolve_local_directory, resolve_path_under_root

mode_list = ['v1', 'v2']
dataset_mapper = {
    'v1': Eval_Dataset_V1,
    'v2': Eval_Dataset_V2
}
metric_mapper = {
    'v1': eval_rst,
    'v2': eval_tongkuan
}
parse_mapper = {
    'v1': [get_retrieval_result_v1, get_gt_result_v1],
    'v2': [get_retrieval_result_v2, get_gt_result_v2]
}

batch_size = 512
n_worker = 32


def eval(model, version, eval_data_root, topk=20, outdir='results'):
    print(f'start evaluating version {version}...')
    if version not in mode_list:
        raise ValueError(f"Invalid version '{version}'. Version must be one of {version}.")
    if not isinstance(topk, int) or topk < 1:
        raise ValueError("topk must be a positive integer.")

    data_root = resolve_local_directory(eval_data_root, "Evaluation data root")
    version_data = load_from_yaml(version)
    for k in version_data:
        version_data[k] = resolve_path_under_root(
            data_root,
            version_data[k],
            f"Evaluation {k}",
        )

    query_prefix = version_data['query_img_path']
    doc_prefix = version_data['doc_img_path']
    gt_path = version_data['gt_list']
    query_path = version_data['query_list']
    doc_path = version_data['doc_list']

    print('loading query dataset!')
    query_dataset = dataset_mapper[version](query_path, query_prefix)
    print('loading doc dataset!')
    doc_dataset = dataset_mapper[version](doc_path, doc_prefix)

    print('start encode query!')
    total_query_feat = extract_feat(model, query_dataset, batch_size, n_worker)
    total_query_ids = query_dataset.get_img_list()
    total_query_feat = total_query_feat[0:len(total_query_ids)]
    print(f'query feature shape: {total_query_feat.shape}')

    print('start encode doc!')
    total_doc_feat = extract_feat(model, doc_dataset, batch_size, n_worker)
    total_doc_ids = doc_dataset.get_img_list()
    total_doc_feat = total_doc_feat[0:len(total_doc_ids)]
    print(f'doc feature shape: {total_doc_feat.shape}')
    if topk > len(total_doc_ids):
        raise ValueError(
            f"topk ({topk}) cannot exceed the number of document samples "
            f"({len(total_doc_ids)})."
        )

    print(f'start calculate sim matrix!')
    total_sim = cal_sim(total_query_feat, total_doc_feat)
    print(f'sim_matrix shape: {total_sim.shape}')

    topk_result = torch.topk(total_sim, topk, dim=1, largest=True, sorted=True)[1].cpu()

    # format retrieval result
    get_retrieval_result, get_gt_result = parse_mapper[version]
    docstr_list_score=get_retrieval_result(total_query_ids,total_doc_ids,total_sim,topk_result)

    # format gt result
    query_dict = get_gt_result(gt_path)

    print('start calculate score!!!')
    result = metric_mapper[version](docstr_list_score, query_dict).tolist()

    print('evaluate_result:')
    print(result)
    print('--------------------------------------')
    return result










