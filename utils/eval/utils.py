from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
import json
import yaml

from utils.local_paths import resolve_local_file
from utils.security import load_checkpoint


def load_from_yaml(version):
    config_path = Path(__file__).with_name("version.yaml")
    with config_path.open('r', encoding="utf-8") as file:
        data = yaml.safe_load(file)
    if version not in data:
        raise ValueError(f"Unknown evaluation version: {version}.")
    return data[version]

def load_state_dict(ckpt_path):
    state_dict = load_checkpoint(ckpt_path)
    return state_dict

def cal_sim(query_feat, doc_feat):
    with torch.no_grad():
        query_feat = query_feat.float()
        doc_feat = doc_feat.float()

        features_norms = torch.norm(query_feat, p=2, dim=1) + 1e-10
        features_exp_dim = torch.unsqueeze(features_norms, 1)
        features_exp = features_exp_dim.expand(query_feat.size())
        query_features = torch.div(query_feat, features_exp)

        features_norms = torch.norm(doc_feat, p=2, dim=1) + 1e-10
        features_exp_dim = torch.unsqueeze(features_norms,1)
        features_exp = features_exp_dim.expand(doc_feat.size())
        doc_features = torch.div(doc_feat, features_exp)

        sim = torch.mm(query_features, doc_features.transpose(0, 1))
        sim = sim.contiguous()
        # all_feat_list_tensor = sim.to(torch.device("cpu"))
        return sim

def get_retrieval_result_v1(total_query_ids,total_doc_ids,total_sim,topk_result):
    docstr_list_score=[]
    jjj = 0
    for iii in range(len(total_query_ids)):
        s_list = topk_result[iii].tolist()
        rst = total_query_ids[iii] + ','
        for bb in s_list:
            rst = rst + total_doc_ids[bb]+ ':' + str(np.around(total_sim[iii][bb].cpu().numpy(),8)) + '@'
        docstr_list_score.append(rst[:-1])
    return docstr_list_score

def get_gt_result_v1(gt):
    query_dict = {}
    path = resolve_local_file(gt, "Evaluation ground-truth")
    with path.open("r", encoding="utf-8") as file:
        srclines = file.readlines()
    for line in srclines:
        line = line.strip()
        if not line:
            continue
        lines = line.split(',')
        if len(lines) < 2:
            raise ValueError(f"Invalid v1 ground-truth row: {line!r}")
        query_id = lines[1]
        if len(lines) == 2:
            query_dict[query_id] = ''
            continue
        res = lines[2]
        ress = res.split('@')
        doc_id = []
        if len(res)>=1:
            for i in ress:
                # print(i)
                doc_id.append(i.split(':')[1])
        query_dict[query_id] = doc_id
    return query_dict

def get_retrieval_result_v2(total_query_ids,total_doc_ids,total_sim,topk_result):
    docstr_list_score={}
    jjj = 0
    for iii in range(len(total_query_ids)):
        s_list = topk_result[iii].tolist()
        tmp = []
        docstr_list_score[total_query_ids[iii]] = []

        for bb in s_list:
            tmp.append([total_doc_ids[bb],str(np.around(total_sim[iii][bb].cpu().numpy(),8))])
        docstr_list_score[total_query_ids[iii]] = tmp
    return docstr_list_score

def get_gt_result_v2(gt):
    path = resolve_local_file(gt, "Evaluation ground-truth")
    with path.open(encoding="utf-8") as f:
        gt = json.load(f)
    return gt

def extract_feat(model, dataset, batch_size=512, n_worker=16):
    train_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, drop_last=False,num_workers=n_worker, pin_memory = True)
    feat_list = []
    id_list = []
    with torch.no_grad():
        for batch_idx, (data, label) in enumerate(tqdm(train_loader)):
            data = data.half().cuda()
            try:
                features = model.extract_feat(data)
            except Exception as e:
                features = model(data)
            feat_list.append(features.detach().clone())
            id_list.extend(list(label))
        all_feat_list_tensor = torch.cat(feat_list, dim=0)
    return all_feat_list_tensor

def extract_onnx_feat(model, dataset, batch_size, n_worker, dim=None):
    # train_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, drop_last=False,num_workers=n_worker, pin_memory = True)
    train_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, drop_last=False,num_workers=n_worker, pin_memory = False)
    feat_list = []
    id_list = []
    input_name = model.get_inputs()[0].name
    output_names = [output.name for output in model.get_outputs()]
    with torch.no_grad():
        for batch_idx, (data, label) in enumerate(tqdm(train_loader)):
            features, _ = model.run(output_names, {input_name: data.numpy()}) #128
            # _, features = model.run(output_names, {input_name: data.numpy()}) #512
            feat_list.append(torch.from_numpy(features))
            id_list.extend(list(label))
        all_feat_list_tensor = torch.cat(feat_list, dim=0)
    return all_feat_list_tensor
