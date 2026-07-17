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
import gc
import json

def eval_rst(list_score, query_dict):
    scorelist = []
    for line in tqdm(list_score):
        """
        r1, r4, r8, r20, ap4, ap8, ap20
        """
        query, result_str  = line.split(',')
        # print('in process query:',query)
        # print('in process result_str:', result_str)
        if result_str is None or query is None:
            continue
        result_list = []
        unique_doc = []
        for item in result_str.split('@'):
            doc, score = item.split(':')
            score = float(score)
            if query not in query_dict:
                # raise ValueError("Query: %s, not in GT query list!" % (query))
                continue
            if doc in query_dict[query]:
                label = 1.0
            else:
                label = 0.0
            tmp = [doc, score, label]
            # dup the repeated doc due to mr
            if doc not in unique_doc:
                result_list.append(tmp)
                unique_doc.append(doc)
                # sort the result_list
        # result_list = sorted(result_list, key=lambda x: (x[1], -1*x[2]), reverse=True)
        # result_list = sorted(result_list, key=lambda x: (x[1]), reverse=True)
        result_list = sorted(result_list, key=lambda x: (x[1]), reverse=True)
        label_array = np.array([x[2] for x in result_list], dtype=np.float64)
        # if len(label_array) <= 15 or len(label_array)>=21:
        #     print >> sys.stderr, "query: %s, only has %d docs"%(query, len(label_array))
        #     raise ValueError("query: %s, only has %d docs"%(query, len(label_array)))
        cmc_curve = np.cumsum(label_array)
        #
        if cmc_curve[0] >= 1:
            r1 = 1.0
        else:
            r1 = 0.0
        if len(cmc_curve) >= 4:
            r4 = 1.0 if cmc_curve[3] >= 1 else 0.0
        else:
            r4 = 1.0 if cmc_curve[-1] >= 1 else 0.0
        if len(cmc_curve) >= 8:
            r8 = 1.0 if cmc_curve[7] >= 1 else 0.0
        else:
            r8 = 1.0 if cmc_curve[-1] >= 1 else 0.0
        if len(cmc_curve) >= 20:
            r20 = 1.0 if cmc_curve[19] >= 1 else 0.0
        else:
            r20 = 1.0 if cmc_curve[-1] >= 1 else 0.0
        N = len(query_dict[query])
        if N < cmc_curve[-1]:
            print(result_list)
            print(query_dict[query])
            error_msg = "GT number should be large than positive number in each record! query:%s, GT: %d, PT: %d" % (
            query, N, cmc_curve[-1])
            raise ValueError(error_msg)  # positive cnt
        L = len(cmc_curve)  # length of cmc_curve
        prec = cmc_curve * 1.0 / np.array(list(range(1, L + 1, 1)), dtype=np.float64)
        # print >> sys.stderr, cmc_curve
        # print >> sys.stderr, label_array
        # print >> sys.stderr, prec
        ap4 = np.sum(prec[:4] * label_array[:4]) / (min(4, N, len(label_array[:4])) + 0.000001)
        ap8 = np.sum(prec[:8] * label_array[:8]) / (min(8, N, len(label_array[:8])) + 0.000001)
        ap12 = np.sum(prec[:12] * label_array[:12]) / (min(12, N, len(label_array[:12])) + 0.000001)
        ap20 = np.sum(prec[:20] * label_array[:20]) / (min(20, N, len(label_array[:20])) + 0.000001)
        scorelist.append([float(r1), float(r4), float(r8), float(r20), float(ap4), float(ap8), float(ap20)])
    scores = np.stack(scorelist, axis=0)
    scores = np.round(np.mean(scores, axis=0), 4)
    return scores

def eval_recall(list_score, query_dict):
    scorelist = []
    for line in tqdm(list_score):
        """
        r100, r500, r1000, r1500, r2000
        """
        query, result_str  = line.split(',')
        # print('in process query:',query)
        # print('in process result_str:', result_str)
        if result_str is None or query is None:
            continue
        result_list = []
        unique_doc = []
        gt_num = len(query_dict[query])
        if gt_num == 0:
            r100 = 0
            r500 = 0
            r1000 = 0
            r1500 = 0
            r2000 = 0
        else:
            N = len(query_dict[query])
            for item in result_str.split('@'):
                doc, score = item.split(':')
                score = float(score)
                if query not in query_dict:
                    # raise ValueError("Query: %s, not in GT query list!" % (query))
                    continue
                if doc in query_dict[query]:
                    label = 1.0
                else:
                    label = 0.0
                tmp = [doc, score, label]
                # dup the repeated doc due to mr
                if doc not in unique_doc:
                    result_list.append(tmp)
                    unique_doc.append(doc)
                    # sort the result_list
            # result_list = sorted(result_list, key=lambda x: (x[1], -1*x[2]), reverse=True)
            # result_list = sorted(result_list, key=lambda x: (x[1]), reverse=True)
            result_list = sorted(result_list, key=lambda x: (x[1]), reverse=True)
            label_array = np.array([x[2] for x in result_list], dtype=np.float64)
            # if len(label_array) <= 15 or len(label_array)>=21:
            #     print >> sys.stderr, "query: %s, only has %d docs"%(query, len(label_array))
            #     raise ValueError("query: %s, only has %d docs"%(query, len(label_array)))
            cmc_curve = np.cumsum(label_array)
            #
            r100 = cmc_curve[99]/N 
            r500 = cmc_curve[499]/N
            r1000 = cmc_curve[999]/N
            r1500 = cmc_curve[1499]/N
            r2000 = cmc_curve[1999]/N

        # N = len(query_dict[query])
        # if N < cmc_curve[-1]:
        #     print(result_list)
        #     print(query_dict[query])
        #     error_msg = "GT number should be large than positive number in each record! query:%s, GT: %d, PT: %d" % (
        #     query, N, cmc_curve[-1])
        #     raise ValueError(error_msg)  # positive cnt
        scorelist.append([float(r100), float(r500), float(r1000), float(r1500), float(r2000)])
    scores = np.stack(scorelist, axis=0)
    scores = np.round(np.mean(scores, axis=0), 4)
    return scores

def eval_tongkuan(list_score, gt):
    scorelist = []
    for query, pred_doc_list in tqdm(list_score.items()):
        """
        s1, s4, s8, s20, nr4, nr8, nr20
        """
        gt_doc = gt.get(query)

        if pred_doc_list is None or gt_doc is None:
            sign = 'pred_list' if pred_doc_list is None else 'gt_list'
            # print(f'{sign} is None!!!')
            continue
        result_list = []
        unique_doc = []
        for item in pred_doc_list:
            doc, score = item
            score = float(score)
            if doc in gt_doc['0']:
                label = 0
            elif doc in gt_doc['1']:
                label = 1
            elif doc in gt_doc['2']:
                label = 2
            else:
                label = -1
            tmp = [doc, score, label]
            # dup the repeated doc due to mr
            if doc not in unique_doc:
                result_list.append(tmp)
                unique_doc.append(doc)
                # sort the result_list
            else:
                print('repeated doc')

        result_list = sorted(result_list, key=lambda x: (x[1]), reverse=True)
        label_array = [x[2] for x in result_list]
        s1 = 1.0 if (label_array[0]==0 or label_array[0]==1) else 0.0
        s4 = (label_array[:4].count(0)+label_array[:4].count(1))/4
        s8 = (label_array[:8].count(0)+label_array[:8].count(1))/8
        s20 = (label_array[:20].count(0)+label_array[:20].count(1))/20
        nr4 = (label_array[:4].count(-1))/4
        nr8 = (label_array[:8].count(-1))/8
        nr20 = (label_array[:20].count(-1))/20
        scorelist.append([float(s1), float(s4), float(s8),float(s20), float(nr4), float(nr8), float(nr20)])
    scores = np.stack(scorelist, axis=0)
    scores = np.round(np.mean(scores, axis=0), 4)
    return scores