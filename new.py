#!/usr/bin/env python3
# coding: utf-8
"""
run_diskg_disentangle.py
Train from scratch with disentanglement and other losses enabled.
Writes per-epoch logs to CSV: <out_dir>/<dataset>_<run_id>_log.csv
"""

import sys
import setproctitle
import random
from tqdm import tqdm
import torch
import numpy as np
import os
from time import time
from prettytable import PrettyTable
import datetime
from utils.parser import parse_args_kgsr
from utils.data_loader import load_data
from modules.DisKG import CIDR
from utils.evaluate_kgsr import test
from utils.helper import early_stopping, init_logger
from logging import getLogger
from utils.sampler import UniformSampler
from collections import defaultdict
import gc
import csv

seed = 2020

if __name__ == '__main__':
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    args = parse_args_kgsr()
    args.run_id = str(args.run_id)

    # Add run_id default
    if not hasattr(args, 'run_id'):
        args.run_id = getattr(args, 'desc', 'run') or 'run'
    if not hasattr(args, 'out_dir') or args.out_dir is None:
        args.out_dir = './outputs/'
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda:" + str(args.gpu_id)) if args.cuda else torch.device("cpu")

    log_fn = init_logger(args)
    logger = getLogger()

    logger.info('PID: %d', os.getpid())
    logger.info(f"DESC: {args.desc}\n")

    # load data
    train_cf, test_cf, user_dict, n_params, graph, mat_list = load_data(args)
    adj_mat_list, norm_mat_list, mean_mat_list = mat_list

    model = CIDR(n_params, args, graph, mean_mat_list[0]).to(device)

    # ensure commanded hyperparams are applied to model (if model has attributes)
    for attr in ['disen_lambda_ind', 'disen_lambda_pop', 'inv_lambda', 'cl_coef', 'mae_coef']:
        if hasattr(model, attr):
            try:
                val = getattr(args, attr, None)
                if val is not None:
                    setattr(model, attr, val)
            except Exception:
                pass

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # negative sampling helper (same as original, attempt to use cpp if available)
    def neg_sampling_cpp(train_cf_pairs, train_user_dict):
        try:
            from cppimport import imp_from_filepath
            from os.path import join, dirname
            path = join(dirname(__file__), "utils/ext/sampling.cpp")
            sampling = imp_from_filepath(path)
            sampling.seed(seed)
            train_cf_negs = sampling.sample_negative(train_cf_pairs[:, 0], n_params['n_items'], train_user_dict, 1)
        except Exception:
            sampling = UniformSampler(seed)
            train_cf_negs = sampling.sample_negative(train_cf_pairs[:, 0], n_params['n_items'], train_user_dict, 1)
        train_cf_negs = np.asarray(train_cf_negs)
        train_cf_triples = np.concatenate([train_cf_pairs, train_cf_negs], axis=1)
        return train_cf_triples

    def get_feed_dict(train_cf_with_neg, start, end):
        entity_pairs = torch.from_numpy(train_cf_with_neg[start:end]).to(device).long()
        return {'users': entity_pairs[:, 0], 'pos_items': entity_pairs[:, 1], 'neg_items': entity_pairs[:, 2], 'batch_start': start}

    # prepare per-run CSV logger
    run_id = args.run_id
    csv_log_path = os.path.join(args.out_dir, f"{args.dataset}_{run_id}_log.csv")
    with open(csv_log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_time", "train_loss_sum", "recall@20", "ndcg", "precision", "hit_ratio", "entity_l2_delta"])

    best_recall = 0.0
    cur_stopping = 0
    logger.info("Start disentanglement training (from scratch)...")

    # snapshot initial entity embedding for delta calculation if it exists
    initial_snapshot = None
    try:
        initial_snapshot = model.state_dict().get('entity_embedding.weight').cpu().clone()
    except Exception:
        initial_snapshot = None

    for epoch in range(args.epoch):
        train_cf_with_neg = neg_sampling_cpp(train_cf, user_dict['train_user_set'])
        index = np.arange(len(train_cf))
        np.random.shuffle(index)
        train_cf_with_neg = train_cf_with_neg[index]

        model.train()
        add_loss_dict, s = defaultdict(float), 0
        train_s_t = time()

        with tqdm(total=len(train_cf) // args.batch_size, dynamic_ncols=False, mininterval=1.0, leave=True, desc=f"Epoch {epoch}") as pbar:
            while s + args.batch_size <= len(train_cf):
                batch = get_feed_dict(train_cf_with_neg, s, s + args.batch_size)
                batch_loss, batch_loss_dict = model(batch)

                optimizer.zero_grad(set_to_none=True)
                batch_loss.backward()
                # optional grad clip
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

                for k, v in batch_loss_dict.items():
                    add_loss_dict[k] += v
                s += args.batch_size
                pbar.update(1)

        train_e_t = time()

        # compute entity embedding L2 delta vs initial
        entity_l2_delta = None
        try:
            if initial_snapshot is not None and 'entity_embedding.weight' in model.state_dict():
                cur = model.state_dict().get('entity_embedding.weight').cpu()
                kk = min(10, cur.shape[0], initial_snapshot.shape[0])
                entity_l2_delta = float((cur[:kk] - initial_snapshot[:kk]).norm(p=2, dim=1).mean().item())
        except Exception:
            entity_l2_delta = None

        # evaluate every epoch (or can be set to intervals)
        model.eval()
        with torch.no_grad():
            ret = test(model, user_dict, n_params)

        # write epoch log to CSV
        train_loss_sum = sum(add_loss_dict.values()) if len(add_loss_dict) > 0 else 0.0
        with open(csv_log_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch,
                float(train_e_t - train_s_t),
                float(train_loss_sum),
                float(ret['recall'][0]),
                float(ret['ndcg'][0]),
                float(ret['precision'][0]),
                float(ret['hit_ratio'][0]),
                float(entity_l2_delta) if entity_l2_delta is not None else 0.0
            ])

        # print summary table for this epoch
        table = PrettyTable()
        table.field_names = ["Epoch", "training time", "Loss", "recall", "ndcg", "precision", "hit_ratio"]
        table.add_row([epoch, train_e_t - train_s_t, list(add_loss_dict.values()), ret['recall'], ret['ndcg'], ret['precision'], ret['hit_ratio']])
        print(table)

        # early stopping using recall[0]
        best_recall, cur_stopping, should_stop = early_stopping(ret['recall'][0], best_recall, cur_stopping, expected_order='acc')
        if cur_stopping == 0:
            logger.info("### find better!")
        if should_stop:
            logger.info("Early stopping triggered.")
            break

        # save best model if desired
        if ret['recall'][0] == best_recall and args.save:
            save_name = f"{args.dataset}_{run_id}_best.ckpt"
            save_path = os.path.join(args.out_dir, save_name)
            torch.save(model.state_dict(), save_path)
            logger.info(f"Saved best model to {save_path}")

        # GC
        try:
            gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()
        except Exception:
            pass

    print("Training finished. Per-epoch log written to:", csv_log_path)
