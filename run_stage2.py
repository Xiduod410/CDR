# New script enabling disentanglement training without Stage 1.
# This script is adapted from run_diskg.py but removes Stage 1 dependency.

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
from modules.DisKG  import CIDR
from utils.evaluate_kgsr import test
from utils.helper import early_stopping, init_logger
from logging import getLogger
from utils.sampler import UniformSampler
from collections import defaultdict
import gc

seed = 2020

# This script trains directly with disentanglement losses enabled from scratch.
# No checkpoint loading or freezing is required.

if __name__ == '__main__':
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    args = parse_args_kgsr()
    device = torch.device("cuda:" + str(args.gpu_id)) if args.cuda else torch.device("cpu")

    log_fn = init_logger(args)
    logger = getLogger()

    logger.info('PID: %d', os.getpid())
    logger.info(f"DESC: {args.desc}\n")

    train_cf, test_cf, user_dict, n_params, graph, mat_list = load_data(args)
    adj_mat_list, norm_mat_list, mean_mat_list = mat_list

    model = CIDR(n_params, args, graph, mean_mat_list[0]).to(device)

    # Enable disentanglement losses explicitly
    if hasattr(model, 'disen_lambda_ind'): model.disen_lambda_ind = args.disen_lambda_ind
    if hasattr(model, 'disen_lambda_pop'): model.disen_lambda_pop = args.disen_lambda_pop
    if hasattr(model, 'inv_lambda'): model.inv_lambda = args.inv_lambda
    if hasattr(model, 'cl_coef'): model.cl_coef = args.cl_coef
    if hasattr(model, 'mae_coef'): model.mae_coef = args.mae_coef

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    def neg_sampling_cpp(train_cf_pairs, train_user_dict):
        try:
            from cppimport import imp_from_filepath
            from os.path import join, dirname
            path = join(dirname(__file__), "utils/ext/sampling.cpp")
            sampling = imp_from_filepath(path)
            sampling.seed(seed)
            train_cf_negs = sampling.sample_negative(train_cf_pairs[:,0], n_params['n_items'], train_user_dict, 1)
        except:
            sampling = UniformSampler(seed)
            train_cf_negs = sampling.sample_negative(train_cf_pairs[:,0], n_params['n_items'], train_user_dict, 1)
        train_cf_negs = np.asarray(train_cf_negs)
        return np.concatenate([train_cf_pairs, train_cf_negs], axis=1)

    def get_feed_dict(train_cf_with_neg, start, end):
        entity_pairs = torch.from_numpy(train_cf_with_neg[start:end]).to(device).long()
        return {'users':entity_pairs[:,0], 'pos_items':entity_pairs[:,1], 'neg_items':entity_pairs[:,2], 'batch_start':start}

    best_recall = 0
    stopping = 0

    logger.info("Start disentanglement training...")

    for epoch in range(args.epoch):
        train_cf_with_neg = neg_sampling_cpp(train_cf, user_dict['train_user_set'])
        idx = np.arange(len(train_cf)); np.random.shuffle(idx)
        train_cf_with_neg = train_cf_with_neg[idx]

        model.train()
        add_loss_dict, s = defaultdict(float), 0
        start_t = time()

        with tqdm(total=len(train_cf)//args.batch_size, dynamic_ncols=False, desc=f"Epoch {epoch}") as pbar:
            while s + args.batch_size <= len(train_cf):
                batch = get_feed_dict(train_cf_with_neg, s, s+args.batch_size)
                loss, loss_dict = model(batch)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                for k,v in loss_dict.items(): add_loss_dict[k]+=v
                s+=args.batch_size
                pbar.update(1)

        end_t = time()

        if epoch % 1 == 0:
            model.eval()
            with torch.no_grad(): ret = test(model, user_dict, n_params)
            table = PrettyTable(["Epoch","Train Time","Loss","Recall","NDCG","Precision","Hit"])
            table.add_row([epoch, end_t-start_t, list(add_loss_dict.values()), ret['recall'], ret['ndcg'], ret['precision'], ret['hit_ratio']])
            print(table)
            best_recall, stopping, flag = early_stopping(ret['recall'][0], best_recall, stopping, expected_order='acc')
            if flag: break
            if ret['recall'][0] == best_recall and args.save:
                save_path = args.out_dir + log_fn + '_disentangle.ckpt'
                torch.save(model.state_dict(), save_path)
                logger.info(f'Saved best model: {save_path}')

        gc.collect(); torch.cuda.empty_cache()

    print(f"Training completed. Best Recall@20 = {best_recall:.4f}")
