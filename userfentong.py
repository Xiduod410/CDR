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

seed = 2020
n_users = 0
n_items = 0
n_entities = 0
n_nodes = 0
n_relations = 0

try:
    from cppimport import imp_from_filepath
    from os.path import join, dirname

    path = join(dirname(__file__), "utils/ext/sampling.cpp")
    sampling = imp_from_filepath(path)
    sampling.seed(seed)
except:
    sampling = UniformSampler(seed)

setproctitle.setproctitle('EXP@CIDR')


def neg_sampling_cpp(train_cf_pairs, train_user_dict):
    time1 = time()
    train_cf_negs = sampling.sample_negative(train_cf_pairs[:, 0], n_items, train_user_dict, 1)
    train_cf_negs = np.asarray(train_cf_negs)
    train_cf_triples = np.concatenate([train_cf_pairs, train_cf_negs], axis=1)
    time2 = time()
    logger.info('neg_sampling_cpp time: %.2fs', time2 - time1)
    logger.info('train_cf_triples shape: {}'.format(train_cf_triples.shape))
    return train_cf_triples


def get_feed_dict(train_cf_with_neg, start, end):
    feed_dict = {}
    entity_pairs = torch.from_numpy(train_cf_with_neg[start:end]).to(device).long()
    feed_dict['users'] = entity_pairs[:, 0]
    feed_dict['pos_items'] = entity_pairs[:, 1]
    feed_dict['neg_items'] = entity_pairs[:, 2]
    feed_dict['batch_start'] = start
    return feed_dict


if __name__ == '__main__':
    try:
        """fix the random seed"""
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        """read args"""
        global args, device
        args = parse_args_kgsr()
        device = torch.device("cuda:" + str(args.gpu_id)) if args.cuda else torch.device("cpu")

        log_fn = init_logger(args)
        logger = getLogger()

        logger.info('PID: %d', os.getpid())
        logger.info(f"DESC: {args.desc}\n")

        """build dataset"""
        train_cf, test_cf, user_dict, n_params, graph, mat_list = load_data(args)
        adj_mat_list, norm_mat_list, mean_mat_list = mat_list

        n_users = n_params['n_users']
        n_items = n_params['n_items']
        n_entities = n_params['n_entities']
        n_relations = n_params['n_relations']
        n_nodes = n_params['n_nodes']

        """define model"""
        model_dict = {
            'KGSR': CIDR,
        }
        model = model_dict[args.model]
        model = model(n_params, args, graph, mean_mat_list[0]).to(device)
        #model.print_shapes()
        if args.training_stage == 1:
            # 阶段一: 预训练
            # 强制关闭解耦损失, 即使命令行传入了 lambda > 0
            print("--- Running Stage 1: Pretraining ---")
            model.disen_lambda_ind = 0.0
            model.disen_lambda_pop = 0.0


        elif args.training_stage == 2:

            # 阶段二: 微调

            print(f"--- Running Stage 2: Finetuning ---")

            if args.load_pretrained_path is None:
                raise ValueError("Must provide --load_pretrained_path for finetuning stage.")

            print(f"Loading pretrained model from: {args.load_pretrained_path}")

            state_dict = torch.load(args.load_pretrained_path, map_location='cpu')

            # 获取当前模型参数

            model_state = model.state_dict()

            new_state_dict = {}

            # 遍历旧权重，兼容旧版 all_embed

            for k, v in state_dict.items():

                if k == "all_embed":
                    print("🧩 Detected old-style all_embed — performing structure conversion...")

                    n_users = model.n_users

                    n_entities = model.n_entities

                    dim = model.emb_size

                    user_emb = v[:n_users, :]

                    entity_emb = v[n_users:, :]

                    # 拼接 [I_p | I_c]，保证与解耦模型的结构一致

                    entity_emb_2x = torch.cat([entity_emb, entity_emb.clone()], dim=1)

                    new_state_dict["user_embedding.weight"] = user_emb

                    new_state_dict["entity_embedding.weight"] = entity_emb_2x

                    continue

                # 只加载形状匹配的键

                if k in model_state and v.shape == model_state[k].shape:

                    new_state_dict[k] = v

                else:

                    print(f"⚠️ Skip unmatched key: {k} ({tuple(v.shape)})")

            missing, unexpected = model.load_state_dict(new_state_dict, strict=False)

            print("✅ Checkpoint loaded with compatibility fix.")

            if missing:
                print("   Missing keys:", missing)

            if unexpected:
                print("   Unexpected keys:", unexpected)

            # 冻结参数

            model.freeze_for_finetuning()


        optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=args.lr
        )
        test_interval = 5 if args.dataset == 'last-fm' else 1
        early_stop_step = 5 if args.dataset == 'last-fm' else 10

        cur_best_pre_0 = 0
        cur_stopping_step = 0
        should_stop = False

        logger.info("start training ...")
        for epoch in range(args.epoch):
            """training CF"""
            """cf data"""
            train_cf_with_neg = neg_sampling_cpp(train_cf, user_dict['train_user_set'])
            # shuffle training data
            index = np.arange(len(train_cf))
            np.random.shuffle(index)
            train_cf_with_neg = train_cf_with_neg[index]

            """training"""
            model.train()
            add_loss_dict, s = defaultdict(float), 0
            train_s_t = time()

            with tqdm(total=len(train_cf) // args.batch_size,dynamic_ncols=False, mininterval=1.0 , leave=True,desc=f"Epoch {epoch}") as pbar:
                while s + args.batch_size <= len(train_cf):
                    batch = get_feed_dict(train_cf_with_neg,
                                          s, s + args.batch_size)
                    batch_loss, batch_loss_dict = model(batch)

                    optimizer.zero_grad(set_to_none=True)
                    batch_loss.backward()
                    optimizer.step()

                    for k, v in batch_loss_dict.items():
                        add_loss_dict[k] += v
                    s += args.batch_size
                    pbar.update(1)

            train_e_t = time()

            if epoch % test_interval == 0:
                """testing"""
                test_s_t = time()
                model.eval()
                with torch.no_grad():
                    ret = test(model, user_dict, n_params)
                test_e_t = time()

                train_res = PrettyTable()
                train_res.field_names = ["Epoch", "training time", "tesing time", "Loss", "recall", "ndcg", "precision",
                                         "hit_ratio"]
                train_res.add_row(
                    [epoch, train_e_t - train_s_t, test_e_t - test_s_t, list(add_loss_dict.values()), ret['recall'],
                     ret['ndcg'], ret['precision'], ret['hit_ratio']]
                )
                print(train_res)
                # ====== 用户按交互数量分桶评估 ======
                from math import log2

                from math import log2
                import torch


                def bucket_eval_user_level(model, train_user_dict, test_user_dict, topk=20):
                    # 统计每个用户训练交互数
                    user_hist_cnt = {u: len(train_user_dict.get(u, [])) for u in test_user_dict.keys()}

                    # 用户分桶
                    buckets = {
                        "U<5": [],
                        "U5-10": [],
                        "U11-20": [],
                        "U>20": []
                    }
                    for u, cnt in user_hist_cnt.items():
                        if cnt < 5:
                            buckets["U<5"].append(u)
                        elif cnt <= 10:
                            buckets["U5-10"].append(u)
                        elif cnt <= 20:
                            buckets["U11-20"].append(u)
                        else:
                            buckets["U>20"].append(u)

                    print("\n====== User Bucket Performance ======")
                    for bucket_name, users in buckets.items():
                        if len(users) == 0:
                            continue

                        recalls, ndcgs = [], []
                        for u in users:
                            # ✅ 用户 index 转为 Tensor（关键修复）
                            u_tensor = torch.tensor([u], device=model.device)
                            scores = model.full_predict(u_tensor).squeeze(0)

                            # 去掉训练中已经互动过的 item
                            seen = train_user_dict.get(u, [])
                            if len(seen) > 0:
                                scores[seen] = -1e9

                            # Top-K 推荐
                            _, ranked = torch.topk(scores, topk)
                            ranked = ranked.cpu().tolist()

                            gt = set(test_user_dict[u])

                            # Recall@K
                            hit = len(gt & set(ranked))
                            recall = hit / len(gt) if len(gt) > 0 else 0
                            recalls.append(recall)

                            # NDCG@K
                            dcg = sum((1 / log2(i + 2)) for i, item in enumerate(ranked) if item in gt)
                            idcg = sum(1 / log2(i + 2) for i in range(len(gt)))
                            ndcg = dcg / idcg if idcg > 0 else 0
                            ndcgs.append(ndcg)

                        print(
                            f"{bucket_name:6s} | users={len(users):4d} | Recall@{topk}: {sum(recalls) / len(recalls):.4f} | NDCG@{topk}: {sum(ndcgs) / len(ndcgs):.4f}")


                # 调用评估函数
                bucket_eval_user_level(model, user_dict['train_user_set'], user_dict['test_user_set'], topk=20)

                # *********************************************************
                # early stopping when cur_best_pre_0 is decreasing for ten successive steps.
                cur_best_pre_0, cur_stopping_step, should_stop = early_stopping(ret['recall'][0], cur_best_pre_0,
                                                                                cur_stopping_step, expected_order='acc',
                                                                                flag_step=early_stop_step)
                if cur_stopping_step == 0:
                    logger.info("###find better!")
                elif should_stop:
                    break

                """save weight"""
                # if ret['recall'][0] == cur_best_pre_0 and args.save:
                #     save_path = args.out_dir + log_fn + '.ckpt'
                #     logger.info('save better model at epoch %d to path %s' % (epoch, save_path))
                #     torch.save(model.state_dict(), save_path)
                if ret['recall'][0] == cur_best_pre_0 and args.save:
                    if args.training_stage == 1:
                        # 阶段一保存的模型专门用于阶段二加载
                        save_path = args.out_dir + log_fn + '_stage1_pretrained.ckpt'
                    else:
                        # 原始保存路径
                        #save_path = args.out_dir + log_fn + '.ckpt'
                        save_path = args.load_pretrained_path
                        print(save_path)

                    logger.info('save better model at epoch %d to path %s' % (epoch, save_path))
                    torch.save(model.state_dict(), save_path)

            else:
                # logging.info('training loss at epoch %d: %f' % (epoch, loss.item()))
                print('{}: using time {}, training loss at epoch {}: {}'.format(
                    datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), train_e_t - train_s_t, epoch,
                    list(add_loss_dict.values())))

        print('early stopping at %d, recall@20:%.4f' % (epoch, cur_best_pre_0))

    except Exception as e:
        print(e)
