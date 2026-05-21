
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
from modules.KGRec import KGRec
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

setproctitle.setproctitle('EXP@KGRec')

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

        # =========================================================
        # Fix random seed
        # =========================================================

        random.seed(seed)
        np.random.seed(seed)

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        # =========================================================
        # Read args
        # =========================================================

        global args, device

        args = parse_args_kgsr()

        device = (
            torch.device("cuda:" + str(args.gpu_id))
            if args.cuda else torch.device("cpu")
        )

        log_fn = init_logger(args)

        logger = getLogger()

        logger.info('PID: %d', os.getpid())
        logger.info(f"DESC: {args.desc}\n")

        # =========================================================
        # Load dataset
        # =========================================================

        train_cf, test_cf, user_dict, n_params, graph, mat_list = load_data(args)

        adj_mat_list, norm_mat_list, mean_mat_list = mat_list

        n_users = n_params['n_users']
        n_items = n_params['n_items']
        n_entities = n_params['n_entities']
        n_relations = n_params['n_relations']
        n_nodes = n_params['n_nodes']

        logger.info(f"Users: {n_users}")
        logger.info(f"Items: {n_items}")
        logger.info(f"Entities: {n_entities}")
        logger.info(f"Relations: {n_relations}")

        # =========================================================
        # Build model
        # =========================================================

        model_dict = {
            'KGSR': KGRec,
        }

        model = model_dict[args.model]

        model = model(
            n_params,
            args,
            graph,
            mean_mat_list[0]
        ).to(device)

        model.print_shapes()

        # =========================================================
        # Optimizer
        # =========================================================

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=args.lr
        )

        # =========================================================
        # Evaluation settings
        # =========================================================

        # evaluate every epoch
        test_interval = 1

        # early stop:
        # stop if 10 evaluations do not improve
        early_stop_step = 10

        cur_best_recall = 0.0
        cur_stopping_step = 0
        should_stop = False

        logger.info("Start Training ...")

        print("\n==============================")
        print("START TRAINING")
        print("==============================\n")

        # =========================================================
        # Training Loop
        # =========================================================

        for epoch in range(args.epoch):

            print(f"\nEpoch {epoch}")

            # =====================================================
            # Negative sampling
            # =====================================================

            train_cf_with_neg = neg_sampling_cpp(
                train_cf,
                user_dict['train_user_set']
            )

            # shuffle
            index = np.arange(len(train_cf))

            np.random.shuffle(index)

            train_cf_with_neg = train_cf_with_neg[index]

            # =====================================================
            # Train
            # =====================================================

            model.train()

            add_loss_dict = defaultdict(float)

            s = 0

            train_s_t = time()

            with tqdm(
                total=len(train_cf) // args.batch_size
            ) as pbar:

                while s + args.batch_size <= len(train_cf):

                    batch = get_feed_dict(
                        train_cf_with_neg,
                        s,
                        s + args.batch_size
                    )

                    batch_loss, batch_loss_dict = model(batch)

                    optimizer.zero_grad(set_to_none=True)

                    batch_loss.backward()

                    optimizer.step()

                    for k, v in batch_loss_dict.items():
                        add_loss_dict[k] += v

                    s += args.batch_size

                    pbar.update(1)

            train_e_t = time()

            # =====================================================
            # Evaluation
            # =====================================================

            if epoch % test_interval == 0:

                model.eval()

                test_s_t = time()

                with torch.no_grad():

                    ret = test(
                        model,
                        user_dict,
                        n_params
                    )

                test_e_t = time()

                # =================================================
                # Results
                # =================================================

                overall_recall = ret['recall'][0]
                overall_ndcg = ret['ndcg'][0]

                tail_recall = ret['tail_recall'][0]
                tail_ndcg = ret['tail_ndcg'][0]

                head_recall = ret['head_recall'][0]
                head_ndcg = ret['head_ndcg'][0]

                precision = ret['precision'][0]
                hit_ratio = ret['hit_ratio'][0]

                # =================================================
                # PrettyTable
                # =================================================

                train_res = PrettyTable()

                train_res.field_names = [

                    "Epoch",

                    "TrainTime",
                    "TestTime",

                    "Recall",
                    "NDCG",

                    "TailRecall",
                    "TailNDCG",

                    "HeadRecall",
                    "HeadNDCG",

                    "Precision",
                    "HitRatio"
                ]

                train_res.add_row([

                    epoch,

                    round(train_e_t - train_s_t, 2),
                    round(test_e_t - test_s_t, 2),

                    round(overall_recall, 6),
                    round(overall_ndcg, 6),

                    round(tail_recall, 6),
                    round(tail_ndcg, 6),

                    round(head_recall, 6),
                    round(head_ndcg, 6),

                    round(precision, 6),
                    round(hit_ratio, 6)
                ])

                logger.info("\n%s", train_res)

                # =================================================
                # Console Output
                # =================================================

                print("\n==============================")

                print(f"Epoch: {epoch}")

                print("\n[Overall]")

                print(f"Recall@20 : {overall_recall:.6f}")
                print(f"NDCG@20   : {overall_ndcg:.6f}")

                print("\n[Tail Items]")

                print(f"Recall@20 : {tail_recall:.6f}")
                print(f"NDCG@20   : {tail_ndcg:.6f}")

                print("\n[Head Items]")

                print(f"Recall@20 : {head_recall:.6f}")
                print(f"NDCG@20   : {head_ndcg:.6f}")

                print("\n==============================")

                # =================================================
                # Early Stopping
                # =================================================

                cur_best_recall, cur_stopping_step, should_stop = early_stopping(
                    overall_recall,
                    cur_best_recall,
                    cur_stopping_step,
                    expected_order='acc',
                    flag_step=early_stop_step
                )

                if cur_stopping_step == 0:

                    logger.info("Find Better Model!")

                    print("\nFind Better Model!")

                if should_stop:

                    logger.info(
                        f"Early stopping triggered at epoch {epoch}"
                    )

                    print(
                        f"\nEarly stopping triggered at epoch {epoch}"
                    )

                    break

                # =================================================
                # Save model
                # =================================================

                if overall_recall == cur_best_recall and args.save:

                    save_path = (
                        args.out_dir
                        + log_fn
                        + '.ckpt'
                    )

                    logger.info(
                        'Save model to %s',
                        save_path
                    )

                    torch.save(
                        model.state_dict(),
                        save_path
                    )

            # =====================================================
            # Training Loss Log
            # =====================================================

            else:

                logger.info(
                    '{} | Train Time {:.2f}s | Epoch {} | Loss {}'.format(
                        datetime.datetime.now().strftime(
                            '%Y-%m-%d %H:%M:%S'
                        ),
                        train_e_t - train_s_t,
                        epoch,
                        list(add_loss_dict.values())
                    )
                )

        # =========================================================
        # Final Result
        # =========================================================

        logger.info(
            'Training Finished | Best Recall@20: %.6f',
            cur_best_recall
        )

        print("\n====================================")
        print("TRAINING FINISHED")
        print(f"BEST RECALL@20: {cur_best_recall:.6f}")
        print("====================================\n")

    except Exception as e:

        import traceback

        traceback.print_exc()

        logger.exception(e)