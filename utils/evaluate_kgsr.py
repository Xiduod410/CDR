from .metrics import *
from .parser import parse_args_kgsr

import torch
import numpy as np
import multiprocessing
import heapq
from time import time
from functools import partial
cores = multiprocessing.cpu_count() // 2

args = parse_args_kgsr()
Ks = eval(args.Ks)
device = torch.device("cuda:" + str(args.gpu_id)) if args.cuda else torch.device("cpu")
BATCH_SIZE = args.test_batch_size
batch_test_flag = args.batch_test_flag

def load_item_set(path):
    item_set = set()

    with open(path, 'r') as f:
        for line in f:
            item = int(line.strip().split()[0])
            item_set.add(item)

    return item_set

HEAD_ITEMS = load_item_set(
    './data/alibaba-fashion/head_items.txt'
)

TAIL_ITEMS = load_item_set(
    './data/alibaba-fashion/tail_items.txt'
)

def ranklist_by_heapq(user_pos_test, test_items, rating, Ks):
    item_score = {}
    for i in test_items:
        item_score[i] = rating[i]

    K_max = max(Ks)
    K_max_item_score = heapq.nlargest(K_max, item_score, key=item_score.get)

    r = []
    for i in K_max_item_score:
        if i in user_pos_test:
            r.append(1)
        else:
            r.append(0)
    auc = 0.
    return r, auc

def get_auc(item_score, user_pos_test):
    item_score = sorted(item_score.items(), key=lambda kv: kv[1])
    item_score.reverse()
    item_sort = [x[0] for x in item_score]
    posterior = [x[1] for x in item_score]

    r = []
    for i in item_sort:
        if i in user_pos_test:
            r.append(1)
        else:
            r.append(0)
    auc = AUC(ground_truth=r, prediction=posterior)
    return auc

def ranklist_by_sorted(user_pos_test, test_items, rating, Ks):
    item_score = {}
    for i in test_items:
        item_score[i] = rating[i]

    K_max = max(Ks)
    K_max_item_score = heapq.nlargest(K_max, item_score, key=item_score.get)

    r = []
    for i in K_max_item_score:
        if i in user_pos_test:
            r.append(1)
        else:
            r.append(0)
    auc = get_auc(item_score, user_pos_test)
    return r, auc

def get_performance(user_pos_test, r, auc, Ks):
    precision, recall, ndcg, hit_ratio = [], [], [], []

    for K in Ks:
        precision.append(precision_at_k(r, K))
        recall.append(recall_at_k(r, K, len(user_pos_test)))
        ndcg.append(ndcg_at_k(r, K, user_pos_test))
        hit_ratio.append(hit_at_k(r, K))

    return {'recall': np.array(recall), 'precision': np.array(precision),
            'ndcg': np.array(ndcg), 'hit_ratio': np.array(hit_ratio), 'auc': auc}


def test_one_user(x, train_user_set, test_user_set, n_items, Ks, args,
                  ranklist_by_heapq, ranklist_by_sorted, get_performance):
    """
    测试单个用户的函数，现在接收所有依赖项作为参数。
    """
    # user u's ratings for user u
    rating = x[0]
    # uid
    u = x[1]
    # user u's items in the training set
    try:
        training_items = train_user_set[u]
    except KeyError: # 使用 KeyError 更准确
        training_items = []
    # user u's items in the test set
    user_pos_test = test_user_set[u]

    all_items = set(range(n_items)) # 使用传递进来的 n_items

    test_items = list(all_items - set(training_items))

    if args.test_flag == 'part':
        r, auc = ranklist_by_heapq(user_pos_test, test_items, rating, Ks)
    else:
        r, auc = ranklist_by_sorted(user_pos_test, test_items, rating, Ks)

    return get_performance(user_pos_test, r, auc, Ks)



def test_source(model, user_dict, n_params):

    result = {'precision': np.zeros(len(Ks)),
              'recall': np.zeros(len(Ks)),
              'ndcg': np.zeros(len(Ks)),
              'hit_ratio': np.zeros(len(Ks)),
              'auc': 0.}

    # 从参数中获取变量，而不是使用 global
    n_items = n_params['n_items']
    n_users = n_params['n_users'] # n_users 变量在原代码中定义了但未使用

    train_user_set = user_dict['train_user_set']
    test_user_set = user_dict['test_user_set']

    # 使用 with 语句管理 Pool，更安全
    with multiprocessing.Pool(cores) as pool:

        u_batch_size = BATCH_SIZE
        i_batch_size = BATCH_SIZE

        test_users = list(test_user_set.keys())
        n_test_users = len(test_users)
        n_user_batchs = n_test_users // u_batch_size + 1

        count = 0

        entity_gcn_emb, user_gcn_emb = model.generate()

        for u_batch_id in range(n_user_batchs):
            start = u_batch_id * u_batch_size
            end = (u_batch_id + 1) * u_batch_size
            if start >= len(test_users): # 避免越界
                continue

            user_list_batch = test_users[start: end]
            user_batch = torch.LongTensor(np.array(user_list_batch)).to(device)
            u_g_embeddings = user_gcn_emb[user_batch]

            if batch_test_flag:
                # batch-item test
                n_item_batchs = n_items // i_batch_size + 1
                rate_batch = np.zeros(shape=(len(user_batch), n_items))

                i_count = 0
                for i_batch_id in range(n_item_batchs):
                    i_start = i_batch_id * i_batch_size
                    i_end = min((i_batch_id + 1) * i_batch_size, n_items)

                    item_batch = torch.LongTensor(np.array(range(i_start, i_end))).view(i_end-i_start).to(device)
                    i_g_embddings = entity_gcn_emb[item_batch]

                    i_rate_batch = model.rating(u_g_embeddings, i_g_embddings).detach().cpu()

                    rate_batch[:, i_start: i_end] = i_rate_batch
                    i_count += i_rate_batch.shape[1]

                assert i_count == n_items
            else:
                # all-item test
                item_batch = torch.LongTensor(np.array(range(0, n_items))).view(n_items, -1).to(device)
                i_g_embddings = entity_gcn_emb[item_batch]
                rate_batch = model.rating(u_g_embeddings, i_g_embddings).detach().cpu()

            user_batch_rating_uid = zip(rate_batch, user_list_batch) # 推荐转为 numpy

            # *** 关键修改在这里 ***
            # 使用 partial 绑定所有需要的参数
            test_one_user_partial = partial(test_one_user,
                                            train_user_set=train_user_set,
                                            test_user_set=test_user_set,
                                            n_items=n_items,
                                            Ks=Ks,
                                            args=args,
                                            ranklist_by_heapq=ranklist_by_heapq,
                                            ranklist_by_sorted=ranklist_by_sorted,
                                            get_performance=get_performance)

            batch_result = pool.map(test_one_user_partial, user_batch_rating_uid)
            count += len(batch_result)

            for re in batch_result:
                result['precision'] += re['precision']/n_test_users
                result['recall'] += re['recall']/n_test_users
                result['ndcg'] += re['ndcg']/n_test_users
                result['hit_ratio'] += re['hit_ratio']/n_test_users
                result['auc'] += re['auc']/n_test_users

    assert count == n_test_users
    # 使用 with 语句后，不需要手动 pool.close()
    return result


def test(model, user_dict, n_params, Ks=[20], batch_size_eval=512):
    """
    Evaluate:
        - Recall
        - NDCG
        - Precision
        - Hit Ratio
        - Tail Recall
        - Tail NDCG
        - Head Recall
        - Head NDCG

    Long-tail evaluation version.
    """

    model.eval()

    device = next(model.parameters()).device

    test_user_set = user_dict['test_user_set']
    train_user_set = user_dict['train_user_set']

    K = Ks[0]

    rec_list = {}

    recalls = []
    ndcgs = []
    precisions = []
    hit_ratios = []

    tail_recalls = []
    tail_ndcgs = []

    head_recalls = []
    head_ndcgs = []

    test_users = list(test_user_set.keys())
    num_test = len(test_users)

    # =========================================================
    # Generate embeddings ONCE
    # =========================================================

    user_gcn_emb, item_gcn_emb = model.generate()

    # =========================================================
    # Batch evaluation
    # =========================================================

    for start in range(0, num_test, batch_size_eval):

        end = min(start + batch_size_eval, num_test)

        batch_users = test_users[start:end]

        users = torch.LongTensor(batch_users).to(device)

        # -----------------------------------------------------
        # rating scores
        # -----------------------------------------------------

        u_g_embeddings = user_gcn_emb[users]

        rating = model.rating(
            u_g_embeddings,
            item_gcn_emb
        )

        # -----------------------------------------------------
        # mask train interactions
        # -----------------------------------------------------

        for i, u in enumerate(batch_users):

            tr_items = train_user_set.get(u, [])

            if isinstance(tr_items, set):
                tr_items_list = list(tr_items)
            else:
                tr_items_list = list(tr_items)

            valid_items = [
                item for item in tr_items_list
                if 0 <= item < rating.shape[1]
            ]

            if len(valid_items) > 0:
                rating[i, valid_items] = -1e9

        # -----------------------------------------------------
        # Top-K
        # -----------------------------------------------------

        _, topk_idx = torch.topk(rating, K, dim=1)

        topk_idx = topk_idx.cpu().numpy()

        # =====================================================
        # Evaluate each user
        # =====================================================

        for i, u in enumerate(batch_users):

            true_items_raw = test_user_set.get(u, [])

            if isinstance(true_items_raw, set):
                true_items = true_items_raw
            else:
                true_items = set(true_items_raw)

            # save recommendation list
            rec_list[u] = list(topk_idx[i])

            # =================================================
            # Overall Metrics
            # =================================================

            hits = 0

            for item in topk_idx[i]:
                if item in true_items:
                    hits += 1

            recalls.append(
                hits / len(true_items)
                if len(true_items) > 0 else 0.0
            )

            precisions.append(hits / K)

            # NDCG
            dcg = 0.0

            for rank, item in enumerate(topk_idx[i]):
                if item in true_items:
                    dcg += 1.0 / np.log2(rank + 2)

            idcg = 0.0

            for idx in range(min(len(true_items), K)):
                idcg += 1.0 / np.log2(idx + 2)

            ndcgs.append(
                dcg / idcg if idcg > 0 else 0.0
            )

            hit_ratios.append(
                1.0 if hits > 0 else 0.0
            )

            # =================================================
            # Tail Metrics
            # =================================================

            tail_true_items = set([
                item for item in true_items
                if item in TAIL_ITEMS
            ])

            tail_hit = 0

            for item in topk_idx[i]:
                if item in tail_true_items:
                    tail_hit += 1

            tail_recalls.append(
                tail_hit / len(tail_true_items)
                if len(tail_true_items) > 0 else 0.0
            )

            # Tail NDCG

            tail_dcg = 0.0

            for rank, item in enumerate(topk_idx[i]):
                if item in tail_true_items:
                    tail_dcg += 1.0 / np.log2(rank + 2)

            tail_idcg = 0.0

            for idx in range(
                    min(len(tail_true_items), K)):
                tail_idcg += 1.0 / np.log2(idx + 2)

            tail_ndcgs.append(
                tail_dcg / tail_idcg
                if tail_idcg > 0 else 0.0
            )

            # =================================================
            # Head Metrics
            # =================================================

            head_true_items = set([
                item for item in true_items
                if item in HEAD_ITEMS
            ])

            head_hit = 0

            for item in topk_idx[i]:
                if item in head_true_items:
                    head_hit += 1

            head_recalls.append(
                head_hit / len(head_true_items)
                if len(head_true_items) > 0 else 0.0
            )

            # Head NDCG

            head_dcg = 0.0

            for rank, item in enumerate(topk_idx[i]):
                if item in head_true_items:
                    head_dcg += 1.0 / np.log2(rank + 2)

            head_idcg = 0.0

            for idx in range(
                    min(len(head_true_items), K)):
                head_idcg += 1.0 / np.log2(idx + 2)

            head_ndcgs.append(
                head_dcg / head_idcg
                if head_idcg > 0 else 0.0
            )

    # =========================================================
    # Final results
    # =========================================================

    ret = {

        'recall': [
            np.mean(recalls)
            if len(recalls) > 0 else 0.0
        ],

        'ndcg': [
            np.mean(ndcgs)
            if len(ndcgs) > 0 else 0.0
        ],

        'precision': [
            np.mean(precisions)
            if len(precisions) > 0 else 0.0
        ],

        'hit_ratio': [
            np.mean(hit_ratios)
            if len(hit_ratios) > 0 else 0.0
        ],

        # =====================================================
        # Tail Metrics
        # =====================================================

        'tail_recall': [
            np.mean(tail_recalls)
            if len(tail_recalls) > 0 else 0.0
        ],

        'tail_ndcg': [
            np.mean(tail_ndcgs)
            if len(tail_ndcgs) > 0 else 0.0
        ],

        # =====================================================
        # Head Metrics
        # =====================================================

        'head_recall': [
            np.mean(head_recalls)
            if len(head_recalls) > 0 else 0.0
        ],

        'head_ndcg': [
            np.mean(head_ndcgs)
            if len(head_ndcgs) > 0 else 0.0
        ],

        'rec_list': rec_list
    }

    return ret

def user_bucket_eval(model, test_set, train_user_items, topk, Ks=[20]):
    """
    model: 你的 CIDR 模型
    test_set: dict {user: [test_items]}
    train_user_items: dict {user: [items interacted in train]}
    topk: 推荐列表长度
    """
    # 1) 统计每个用户的历史交互数（用 train 集）
    user_hist_cnt = {u: len(train_user_items.get(u, [])) for u in test_set.keys()}

    # 2) 分桶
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

    # 3) 为每个桶分别计算 recall 和 ndcg
    print("\n====== User Bucket Performance ======")
    for bucket_name, users in buckets.items():
        if len(users) == 0:
            continue

        recall_list, ndcg_list = [], []

        for u in users:
            # 生成 top-k 推荐
            scores = model.full_predict(u)  # 你之前改好的 full_predict
            scores[train_user_items.get(u, [])] = -1e9  # 屏蔽已交互
            _, ranked_items = torch.topk(scores, topk)
            ranked_items = ranked_items.cpu().tolist()

            # 真实正例（测试集）
            gt_items = set(test_set[u])

            # recall
            hit_count = len(gt_items & set(ranked_items))
            recall = hit_count / len(gt_items) if len(gt_items) > 0 else 0
            recall_list.append(recall)

            # ndcg
            dcg = 0.0
            for idx, item in enumerate(ranked_items):
                if item in gt_items:
                    dcg += 1 / math.log2(idx + 2)
            idcg = sum([1 / math.log2(i + 2) for i in range(len(gt_items))])
            ndcg = dcg / idcg if idcg > 0 else 0
            ndcg_list.append(ndcg)

        print(
            f"{bucket_name:6s} | users={len(users):5d} | Recall@{topk}: {sum(recall_list) / len(recall_list):.4f} | NDCG@{topk}: {sum(ndcg_list) / len(ndcg_list):.4f}")
