# CIDR.py
from utils.timer import TimeCounter
import random
import numpy as np
import torch
import torch.nn as nn
from .AttnHGCN import AttnHGCN
from .contrast import Contrast
from logging import getLogger
import math
import torch.nn.functional as F
from torch_scatter import scatter_sum, scatter_mean
from scipy import sparse as sp


def _adaptive_kg_drop_cl(edge_index, edge_type, edge_attn_score, keep_rate):
    _, least_attn_edge_id = torch.topk(-edge_attn_score,
                                       int((1-keep_rate) * edge_attn_score.shape[0]), sorted=False)
    cl_kg_mask = torch.ones_like(edge_attn_score).bool()
    cl_kg_mask[least_attn_edge_id] = False
    cl_kg_edge = edge_index[:, cl_kg_mask]
    cl_kg_type = edge_type[cl_kg_mask]
    return cl_kg_edge, cl_kg_type

def _adaptive_ui_drop_cl(item_attn_mean, inter_edge, inter_edge_w, keep_rate=0.7, samp_func = "torch"):
    inter_attn_prob = item_attn_mean[inter_edge[1]]
    # add gumbel noise
    noise = -torch.log(-torch.log(torch.rand_like(inter_attn_prob)))
    """ prob based drop """
    inter_attn_prob = inter_attn_prob + noise
    inter_attn_prob = F.softmax(inter_attn_prob, dim=0)

    if samp_func == "np":
        sampled_edge_idx = np.random.choice(np.arange(inter_edge_w.shape[0]), size=int(keep_rate * inter_edge_w.shape[0]), replace=False, p=inter_attn_prob.cpu().numpy())
    else:
        sampled_edge_idx = torch.multinomial(inter_attn_prob, int(keep_rate * inter_edge_w.shape[0]), replacement=False)

    return inter_edge[:, sampled_edge_idx], inter_edge_w[sampled_edge_idx]/keep_rate


def _relation_aware_edge_sampling(edge_index, edge_type, n_relations, samp_rate=0.5):
    for i in range(n_relations - 1):
        edge_index_i, edge_type_i = _edge_sampling(
            edge_index[:, edge_type == i], edge_type[edge_type == i], samp_rate)
        if i == 0:
            edge_index_sampled = edge_index_i
            edge_type_sampled = edge_type_i
        else:
            edge_index_sampled = torch.cat(
                [edge_index_sampled, edge_index_i], dim=1)
            edge_type_sampled = torch.cat(
                [edge_type_sampled, edge_type_i], dim=0)
    return edge_index_sampled, edge_type_sampled


def _mae_edge_mask_adapt_mixed(edge_index, edge_type, topk_egde_id):
    n_edges = edge_index.shape[1]
    topk_egde_id = topk_egde_id.cpu().numpy()
    topk_mask = np.zeros(n_edges, dtype=bool)
    topk_mask[topk_egde_id] = True
    # add another group of random mask
    random_indices = np.random.choice(
        n_edges, size=topk_egde_id.shape[0], replace=False)
    random_mask = np.zeros(n_edges, dtype=bool)
    random_mask[random_indices] = True
    # combine two masks
    mask = topk_mask | random_mask

    remain_edge_index = edge_index[:, ~mask]
    remain_edge_type = edge_type[~mask]
    masked_edge_index = edge_index[:, mask]
    masked_edge_type = edge_type[mask]

    return remain_edge_index, remain_edge_type, masked_edge_index, masked_edge_type, mask

def _edge_sampling(edge_index, edge_type, samp_rate=0.5):
    n_edges = edge_index.shape[1]
    random_indices = np.random.choice(
        n_edges, size=int(n_edges * samp_rate), replace=False)
    return edge_index[:, random_indices], edge_type[random_indices]


def _sparse_dropout(i, v, keep_rate=0.5):
    noise_shape = i.shape[1]

    random_tensor = keep_rate
    random_tensor += torch.rand(noise_shape).to(i.device)
    dropout_mask = torch.floor(random_tensor).type(torch.bool)

    i = i[:, dropout_mask]
    v = v[dropout_mask] / keep_rate

    return i, v

# -----------------------
# Small Propensity estimator for IPS
# -----------------------
class PropensityNet(nn.Module):
    def __init__(self, n_users, n_items, dim):
        super().__init__()
        self.u_emb = nn.Embedding(n_users, dim)
        self.i_emb = nn.Embedding(n_items, dim)
        nn.init.xavier_uniform_(self.u_emb.weight)
        nn.init.xavier_uniform_(self.i_emb.weight)
        self.mlp = nn.Sequential(
            nn.Linear(dim*2, dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, 1)
        )

    def forward(self, users, items):
        """
        users: [B] (indices)
        items: [B] (indices)
        return: propensity score in (0,1) shape [B]
        """
        ue = self.u_emb(users)
        ie = self.i_emb(items)
        logit = self.mlp(torch.cat([ue, ie], dim=1)).squeeze(-1)
        return torch.sigmoid(logit)

# -----------------------
# 主类：CIDR（基于你原来 KGRec 的完整实现 + 因果开关）
# -----------------------
class CIDR(nn.Module):
    def __init__(self, data_config, args_config, graph, adj_mat, hp_dict=None):
        """
        data_config: dict with n_users, n_items, n_relations, n_entities, n_nodes
        args_config: argparse or config-like with fields used in original KGRec (dim, l2, context_hops, ...)
        graph: list of edges
        adj_mat: scipy sparse adjacency (for user-item interaction)
        hp_dict: optional dict to override attributes (fine tune hyperparams)
        """
        super(CIDR, self).__init__()
        self.args_config = args_config
        self.logger = getLogger()

        # ---- 基本尺寸 ----
        self.n_users = data_config['n_users']
        self.n_items = data_config['n_items']
        self.n_relations = data_config['n_relations']
        self.n_entities = data_config['n_entities']  # include items
        self.n_nodes = data_config['n_nodes']  # n_users + n_entities

        # ---- 超参: 从 args_config 读取（和你原实现一致） ----
        self.decay = args_config.l2
        self.emb_size = args_config.dim
        self.use_disentanglement = getattr(args_config, 'use_disentanglement', False)
        self.disen_lambda_ind = getattr(args_config, 'disen_lambda_ind', 1e-5) # 独立性损失权重
        self.disen_lambda_pop = getattr(args_config, 'disen_lambda_pop', 1e-5) # 流行度监督损失权重
        self.context_hops = args_config.context_hops
        self.node_dropout = args_config.node_dropout
        self.node_dropout_rate = args_config.node_dropout_rate
        self.mess_dropout = args_config.mess_dropout
        self.mess_dropout_rate = args_config.mess_dropout_rate
        self.device = torch.device("cuda:" + str(args_config.gpu_id)) if args_config.cuda \
            else torch.device("cpu")

        self.ablation = args_config.ab

        self.mae_coef = getattr(args_config, 'mae_coef', args_config.mae_coef)
        self.mae_msize = getattr(args_config, 'mae_msize', args_config.mae_msize)
        self.cl_coef = getattr(args_config, 'cl_coef', args_config.cl_coef)
        self.tau = getattr(args_config, 'cl_tau', args_config.cl_tau)
        self.cl_drop = getattr(args_config, 'cl_drop_ratio', args_config.cl_drop_ratio)
        # inv_lambda: weight for causal invariance InfoNCE (L_inv). Default to cl_coef if not provided.
        self.inv_lambda = getattr(args_config, 'inv_lambda', 0.1)
        # sep_lambda: weight for semantic separation loss (L_sep)
        self.sep_lambda = getattr(args_config, 'sep_lambda', 0.1)
        self.samp_func = "torch"

        # dataset-specific overrides (保留原逻辑)
        if args_config.dataset == 'last-fm':
            self.mae_coef = 0.1
            self.mae_msize = 256
            self.cl_coef = 0.01
            self.tau = 1.0
            self.cl_drop = 0.5
        elif args_config.dataset == 'mind-f':
            self.mae_coef = 0.1
            self.mae_msize = 256
            self.cl_coef = 0.001
            self.tau = 0.1
            self.cl_drop = 0.6
            self.samp_func = "np"
        elif args_config.dataset == 'alibaba-fashion':
            self.mae_coef = 0.1
            self.mae_msize = 256
            self.cl_coef = 0.001
            self.tau = 0.2
            self.cl_drop = 0.5

        # ---- 因果相关开关（可在 args_config 中设置） ----
        # 这些属性都可以直接在 args_config 中传入（或用 hp_dict 覆盖）
        self.use_ips = getattr(args_config, 'use_ips', True)
        self.ips_floor = getattr(args_config, 'ips_floor', 0.05)
        self.use_causal_edge = getattr(args_config, 'use_causal_edge', True)
        self.causal_gamma = getattr(args_config, 'causal_gamma', 1.0)
        self.causal_keep = getattr(args_config, 'causal_keep', 0.7)
        self.causal_sample_ratio = getattr(args_config, 'causal_sample_ratio', 0.5)
        self.use_cfcl = getattr(args_config, 'use_cfcl', False)
        self.cf_cl_coef = getattr(args_config, 'cf_cl_coef', 0.01)
        self.cf_num = getattr(args_config, 'cf_num', 512)
        self.use_causal_rating = getattr(args_config, 'use_causal_rating', True)
        self.pop_alpha = getattr(args_config, 'pop_alpha', 0.1)
        self.cf_beta = getattr(args_config, 'cf_beta', 0.1)

        # update hps via hp_dict
        if hp_dict is not None:
            for k,v in hp_dict.items():
                setattr(self, k, v)

        # ---- 图结构转换与初始化 ----
        self.inter_edge, self.inter_edge_w = self._convert_sp_mat_to_tensor(adj_mat)
        self.edge_index, self.edge_type = self._get_edges(graph)

        self._init_weight()
        #self.all_embed = nn.Parameter(self.all_embed)

        # ---- 子模块（尽量沿用原来参数） ----
        self.gcn = AttnHGCN(channel=self.emb_size,
                       n_hops=self.context_hops,
                       n_users=self.n_users,
                       n_relations=self.n_relations,
                       node_dropout_rate=self.node_dropout_rate,
                       mess_dropout_rate=self.mess_dropout_rate)
        self.contrast_fn = Contrast(self.emb_size, tau=self.tau)

        # ---- IPS: propensity net ----
        if self.use_ips:
            # 使用较小的维度避免过拟合
            p_dim = max(16, self.emb_size // 2)
            self.propensity = PropensityNet(self.n_users, self.n_items, p_dim).to(self.device)
        # if self.use_disentanglement:
        #     # 流行度预测器，用混杂嵌入 I_c 来预测流行度
        #     self.popularity_predictor = nn.Sequential(
        #         nn.Linear(self.emb_size, self.emb_size // 2),
        #         nn.LeakyReLU(0.2, inplace=True),
        #         nn.Linear(self.emb_size // 2, 1)
        #     ).to(self.device)
        self.popularity_predictor = nn.Linear(self.emb_size, 1).to(self.device)
        # ---- 预计算 item_pop (作为因果评分的流行度校正项) ----
        with torch.no_grad():
            deg = torch.zeros(self.n_items, device=self.device)
            # inter_edge: [2, E] where second dim is node id (user/item offset)
            item_ids = self.inter_edge[1] - self.n_users
            mask = (item_ids >= 0) & (item_ids < self.n_items)
            item_ids = item_ids[mask]
            if item_ids.numel() > 0:
                deg.index_add_(0, item_ids, torch.ones_like(item_ids, dtype=torch.float))
            # normalize to [0,1]
            if deg.max() > 0:
                pop = (deg - deg.min()) / (deg.max() - deg.min() + 1e-12)
            else:
                pop = deg
            # register buffer so it moves with model
            self.register_buffer('item_pop', pop)

        # keep some old compatibility hp
        self.kg_drop_test_keep_rate = getattr(args_config, 'kg_drop_test_keep_rate', 1.0)

        # self.print_shapes()

    def full_predict(self, users):
        """
        兼容 Stage1 / Stage2 与 解耦双通道 embedding
        """
        # --- Stage1: all_embed 存在 ---
        if hasattr(self, "all_embed"):
            all_embed = self.all_embed
            user_emb = all_embed[users]  # (B, D)
            item_emb = all_embed[self.n_users: self.n_users + self.n_items]  # (n_items, D)
            return torch.matmul(user_emb, item_emb.t())

        # --- Stage2: 使用 user_embedding & entity_embedding ---
        elif hasattr(self, "user_embedding") and hasattr(self, "entity_embedding"):
            user_emb = self.user_embedding(users)  # (B, D)

            full_item_emb = self.entity_embedding.weight[:self.n_items]  # (n_items, 2D)  ← 包含 I_s + I_c

            # ✅ 只取前 emb_size 部分作为结构语义通道 (I_s)
            item_emb = full_item_emb[:, :self.emb_size]  # (n_items, D)

            return torch.matmul(user_emb, item_emb.t())

        else:
            raise ValueError("Embedding structure not recognized.")

    # -----------------------
    # init / util
    # -----------------------
    def _init_weight(self):
        initializer = nn.init.xavier_uniform_
        if self.use_disentanglement:
            # 创建独立的 nn.Embedding 层
            self.user_embedding = nn.Embedding(self.n_users, self.emb_size).to(self.device)
            # 实体嵌入维度加倍
            self.entity_embedding = nn.Embedding(self.n_entities, self.emb_size * 2).to(self.device)

            initializer(self.user_embedding.weight)
            initializer(self.entity_embedding.weight)

            # 在解耦模式下,不再使用统一的 self.all_embed
        else:
            # 原始逻辑: 使用统一的 all_embed
            self.all_embed = initializer(torch.empty(self.n_nodes, self.emb_size))
            self.all_embed = nn.Parameter(self.all_embed)

    def _convert_sp_mat_to_tensor(self, X):
        coo = X.tocoo()
        i = torch.LongTensor([coo.row, coo.col])
        v = torch.from_numpy(coo.data).float()
        return i.to(self.device), v.to(self.device)

    def _get_indices(self, X):
        coo = X.tocoo()
        return torch.LongTensor([coo.row, coo.col]).t()  # [-1, 2]

    def _get_edges(self, graph):
        graph_tensor = torch.tensor(list(graph.edges))  # [-1, 3]
        index = graph_tensor[:, :-1]  # [-1, 2]
        type = graph_tensor[:, -1]  # [-1, 1]
        return index.t().long().to(self.device), type.long().to(self.device)

    # -----------------------
    # IPS 权重计算
    # -----------------------
    def _ips_weight(self, users_idx, items_idx):
        """
        users_idx, items_idx: LongTensor of shape [B] (indices)
        returns: weight tensor [B], clipped by ips_floor
        """
        if not self.use_ips:
            return None
        with torch.no_grad():
            p = self.propensity(users_idx, items_idx)  # [B]
            p = torch.clamp(p, min=self.ips_floor)
            w = 1.0 / p
            # normalize to avoid训练不稳定（可选）：除以 mean
            w = w / (w.mean() + 1e-12)
        return w

    # -----------------------
    # 因果边效应估计（Δ-effect）
    # -----------------------
    @torch.no_grad()
    def _delta_effect(self, user_emb, item_emb, base_edge_index, base_edge_type,
                      inter_edge, inter_edge_w, candidate_edge_index, sample_ratio=0.5):
        """
        近似边的因果效应：删除 candidate 边后的端点嵌入变化量之和（归一化返回）
        说明：
          - 本函数会对 candidate_edge_index 做子采样（由 sample_ratio 控制）以限流。
          - 因为要生成一个删除后版本的边集，内部会把 base_edge_index 移到 CPU 作 numpy 处理（在大图上可能消耗较多内存）。
          - 返回 tensor 与 candidate_edge_index 在第二维度上长度一致。
        """
        device = base_edge_index.device
        m = candidate_edge_index.shape[1]
        m_s = max(1, int(sample_ratio * m))
        perm = torch.randperm(m, device=device)[:m_s]
        cand_sub = candidate_edge_index[:, perm]  # [2, m_s]

        # baseline embeddings (entity-level)
        ent_base, _ = self.gcn(user_emb, item_emb, base_edge_index, base_edge_type,
                               inter_edge, inter_edge_w, mess_dropout=False)
        # ent_base.shape -> [n_entities, emb_size]
        # nodes involved in cand_sub
        nodes = torch.unique(cand_sub.flatten())

        base_ht = ent_base[nodes]  # [|nodes|, emb]

        # 构造删除后的边集合: 在 CPU 上用 numpy 做过滤（通常是最简实现）
        nE = ent_base.shape[0]
        key_all = (base_edge_index[0].cpu().numpy().astype(np.int64) * int(nE)) + base_edge_index[
            1].cpu().numpy().astype(np.int64)
        key_del = (cand_sub[0].cpu().numpy().astype(np.int64) * int(nE)) + cand_sub[1].cpu().numpy().astype(np.int64)

        # keep indices = those keys not in key_del
        keep_mask = ~np.isin(key_all, key_del)
        keep_idx = np.where(keep_mask)[0]
        if keep_idx.size == 0:
            # 如果全部被删除（极端情况），就不做删除，返回 zeros
            delta_edge = torch.zeros(m, device=device)
            return delta_edge

        keep_idx_t = torch.tensor(keep_idx, dtype=torch.long, device=device)
        intr_edge_index = base_edge_index[:, keep_idx_t]
        intr_edge_type = base_edge_type[keep_idx_t]

        # do forward on intervened graph
        ent_do, _ = self.gcn(user_emb, item_emb, intr_edge_index, intr_edge_type,
                             inter_edge, inter_edge_w, mess_dropout=False)
        do_ht = ent_do[nodes]

        # 节点级 delta：L2 norm
        delta_node = torch.norm(base_ht - do_ht, p=2, dim=1)  # [|nodes|]

        # map node -> delta (size nE)
        node2delta = torch.zeros(nE, device=device)
        node2delta[nodes] = delta_node

        # aggregate到每条 candidate 边（head + tail）
        head_delta = node2delta[candidate_edge_index[0]]
        tail_delta = node2delta[candidate_edge_index[1]]
        delta_edge = head_delta + tail_delta  # [m]

        # 归一化到 [0,1]
        if delta_edge.max() - delta_edge.min() > 1e-12:
            delta_edge = (delta_edge - delta_edge.min()) / (delta_edge.max() - delta_edge.min() + 1e-12)
        else:
            delta_edge = torch.zeros_like(delta_edge)
        return delta_edge

    def _edge_keep_by_score(self, edge_index, edge_type, score, keep_rate):
        k = max(1, int(keep_rate * score.shape[0]))
        topk_values, topk_idx = torch.topk(score, k, sorted=False)
        return edge_index[:, topk_idx], edge_type[topk_idx], topk_values

    def _counterfactual_tail_replace(self, edge_index, edge_type, n_items, n_entities, num_cf):
        m = edge_index.shape[1]
        num_cf = min(num_cf, m)
        idx = torch.randperm(m, device=edge_index.device)[:num_cf]
        cf_edge = edge_index[:, idx].clone()
        cf_type = edge_type[idx]
        # head 不变，tail 用随机实体（0..n_entities-1）
        new_tail = torch.randint(low=0, high=n_entities, size=(num_cf,), device=edge_index.device)
        cf_edge[1] = new_tail
        return cf_edge, cf_type

    def _generate_counterfactual_graph(self, edge_index, edge_type, drop_rate=None, by_popularity=True):
        """
        Generate counterfactual graph G' by dropping edges incident to high-popularity items
        or by random drop. Returns new_edge_index, new_edge_type.

        - if by_popularity: drop edges whose item endpoint (tail) corresponds to top-pop items
        - drop_rate: fraction of edges to drop (if None, use self.cl_drop)
        """
        if drop_rate is None:
            drop_rate = self.cl_drop
        m = edge_index.shape[1]
        if not by_popularity:
            # random sampling
            keep_k = max(1, int((1 - drop_rate) * m))
            idx = torch.randperm(m, device=edge_index.device)[:keep_k]
            return edge_index[:, idx], edge_type[idx]
        # by popularity: find indices of edges whose tail (or head) is high-pop item
        # item nodes are entity indices corresponding to items (depends on your entity id scheme).
        # Here assume tail index >= 0 and maps to entity ids; we use item_pop buffer to get popularity.
        # We compute item_pop per entity id (entities that are items), so need to map edge endpoints to item ids if possible.
        # Simpler and safe: compute tail_ids and if in item range, use item_pop to weight drop prob.
        tail_nodes = edge_index[1]  # entity indices (global)
        # convert to item id by subtracting self.n_users if that's how dataset is organized (consistent with init)
        item_ids = tail_nodes - self.n_users
        # mask for actual items
        item_mask = (item_ids >= 0) & (item_ids < self.n_items)
        # create drop probability per edge: higher pop -> higher prob to be dropped
        probs = torch.ones(m, device=edge_index.device) * drop_rate
        # if we have item_pop info, weight drop prob proportional to pop
        with torch.no_grad():
            pop = torch.zeros(m, device=edge_index.device)
            if item_mask.any():
                valid_item_ids = item_ids[item_mask]
                pop_vals = self.item_pop[valid_item_ids]
                pop[item_mask] = pop_vals
            # normalize pop to [0,1] and combine
            # edges with higher pop more likely dropped
            edge_drop_score = pop
            # convert to keep probability = 1 - drop_score * drop_rate (so drop_rate scales)
            keep_prob = 1.0 - edge_drop_score * float(drop_rate)
            # sample keep indices via multinomial/bernoulli
            bern = torch.rand(m, device=edge_index.device)
            keep_mask = bern < keep_prob
            if keep_mask.sum() == 0:
                # keep at least one
                keep_idx = torch.randperm(m, device=edge_index.device)[:1]
                return edge_index[:, keep_idx], edge_type[keep_idx]
            return edge_index[:, keep_mask], edge_type[keep_mask]

    def _edge_keep_topk_by_popularity(self, edge_index, edge_type, keep_rate):
        """
        alternative: keep top edges whose tail items have low popularity (i.e., drop high-pop edges)
        """
        m = edge_index.shape[1]
        tail_nodes = edge_index[1]
        item_ids = tail_nodes - self.n_users
        item_mask = (item_ids >= 0) & (item_ids < self.n_items)
        pop_vals = torch.zeros(m, device=edge_index.device)
        if item_mask.any():
            pop_vals[item_mask] = self.item_pop[item_ids[item_mask]]
        # we want to keep edges with lower pop -> sort ascending and keep fraction keep_rate
        k = max(1, int(keep_rate * m))
        _, idx = torch.topk(-pop_vals, k, sorted=False)  # negative for ascending
        return edge_index[:, idx], edge_type[idx]

        # -----------------------
        # forward（主逻辑）-- 在此处按“开关式叠加”顺序实现
        # 返回： total_loss, loss_dict （与原 KGRec 保持一致）
        # -----------------------

    def forward(self, batch=None):
        """
        batch: dict with keys 'users', 'pos_items', 'neg_items', 'batch_start'
        returns: total_loss, loss_dict
        """
        user = batch['users']
        pos_item = batch['pos_items']
        neg_item = batch['neg_items']
        epoch_start = batch.get('batch_start', 0) == 0

        entity_emb_p = entity_emb_c = None

        if self.use_disentanglement:
            # 解耦模式: 从独立的层获取嵌入
            user_emb_orig = self.user_embedding.weight
            entity_emb_orig = self.entity_embedding.weight

            # 解耦实体表征
            entity_emb_p, entity_emb_c = torch.split(entity_emb_orig, self.emb_size, dim=1)

            # 定义后续GCN使用的嵌入 (基于纯粹的因果部分)
            entity_emb_for_gcn = entity_emb_p
            # 定义后续 attention computer 使用的 item 嵌入 (也应该是因果部分)
            item_emb = entity_emb_p  # item_emb 是 entity_emb 的一部分

        else:
            # 原始模式: 从 all_embed 切片
            user_emb_orig = self.all_embed[:self.n_users, :]
            entity_emb_orig = self.all_embed[self.n_users:, :]

            # 定义后续GCN和 attention computer 使用的嵌入
            entity_emb_for_gcn = entity_emb_orig
            item_emb = entity_emb_orig  # 在原始模式下, item_emb 就是 entity_emb
        user_emb = user_emb_orig

        # ==========================================================

        # 现在, disen_loss, GCN, MAE, CL 等所有模块都可以安全地使用上面定义的变量了
        disen_loss_ind = disen_loss_pop = torch.tensor(0.0, device=self.device)
        if self.use_disentanglement:
            # 独立性损失 (Orthogonality Constraint)
            correlation = torch.sum(entity_emb_p * entity_emb_c, dim=1)
            disen_loss_ind = self.disen_lambda_ind * torch.mean(correlation ** 2)

            # 流行度监督损失
            pos_item_emb_c = entity_emb_c[pos_item]
            predicted_popularity = self.popularity_predictor(pos_item_emb_c).squeeze()
            true_popularity = self.item_pop[pos_item].float()
            disen_loss_pop = self.disen_lambda_pop * F.mse_loss(predicted_popularity, true_popularity)

        # ---- 1) 保持原始的 node dropout / sampling pipeline ----
        edge_index, edge_type = _relation_aware_edge_sampling(
            self.edge_index, self.edge_type, self.n_relations, self.node_dropout_rate)

        # compute rationale scores from gcn attention
        # 这里的 item_emb 变量现在总是被正确定义的
        edge_attn_score, edge_attn_logits = self.gcn.norm_attn_computer(
            item_emb, edge_index, edge_type, print=epoch_start, return_logits=True)

        # for adaptive UI MAE
        item_attn_mean_1 = scatter_mean(edge_attn_score, edge_index[0], dim=0, dim_size=self.n_entities)
        item_attn_mean_1[item_attn_mean_1 == 0.] = 1.
        item_attn_mean_2 = scatter_mean(edge_attn_score, edge_index[1], dim=0, dim_size=self.n_entities)
        item_attn_mean_2[item_attn_mean_2 == 0.] = 1.
        item_attn_mean = (0.5 * item_attn_mean_1 + 0.5 * item_attn_mean_2)[:self.n_items]

        # MAE: add noise & select topk
        std = torch.std(edge_attn_score).detach()
        noise = -torch.log(-torch.log(torch.rand_like(edge_attn_score)))
        edge_attn_score_noisy = edge_attn_score + noise
        topk_v, topk_attn_edge_id = torch.topk(
            edge_attn_score_noisy, self.mae_msize, sorted=False)
        top_attn_edge_type = edge_type[topk_attn_edge_id]

        enc_edge_index, enc_edge_type, masked_edge_index, masked_edge_type, mask_bool = _mae_edge_mask_adapt_mixed(
            edge_index, edge_type, topk_attn_edge_id)

        # inter-edge dropout
        inter_edge, inter_edge_w = _sparse_dropout(
            self.inter_edge, self.inter_edge_w, self.node_dropout_rate)

        # -----------------------
        # 2) 因果边筛选（如果开启）
        #    逻辑：用 edge_attn_score 与 Δ-effect 融合成 causal_score，然后从 enc_edge 上筛选
        # -----------------------
        final_enc_edge_index = enc_edge_index
        final_enc_edge_type = enc_edge_type
        if self.use_causal_edge:
            # normalize attention
            attn = edge_attn_score_noisy
            attn_norm = (attn - attn.min()) / (attn.max() - attn.min() + 1e-12)
            # 只在 enc_edge_index 上计算 delta（减少计算量）
            # candidate = enc_edge_index ; we compute delta for edges in enc_edge_index
            candidate_edge_index = enc_edge_index
            # delta_norm: 对 candidate edges 的因果效应估计
            delta_norm = self._delta_effect(user_emb, item_emb,
                                            enc_edge_index, enc_edge_type,
                                            inter_edge, inter_edge_w,
                                            candidate_edge_index,
                                            sample_ratio=self.causal_sample_ratio)
            # 需要保证 delta_norm 与 enc_edge_index 的 edge 数一致
            # 因 attn_norm 长度 = total edge num (edge_index), 我们需要取对应 enc edges 的 attn_norm
            # 为此先构造 mapping：找到 enc_edge indices 在原 edge_index 中的位置（可能重复/顺序不同）
            # 这里采用简单策略：recompute attn for enc_edge only (call norm_attn_computer on enc)
            enc_attn, _ = self.gcn.norm_attn_computer(item_emb, enc_edge_index, enc_edge_type, return_logits=True)
            enc_attn_norm = (enc_attn - enc_attn.min()) / (enc_attn.max() - enc_attn.min() + 1e-12)
            # causal fusion
            causal_score = enc_attn_norm * (1.0 + self.causal_gamma * delta_norm)
            # keep top causal_keep fraction
            final_enc_edge_index, final_enc_edge_type, kept_vals = self._edge_keep_by_score(
                enc_edge_index, enc_edge_type, causal_score, keep_rate=self.causal_keep
            )
        # else: final_enc_edge_index = enc_edge_index (already assigned)

        # -----------------------
        # 3) forward GCN on final edge set -> 得到实体与用户嵌入
        # -----------------------
        entity_gcn_emb, user_gcn_emb = self.gcn(user_emb_orig,
                                                entity_emb_for_gcn,  # <--- 使用解耦后的因果嵌入
                                                final_enc_edge_index,
                                                final_enc_edge_type,
                                                inter_edge,
                                                inter_edge_w,
                                                mess_dropout=self.mess_dropout)

        u_e = user_gcn_emb[user]
        pos_e_gcn = entity_gcn_emb[pos_item]
        neg_e_gcn = entity_gcn_emb[neg_item]

        # -----------------------
        # 4) BPR loss (支持 IPS 加权)
        # -----------------------
        if self.use_disentanglement:
            # 使用解耦范式计算 BPR Loss

            # 获取正负样本的混杂嵌入 I_c
            pos_item_emb_c = entity_emb_c[pos_item]
            neg_item_emb_c = entity_emb_c[neg_item]

            # 计算因果得分 (来自 GCN 输出)
            pos_scores_causal = torch.sum(u_e * pos_e_gcn, dim=1)
            neg_scores_causal = torch.sum(u_e * neg_e_gcn, dim=1)

            # 计算偏差得分 (来自用户嵌入和混杂嵌入 I_c)
            pos_scores_bias = torch.sum(u_e * pos_item_emb_c, dim=1)
            neg_scores_bias = torch.sum(u_e * neg_item_emb_c, dim=1)

            # 总得分 = 因果得分 + 偏差得分
            pos_scores = pos_scores_causal + pos_scores_bias
            neg_scores = neg_scores_causal + neg_scores_bias

            # 使用您的 create_bpr_loss (无需修改)
            bpr_w = self._ips_weight(user, pos_item) if self.use_ips else None
            loss, rec_loss, reg_loss = self.create_bpr_loss_from_scores(pos_scores, neg_scores, u_e, pos_e_gcn,
                                                                        neg_e_gcn, weight=bpr_w)

        else:
            # 原始 BPR Loss 逻辑
            bpr_w = self._ips_weight(user, pos_item) if self.use_ips else None
            loss, rec_loss, reg_loss = self.create_bpr_loss(u_e, pos_e_gcn, neg_e_gcn, weight=bpr_w)

        # -----------------------
        # 5) MAE loss (保持原逻辑)
        # -----------------------
        node_pair_emb = entity_gcn_emb[masked_edge_index.t()]
        masked_edge_emb = self.gcn.relation_emb[
            masked_edge_type - 1] if masked_edge_type is not None and masked_edge_type.numel() > 0 else None
        mae_loss = self.mae_coef * self.create_mae_loss(node_pair_emb, masked_edge_emb)

        # -----------------------
        # 6) CL task (保留原 adaptive sampling) + 可选 CF-CL
        # -----------------------
        cl_kg_edge, cl_kg_type = _adaptive_kg_drop_cl(
            edge_index, edge_type, edge_attn_score, keep_rate=1 - self.cl_drop)
        cl_ui_edge, cl_ui_w = _adaptive_ui_drop_cl(
            item_attn_mean, inter_edge, inter_edge_w, 1 - self.cl_drop, samp_func=self.samp_func)

        item_agg_ui = self.gcn.forward_ui(
            user_emb, item_emb[:self.n_items], cl_ui_edge, cl_ui_w)
        item_agg_kg = self.gcn.forward_kg(
            item_emb, cl_kg_edge, cl_kg_type)[:self.n_items]
        cl_loss = self.cl_coef * self.contrast_fn(item_agg_ui, item_agg_kg)

        # optional: counterfactual contrast (CF-CL)
        if self.use_cfcl:
            cf_edge_idx, cf_edge_type = self._counterfactual_tail_replace(
                cl_kg_edge, cl_kg_type, n_items=self.n_items, n_entities=self.n_entities, num_cf=self.cf_num
            )
            item_agg_kg_cf = self.gcn.forward_kg(item_emb, cf_edge_idx, cf_edge_type)[:self.n_items]
            cf_cl_loss = self.cf_cl_coef * self.contrast_fn(item_agg_kg, item_agg_kg_cf)
            cl_loss = cl_loss + cf_cl_loss

        # -----------------------
        # --- CHANGES: 7) 因果不变性损失 L_inv （InfoNCE between G and G'） ---
        # Generate G' (counterfactual graph) and compute item representations on it
        # We use a simple popularity-based drop here; you can swap in algorithm1 for exact behavior.
        # -----------------------
        inv_loss = torch.tensor(0.0, device=self.device)
        sep_loss = torch.tensor(0.0, device=self.device)
        if self.inv_lambda > 0:
            # generate counterfactual graph G' (drop edges connected to popular items)
            cf_edge_index, cf_edge_type = self._generate_counterfactual_graph(final_enc_edge_index, final_enc_edge_type, drop_rate=self.cl_drop, by_popularity=True)
            # compute item representations for original enc set and counterfactual set
            item_agg_kg_orig = self.gcn.forward_kg(item_emb, final_enc_edge_index, final_enc_edge_type)[:self.n_items]
            item_agg_kg_cf = self.gcn.forward_kg(item_emb, cf_edge_index, cf_edge_type)[:self.n_items]
            # InfoNCE style contrast (use your contrast_fn)
            inv_loss = self.inv_lambda * self.contrast_fn(item_agg_kg_orig, item_agg_kg_cf)

        # -----------------------
        # --- CHANGES: 8) 语义功能分离损失 L_sep（IB 式对比实现） ---
        # We treat entity_emb_p (causal) vs entity_emb_c (confounding) on the batch items as positives/negatives
        # -----------------------
        if self.use_disentanglement and self.sep_lambda > 0:
            # get batch-level causal & confounding embeddings for pos items
            ec_batch = entity_emb_p[pos_item]   # causal (kept by GCN)
            ep_batch = entity_emb_c[pos_item]   # confounding (to be compressed)
            # Use contrast_fn to push ec toward invariance and treat ep as negatives/hard-neg
            # Note: contrast_fn expects two views; here we use (ec_batch, ep_batch) as pairwise positive-negative contrast
            # This implements a pressure that forces ec to be discriminative w.r.t. Y while compressing X info.
            sep_loss = self.sep_lambda * self.contrast_fn(ec_batch, ep_batch)

        # -----------------------
        # 9) 汇总损失并返回
        # -----------------------
        loss_dict = {
            "rec_loss": loss.item() if isinstance(loss, torch.Tensor) else float(loss),
            "reg_loss": reg_loss.item() if isinstance(loss, torch.Tensor) else float(reg_loss),
            "mae_loss": mae_loss.item() if isinstance(mae_loss, torch.Tensor) else float(mae_loss),
            "cl_loss": cl_loss.item() if isinstance(cl_loss, torch.Tensor) else float(cl_loss),
            "inv_loss": inv_loss.item() if isinstance(inv_loss, torch.Tensor) else float(inv_loss),
            "sep_loss": sep_loss.item() if isinstance(sep_loss, torch.Tensor) else float(sep_loss),
        }
        total_loss = loss + mae_loss + cl_loss + inv_loss + sep_loss
        # 将解耦损失加入总损失和日志
        if self.use_disentanglement:
            total_loss += disen_loss_ind + disen_loss_pop
            loss_dict["disen_ind_loss"] = disen_loss_ind.item()
            loss_dict["disen_pop_loss"] = disen_loss_pop.item()

        return total_loss, loss_dict

        # -----------------------
        # bpr / mae / rating / utils (保留并扩展)
        # -----------------------

    def calc_topk_attn_edge(self, entity_emb, edge_index, edge_type, k):
        edge_attn_score = self.gcn.norm_attn_computer(
            entity_emb, edge_index, edge_type, return_logits=True)
        positive_mask = edge_attn_score > 0
        edge_attn_score = edge_attn_score[positive_mask]
        edge_index = edge_index[:, positive_mask]
        edge_type = edge_type[positive_mask]
        topk_values, topk_indices = torch.topk(
            edge_attn_score, k, sorted=False)
        return edge_index[:, topk_indices], edge_type[topk_indices]

    def generate(self):
        # 改造 generate 以支持解耦模式
        if self.use_disentanglement:
            user_emb_orig = self.user_embedding.weight
            entity_emb_orig = self.entity_embedding.weight
            entity_emb_p, _ = torch.split(entity_emb_orig, self.emb_size, dim=1)
            entity_emb_for_gcn = entity_emb_p
        else:
            user_emb_orig = self.all_embed[:self.n_users, :]
            entity_emb_orig = self.all_embed[self.n_users:, :]
            entity_emb_for_gcn = entity_emb_orig

        return self.gcn(user_emb_orig,
                        entity_emb_for_gcn,
                        self.edge_index,
                        self.edge_type,
                        self.inter_edge,
                        self.inter_edge_w,
                        mess_dropout=False)[:2]  # 返回 user_gcn_emb, entity_gcn_emb

    def rating(self, u_g_embeddings, i_g_embeddings):
        """保留原始 dot rating，推理/评估时可选择调用 causal_rating"""
        return torch.matmul(u_g_embeddings, i_g_embeddings.t())
    # 解耦模式下的评分函数 ====================
    def disentangled_rating(self, u_g_embeddings, i_g_embeddings):
        # 在预测时，只使用因果得分
        # 注意: i_g_embeddings 已经是 GCN 在 I_p 上推理后的结果，所以直接用它
        return self.rating(u_g_embeddings, i_g_embeddings)
    def create_bpr_loss_from_scores(self, pos_scores, neg_scores, users, pos_items, neg_items, weight=None):
        # 这是一个辅助函数，用于解耦模式，避免重复代码
        batch_size = users.shape[0]
        logits = pos_scores - neg_scores
        if weight is None:
            mf_loss = -1 * torch.mean(nn.LogSigmoid()(logits))
        else:
            w = weight.squeeze() if weight.dim() > 1 else weight
            mf_loss = -1 * torch.mean(w * nn.LogSigmoid()(logits))

        regularizer = (torch.norm(users) ** 2 + torch.norm(pos_items) ** 2 + torch.norm(neg_items) ** 2) / 2
        emb_loss = self.decay * regularizer / batch_size
        return mf_loss + emb_loss, mf_loss, emb_loss

    def causal_rating(self, u_g_embeddings, i_g_embeddings):
        """
        基于流行度和反事实校正的简单因果打分头（近似实现）
        - base      : dot product
        - pop_bias  : subtract pop_alpha * pop
        - bg        : subtract cf_beta * user·mean_item to approximate背景偏置
        """
        base = torch.matmul(u_g_embeddings, i_g_embeddings.t())  # [B, I]
        if not self.use_causal_rating:
            return base
        pop_bias = self.pop_alpha * self.item_pop  # [I]
        # background term: user * mean(item) -> [B,1]
        mean_item = i_g_embeddings.mean(0, keepdim=True)  # [1, emb]
        bg = self.cf_beta * torch.matmul(u_g_embeddings, mean_item.t())  # [B,1]
        return base - pop_bias.unsqueeze(0) - bg

    def create_bpr_loss(self, users, pos_items, neg_items, weight=None):
        """
        users,pos_items,neg_items: embeddings [B, emb]; weight: [B] (optional)
        """
        batch_size = users.shape[0]
        pos_scores = torch.sum(torch.mul(users, pos_items), axis=1)
        neg_scores = torch.sum(torch.mul(users, neg_items), axis=1)

        logits = pos_scores - neg_scores
        if weight is None:
            mf_loss = -1 * torch.mean(nn.LogSigmoid()(logits))
        else:
            # weight: [B] -> need same dtype
            w = weight
            if w.dim() == 2 and w.shape[1] == 1:
                w = w.squeeze(1)
            mf_loss = -1 * torch.mean(w * nn.LogSigmoid()(logits))

        if torch.isnan(mf_loss):
            raise ValueError("nan mf_loss")

        # cul regularizer
        regularizer = (torch.norm(users) ** 2
                       + torch.norm(pos_items) ** 2
                       + torch.norm(neg_items) ** 2) / 2
        emb_loss = self.decay * regularizer / batch_size

        return mf_loss + emb_loss, mf_loss, emb_loss

    def create_mae_loss(self, node_pair_emb, masked_edge_emb=None):
        head_embs, tail_embs = node_pair_emb[:, 0, :], node_pair_emb[:, 1, :]
        if masked_edge_emb is not None:
            pos1 = tail_embs * masked_edge_emb
        else:
            pos1 = tail_embs
        scores = -torch.log(torch.sigmoid(torch.mul(pos1, head_embs).sum(1))).mean()
        return scores


    def generate_kg_drop(self):
        user_emb = self.all_embed[:self.n_users, :]
        item_emb = self.all_embed[self.n_users:, :]
        edge_index, edge_type = _edge_sampling(
            self.edge_index, self.edge_type, self.kg_drop_test_keep_rate)
        return self.gcn(user_emb,
                        item_emb,
                        edge_index,
                        edge_type,
                        self.inter_edge,
                        self.inter_edge_w,
                        mess_dropout=False)[:2]

    def generate_global_attn_score(self):
        user_emb = self.all_embed[:self.n_users, :]
        item_emb = self.all_embed[self.n_users:, :]

        edge_attn_score = self.gcn.norm_attn_computer(
            item_emb, self.edge_index, self.edge_type)

        return edge_attn_score, self.edge_index, self.edge_type
