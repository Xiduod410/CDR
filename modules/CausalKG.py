import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_mean
import numpy as np
from logging import getLogger


from .AttnHGCN import AttnHGCN
from .contrast import Contrast


def _adaptive_kg_drop_cl(edge_index, edge_type, edge_attn_score, keep_rate):
    num_edges_to_drop = int((1 - keep_rate) * edge_attn_score.shape[0])
    if num_edges_to_drop <= 0:
        return edge_index, edge_type
    _, least_attn_edge_id = torch.topk(-edge_attn_score, k=num_edges_to_drop, sorted=False)
    cl_kg_mask = torch.ones_like(edge_attn_score, dtype=torch.bool)
    cl_kg_mask[least_attn_edge_id] = False
    return edge_index[:, cl_kg_mask], edge_type[cl_kg_mask]


def _adaptive_ui_drop_cl(item_attn_mean, inter_edge, inter_edge_w, keep_rate=0.7):
    # 这是一个简化的随机采样，因为完整实现依赖于一些外部变量
    num_edges_to_keep = int(keep_rate * inter_edge.size(1))
    if num_edges_to_keep <= 0:
        return inter_edge[:, :0], inter_edge_w[:0]
    indices = torch.randperm(inter_edge.size(1))[:num_edges_to_keep]
    return inter_edge[:, indices], inter_edge_w[indices]


class CausalKG(nn.Module):
    def __init__(self, data_config, args_config, graph, adj_mat):
        super(CausalKG, self).__init__()
        self.logger = getLogger()
        # --- 1. 沿用CIDR的完整初始化流程 ---
        self.n_users = data_config['n_users']
        self.n_items = data_config['n_items']
        self.n_relations = data_config['n_relations']
        self.n_entities = data_config['n_entities']
        print(f"--- CausalKG Model Initialized with ---")
        print(f"n_entities: {self.n_entities}")
        print("-" * 20)
        self.n_nodes = data_config['n_nodes']
        self.device = torch.device(f"cuda:{args_config.gpu_id}" if args_config.cuda else "cpu")

        self.embedding_dim = args_config.dim
        self.l2_reg_lambda = args_config.l2
        self.context_hops = args_config.context_hops
        self.node_dropout_rate = args_config.node_dropout_rate
        self.mess_dropout_rate = args_config.mess_dropout_rate

        self.all_embed = nn.Parameter(torch.empty(self.n_nodes, self.embedding_dim))
        nn.init.xavier_uniform_(self.all_embed)

        # --- 2. 定义因果和Baseline CL模块 ---
        # 2.1 因果解耦组件
        self.confounder_prototype = nn.Parameter(torch.randn(self.embedding_dim))
        self.gating_network = nn.Sequential(
            nn.Linear(self.embedding_dim * 2, self.embedding_dim),
            nn.ReLU(),
            nn.Linear(self.embedding_dim, 1),
            nn.Sigmoid()
        )

        # 2.2 Baseline CL 组件 (来自 KGRec/CIDR)
        self.cl_coef = args_config.cl_coef
        self.cl_drop = args_config.cl_drop_ratio
        self.contrast_fn = Contrast(self.embedding_dim, tau=args_config.cl_tau)

        # 2.3 因果数据增强组件
        self.recon_coef = args_config.recon_coef

        # --- 3. GNN和图结构处理 ---
        self.gcn = AttnHGCN(
            channel=self.embedding_dim,
            n_hops=self.context_hops,
            n_users=self.n_users,
            n_relations=self.n_relations,
            node_dropout_rate=self.node_dropout_rate,
            mess_dropout_rate=self.mess_dropout_rate
        )
        self.inter_edge, self.inter_edge_w = self._convert_sp_mat_to_tensor(adj_mat)
        self.edge_index, self.edge_type = self._get_edges(graph)

        self.register_buffer('purified_edge_index', self.edge_index.clone())
        self.register_buffer('purified_edge_type', self.edge_type.clone())

    def _convert_sp_mat_to_tensor(self, X):
        coo = X.tocoo()
        i = torch.LongTensor([coo.row, coo.col])
        v = torch.from_numpy(coo.data).float()
        return i.to(self.device), v.to(self.device)

    def _get_edges(self, graph):
        graph_tensor = torch.tensor(list(graph.edges))
        index = graph_tensor[:, :-1]
        type = graph_tensor[:, -1]
        return index.t().long().to(self.device), type.long().to(self.device)

    def _get_deconfounded_representation(self, original_emb):
        if original_emb.nelement() == 0: return original_emb
        proj_on_proto = (torch.sum(original_emb * self.confounder_prototype, dim=1, keepdim=True) /
                         torch.sum(self.confounder_prototype ** 2)) * self.confounder_prototype
        return original_emb - proj_on_proto

    def _causal_effect_decoupling(self, users_idx, pos_items_idx, neg_items_idx, entity_gcn_emb, user_gcn_emb):
        u_e = user_gcn_emb[users_idx]
        pos_i_e_biased = entity_gcn_emb[pos_items_idx]
        neg_i_e_biased = entity_gcn_emb[neg_items_idx]

        score_corr_pos = torch.sum(u_e * pos_i_e_biased, dim=1)
        score_corr_neg = torch.sum(u_e * neg_i_e_biased, dim=1)

        pos_i_e_deconfounded = self._get_deconfounded_representation(pos_i_e_biased)
        neg_i_e_deconfounded = self._get_deconfounded_representation(neg_i_e_biased)
        score_causal_pos = torch.sum(u_e * pos_i_e_deconfounded, dim=1)
        score_causal_neg = torch.sum(u_e * neg_i_e_deconfounded, dim=1)

        g = self.gating_network(torch.cat([u_e, pos_i_e_biased], dim=1)).squeeze(-1)

        final_score_pos = g * score_causal_pos + (1 - g) * score_corr_pos
        final_score_neg = g * score_causal_neg + (1 - g) * score_corr_neg

        return final_score_pos, final_score_neg

    def forward(self, batch):
        users_idx = batch['users']
        pos_items_idx = batch['pos_items']
        neg_items_idx = batch['neg_items']

        user_emb = self.all_embed[:self.n_users, :]
        item_emb = self.all_embed[self.n_users:, :]

        # --- 步骤2: 重建损失 (强制康复) ---
        robust_entity_emb, robust_user_emb = self.gcn(user_emb, item_emb, self.purified_edge_index,
                                                      self.purified_edge_type, self.inter_edge, self.inter_edge_w,
                                                      mess_dropout=False)
        entity_gcn_emb, user_gcn_emb = self.gcn(user_emb, item_emb, self.edge_index, self.edge_type, self.inter_edge,
                                                self.inter_edge_w)

        involved_entities = torch.unique(torch.cat([pos_items_idx, neg_items_idx]))
        reconstruction_loss = F.mse_loss(
            entity_gcn_emb[involved_entities],
            robust_entity_emb[involved_entities].detach()
        )

        # --- 步骤1: 推荐损失 ---
        final_score_pos, final_score_neg = self._causal_effect_decoupling(users_idx, pos_items_idx, neg_items_idx,
                                                                          entity_gcn_emb, user_gcn_emb)
        rec_loss = -torch.log(torch.sigmoid(final_score_pos - final_score_neg)).mean()

        l2_loss = self.l2_reg_lambda * (
                user_gcn_emb[users_idx].norm(2).pow(2) +
                entity_gcn_emb[pos_items_idx].norm(2).pow(2) +
                entity_gcn_emb[neg_items_idx].norm(2).pow(2)
        )
        rec_loss += l2_loss

        # --- 步骤3: Baseline对比学习损失 (高效版) ---
        # 1. 计算注意力分数（来自你的CIDR forward）
        edge_attn_score, _ = self.gcn.norm_attn_computer(item_emb, self.edge_index, self.edge_type, return_logits=True)

        item_attn_mean_1 = scatter_mean(edge_attn_score, self.edge_index[0], dim=0, dim_size=self.n_entities)
        item_attn_mean_2 = scatter_mean(edge_attn_score, self.edge_index[1], dim=0, dim_size=self.n_entities)
        item_attn_mean_1[item_attn_mean_1 == 0.] = 1.
        item_attn_mean_2[item_attn_mean_2 == 0.] = 1.
        item_attn_mean = (0.5 * item_attn_mean_1 + 0.5 * item_attn_mean_2)[:self.n_items]

        # 2. 生成两个数据增强视图
        cl_kg_edge, cl_kg_type = _adaptive_kg_drop_cl(self.edge_index, self.edge_type, edge_attn_score,
                                                      keep_rate=1 - self.cl_drop)
        cl_ui_edge, cl_ui_w = _adaptive_ui_drop_cl(item_attn_mean, self.inter_edge, self.inter_edge_w, 1 - self.cl_drop)

        # 3. 在两个视图上分别进行GNN传播，得到物品的两种表示
        # 注意: GNN需要有forward_ui和forward_kg方法，就像你的CIDR里一样
        item_agg_ui = self.gcn.forward_ui(user_emb, item_emb[:self.n_items], cl_ui_edge, cl_ui_w)
        item_agg_kg = self.gcn.forward_kg(item_emb, cl_kg_edge, cl_kg_type)[:self.n_items]

        # 4. 计算对比损失
        contrastive_loss = self.contrast_fn(item_agg_ui, item_agg_kg)

        # --- 汇总损失并返回 ---
        total_loss = rec_loss + self.recon_coef * reconstruction_loss + self.cl_coef * contrastive_loss

        loss_dict = {
            "rec_loss": rec_loss.item(),
            "recon_loss": reconstruction_loss.item(),
            "cl_loss": contrastive_loss.item(),
        }
        return total_loss, loss_dict

    @torch.no_grad()
    def update_purified_graph(self, top_k):
        """第2步: 执行因果手术，更新净化图"""
        print("Performing causal surgery to update the purified graph...")
        # 注意：这里我们使用all_embed的初始状态，而不是GCN后的状态，以简化
        entity_emb_nogcn = self.all_embed[self.n_users:, :]

        head_emb_biased = entity_emb_nogcn[self.edge_index[0]]
        tail_emb_biased = entity_emb_nogcn[self.edge_index[1]]

        edge_score_corr = torch.sum(head_emb_biased * tail_emb_biased, dim=1)

        head_emb_deconfounded = self._get_deconfounded_representation(head_emb_biased)
        tail_emb_deconfounded = self._get_deconfounded_representation(tail_emb_biased)
        edge_score_causal = torch.sum(head_emb_deconfounded * tail_emb_deconfounded, dim=1)

        spurious_score = F.relu(edge_score_corr - edge_score_causal)

        num_edges_to_mask = min(top_k, len(spurious_score))
        if num_edges_to_mask <= 0:
            self.purified_edge_index = self.edge_index.clone()
            self.purified_edge_type = self.edge_type.clone()
            return

        _, top_k_indices = torch.topk(spurious_score, k=num_edges_to_mask)
        mask = torch.ones(self.edge_index.size(1), dtype=torch.bool, device=self.device)
        mask[top_k_indices] = False

        self.purified_edge_index = self.edge_index[:, mask]
        self.purified_edge_type = self.edge_type[mask]
        print(
            f"Surgery complete. Original: {self.edge_index.size(1)} edges -> Purified: {self.purified_edge_index.size(1)} edges.")

    def generate(self):
        """用于评估"""
        user_emb = self.all_embed[:self.n_users, :]
        item_emb = self.all_embed[self.n_users:, :]
        entity_gcn_emb, user_gcn_emb = self.gcn(user_emb, item_emb, self.edge_index, self.edge_type, self.inter_edge,
                                                self.inter_edge_w, mess_dropout=False)
        return user_gcn_emb, entity_gcn_emb

    def rating(self, user_gcn_emb, item_gcn_emb):
        """用于评估"""
        return torch.matmul(user_gcn_emb, item_gcn_emb.t())
    def print_shapes(self):
        self.logger.info("########## Ablation ##########")
        #self.logger.info("ablation: {}".format(self.ablation))
        self.logger.info("########## Model HPs ##########")
        self.logger.info("tau: {}".format(self.contrast_fn.tau))
        self.logger.info("cL_drop: {}".format(self.cl_drop))
        self.logger.info("cl_coef: {}".format(self.cl_coef))
        self.logger.info("mae_coef: {}".format(self.mae_coef))
        self.logger.info("mae_msize: {}".format(self.mae_msize))
        self.logger.info("########## Model Parameters ##########")
        self.logger.info("context_hops: %d", self.context_hops)
        self.logger.info("node_dropout: %d", self.node_dropout)
        self.logger.info("node_dropout_rate: %.1f", self.node_dropout_rate)
        self.logger.info("mess_dropout: %d", self.mess_dropout)
        self.logger.info("mess_dropout_rate: %.1f", self.mess_dropout_rate)
        self.logger.info('all_embed: {}'.format(self.all_embed.shape))
        self.logger.info('interact_mat: {}'.format(self.inter_edge.shape))
        self.logger.info('edge_index: {}'.format(self.edge_index.shape))
        self.logger.info('edge_type: {}'.format(self.edge_type.shape))