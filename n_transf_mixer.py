import torch as th
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
# from utils.th_utils import orthogonal_init_
from torch.nn import LayerNorm

from modules.transformer import Transformer
from config.config import *


def init(module, weight_init, bias_init, gain=1):
    weight_init(module.weight.data, gain=gain)
    if module.bias is not None:
        bias_init(module.bias.data)
    return module


def orthogonal_init_(m, gain=1):
    if isinstance(m, nn.Linear):
        init(m, nn.init.orthogonal_,
             lambda x: nn.init.constant_(x, 0), gain=gain)


import torch as th
import torch.nn as nn
import torch.nn.functional as F


class TransformerMixer(nn.Module):
    def __init__(self, abs=True):
        super(TransformerMixer, self).__init__()

        self.n_agents = n_agents
        self.n_entities = global_n_entities  # 18
        self.feat_dim = scheme['obs']['vshape'] + 4 # 13
        self.emb_dim = mixer_emb  # 64

        # # === RNN相关参数 ===
        # # 前14个实体：1维实时存储量 + 6维历史输入 + 6维历史输出 = 13维
        # self.n_temporal_entities = 14  # 有时序特征的实体数
        # self.history_len = 6  # 历史序列长度
        #
        # # 输入序列GRU：处理6维历史输入量
        # self.input_gru = nn.GRU(
        #     input_size=1,  # 每个时间步1维（输入量）
        #     hidden_size=4,  # 输出embedding维度
        #     num_layers=1,
        #     batch_first=True
        # )
        #
        # # 输出序列GRU：处理6维历史输出量
        # self.output_gru = nn.GRU(
        #     input_size=1,  # 每个时间步1维（输出量）
        #     hidden_size=4,  # 输出embedding维度
        #     num_layers=1,
        #     batch_first=True
        # )
        #
        # # 融合层：将实时存储量(1) + 输入GRU输出(32) + 输出GRU输出(32) = 65 → 64
        # self.temporal_fusion = nn.Sequential(
        #     nn.Linear(1 + 4 + 4, self.emb_dim),
        #     nn.ReLU()
        # )
        #
        # # 后4个实体的embedding生成（全连接层）
        # # 实际特征只有2维，但输入是13维（后11维为0）
        # self.static_encoder = nn.Sequential(
        #     nn.Linear(self.feat_dim, self.emb_dim),
        #     nn.ReLU()
        # )

        # 原有的embedder（现在只用于后4个实体，或者可以移除）
        # 保留用于兼容性，但实际不使用
        self.feat_embedding = nn.Linear(
            self.feat_dim,
            self.emb_dim
        )

        # transformer block
        self.transformer = Transformer(
            mixer_emb,
            heads,
            depth,
            ff_hidden_mult,
            dropout,policy=False
        )

        self.qmix_pos_func = "abs"
        self.custom_space = True

        # The hypernet weights are given by the embeddings of the transformer
        self.hyper_b2 = nn.Linear(self.emb_dim, 1)

    def init_hidden(self):
        return th.zeros(1, self.n_agents, self.emb_dim).to(device)

    def forward(self, qvals, hidden_states, hyper_weights, states, obs, return_attention=False, return_weights=False):
        # reshape
        b, _, _ = qvals.size()

        # (batch_size, state_entities, n_tokens)
        if self.custom_space:
            inputs = states.reshape(b, self.n_entities, self.feat_dim)
        else:
            inputs = obs.reshape(b, self.n_agents * self.n_entities, self.feat_dim)

        # compute the embeddings
        embs = self.feat_embedding(inputs)

        # the keys and embeddings are the input embeddings plus the hidden embeddings
        x = th.cat((embs, hidden_states, hyper_weights), 1)

        # transformer embeddings
        if return_attention:
            embs, attention_weights = self.transformer.forward(x, x, return_attention=True)
        else:
            embs = self.transformer.forward(x, x)

        # First weight matrix (batch_size, n_agents, emb) -> the hidden layers of the agents
        w1 = embs[:, -3 - self.n_agents:-3, :]
        # First bias matrix (batch_size, 1, emb) -> the first hyper_weight
        b1 = embs[:, -3, :].view(-1, 1, self.emb_dim)

        # Second weight matrix (batch_size, emb, 1) -> second hyper_weight
        w2 = embs[:, -2, :].view(-1, self.emb_dim, 1)
        # Second bias (scalar) (batch_size, 1, 1) -> third hyper_weight @ hyper_b2
        b2 = F.relu(self.hyper_b2(embs[:, -1, :])).view(-1, 1, 1)

        w1 = self.pos_func(w1)
        w2 = self.pos_func(w2)

        # Forward
        hidden = F.elu(th.matmul(qvals, w1) + b1)  # (b, 1, emb)
        y = th.matmul(hidden, w2) + b2  # (b, 1, 1)

        if return_weights and return_attention:
            weight_info = {
                'w1': w1.detach(),
                'w2': w2.detach(),
                'b1': b1.detach(),
                'b2': b2.detach(),
                'hyper_weights': hyper_weights.detach()
            }
            return y, embs[:, -3:, :], weight_info, attention_weights
        elif return_weights:
            weight_info = {
                'w1': w1.detach(),
                'w2': w2.detach(),
                'b1': b1.detach(),
                'b2': b2.detach(),
                'hyper_weights': hyper_weights.detach()
            }
            return y, embs[:, -3:, :], weight_info
        elif return_attention:
            return y, embs[:, -3:, :], attention_weights
        else:
            return y, embs[:, -3:, :]

    def pos_func(self, x):
        if self.qmix_pos_func == "softplus":
            return th.nn.Softplus(beta=self.args.qmix_pos_func_beta)(x)
        elif self.qmix_pos_func == "quadratic":
            return 0.5 * x ** 2
        elif self.qmix_pos_func == "abs":
            return th.abs(x)
        else:
            return x