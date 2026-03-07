from numpy.linalg import LinAlgError
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch as th
from Factory.config import Config
from modules.transformer import Transformer
from config.config import *


class TransformerAgent(nn.Module):
    def __init__(self, factor=True):
        super(TransformerAgent, self).__init__()
        self.device = device
        self.n_agents = n_agents  # 8
        self.n_entities = n_entities  # 7 (最大实体数，含padding)
        self.n_actions = n_actions
        self.feat_dim = scheme['obs']['vshape']  # 13
        self.emb_dim = emb  # 64
        self.heads = heads
        self.depth = depth
        self.ff_hidden_mult = ff_hidden_mult
        self.dropout = dropout
        self.scale_factor = torch.sqrt(8 / torch.tensor([4, 8, 8, 8, 5, 8, 4, 4])).to(self.device)
        # # === RNN相关参数 ===
        # self.history_len = 6  # 历史输入/输出的序列长度
        # self.gru_hidden = 4  # GRU隐藏层维度
        #
        # # 输入序列GRU：处理6维历史输入量
        # self.input_gru = nn.GRU(
        #     input_size=1,
        #     hidden_size=self.gru_hidden,
        #     num_layers=1,
        #     batch_first=True
        # )
        #
        # # 输出序列GRU：处理6维历史输出量
        # self.output_gru = nn.GRU(
        #     input_size=1,
        #     hidden_size=self.gru_hidden,
        #     num_layers=1,
        #     batch_first=True
        # )
        #
        # # 融合层：实时存储量(1) + 输入GRU输出(32) + 输出GRU输出(32) = 65 → 64
        # self.temporal_fusion = nn.Sequential(
        #     nn.Linear(1 + self.gru_hidden + self.gru_hidden, self.emb_dim),
        #     nn.ReLU()
        # )
        #
        # # 货车（lorry）的全连接编码器：静态特征
        # self.lorry_encoder = nn.Sequential(
        #     nn.Linear(self.feat_dim, self.emb_dim),
        #     nn.ReLU()
        # )

        # 原有的embedder（用于兼容性，实际不使用）
        self.feat_embedding = nn.Linear(
            self.feat_dim,
            self.emb_dim
        )

        # transformer block
        self.transformer = Transformer(
            self.emb_dim,
            self.heads,
            self.depth,
            self.ff_hidden_mult,
            self.dropout,
            factor=factor
        )

        self.q_basic = nn.Linear(self.emb_dim, self.n_actions)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain('relu'))
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def init_params(self):
        for param in self.parameters():
            if param.requires_grad and isinstance(param, th.Tensor):
                nn.init.xavier_uniform_(param)

    def forward(self, inputs, hidden_state, return_attention=False):

        # prepare the inputs
        if inputs.dim() == 3:
            # b, a, _ = inputs.size()
            b = 1
            a = inputs.size()[0]
        else:
            b, a, _, _ = inputs.size()
        inputs = inputs.reshape(-1, self.n_entities, self.feat_dim)
        hidden_state = hidden_state.view(-1, 1, self.emb_dim)

        # project the embeddings
        embs = self.feat_embedding(inputs)

        # the transformer queries and keys are the input embeddings plus the hidden state
        x = th.cat((hidden_state, embs), 1)
        # x = x.reshape(-1,8,8,64)
        # for i in range(8):
        #     x[:, i, Config.OBSERVED_ENTITY_NUMBER[i]+1:] = 0
        # x = x.reshape(-1, 8, emb)
        # x = x.reshape(-1,8,8,64).transpose(1, 3)
        # x = x * self.scale_factor
        # x = x.transpose(1, 3).reshape(-1,8,64)
        # get transformer embeddings
        if return_attention:
            embs, attention_weights = self.transformer.forward(x, x, return_attention=True)
        else:
            embs = self.transformer.forward(x, x)
        # extract the current hidden state
        h = embs[:, 0:1, :]

        # get the q values
        q = self.q_basic(h)

        if return_attention:
            return q.view(b, a, -1), h.view(b, a, -1), attention_weights
        else:
            return q.view(b, a, -1), h.view(b, a, -1)

class FCN(TransformerAgent):
    def __init__(self,factor=True):
        super(FCN, self).__init__()
        self.hidden_dim = emb * heads
        self.backend = nn.Sequential(
            nn.Linear(self.n_entities*self.feat_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim,self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.n_actions)
        )
    def forward(self, inputs, return_attention=False):
        if inputs.dim() == 3:
            # b, a, _ = inputs.size()
            b = 1
            a = inputs.size()[0]
        else:
            b, a, _, _ = inputs.size()
        inputs = inputs.reshape(-1, self.n_entities, self.feat_dim)
        inputs = inputs.reshape(-1, self.n_entities*self.feat_dim)
        out = self.backend(inputs)
        return out.view(b, a, -1)