import torch.nn as nn
import torch.nn.functional as F
import torch
OBSERVED_ENTITY_NUMBER = {
        0:3,
        1:7,
        2:7,
        3:7,
        4:4,
        5:7,
        6:3,
        7:3,
    }
def mask_(matrices, maskval=0.0, mask_diagonal=True):

    b, h, w = matrices.size()
    indices = torch.triu_indices(h, w, offset=0 if mask_diagonal else 1)
    matrices[:, indices[0], indices[1]] = maskval

class MultiHeadAttention(nn.Module):
    def __init__(self, emb, heads=8, mask=False):

        super().__init__()

        self.emb = emb
        self.heads = heads
        self.mask = mask

        self.tokeys = nn.Linear(emb, emb * heads, bias=False)
        self.toqueries = nn.Linear(emb, emb * heads, bias=False)
        self.tovalues = nn.Linear(emb, emb * heads, bias=False)

        self.unifyheads = nn.Linear(heads * emb, emb)

    def forward(self, q, k, mask, return_attention=False):
        h = self.heads
        # query shape
        b_q, t_q, e_q = q.size()
        # key shape
        b, t_k, e = k.size()

        # check that key and values have the same batch and embedding dim
        assert b == b_q and e == e_q

        # get keys, queries, values
        keys = self.tokeys(k).view(b, t_k, h, e)
        values = self.tovalues(k).view(b, t_k, h, e)
        queries = self.toqueries(q).view(b, t_q, h, e)

        # fold heads into the batch dimension
        keys = keys.transpose(1, 2).contiguous().view(b * h, t_k, e)
        values = values.transpose(1, 2).contiguous().view(b * h, t_k, e)
        queries = queries.transpose(1, 2).contiguous().view(b * h, t_q, e)

        # Instead of dividing the dot products by sqrt(e), we scale the keys and values.
        queries = queries / (e ** (1 / 2))
        keys = keys / (e ** (1 / 2))

        # - get dot product of queries and keys
        dot = torch.bmm(queries, keys.transpose(1, 2))
        assert dot.size() == (b * h, t_q, t_k) # (32,8,8)  dot.view(-1,8,4,8,8)
        if self.mask:  # mask out the upper half of the dot matrix, excluding the diagonal
            mask_(dot, maskval=float('-inf'), mask_diagonal=False)

        if mask is not None:
            dot = dot.masked_fill(mask == 0, -1e9)
        # print(dot[0,0])

        # dot as row-wise self-attention probabilities
        dot = F.softmax(dot, dim=2)
        # dot[:,:,OBSERVED_ENTITY_NUMBER[idx]:] = 0
        # sum_dot = dot.sum(dim=-1, keepdim=True)
        # dot = dot / (sum_dot + 1e-8)  # 加epsilon防止除0
        # 保存注意力权重（如果需要的话）
        attention_weights = dot.clone() if return_attention else None
        # apply the self attention to the values
        out = torch.bmm(dot, values).view(b, h, t_q, e)

        # swap h, t back, unify heads
        out = out.transpose(1, 2).contiguous().view(b, t_q, h * e)

        if return_attention:
            # 重塑注意力权重为 (batch, heads, t_q, t_k)
            attention_weights = attention_weights.view(b, h, t_q, t_k)
            return self.unifyheads(out), attention_weights
        else:
            return self.unifyheads(out)

class MultiHeadAttentionPolicy(MultiHeadAttention):
    def __init__(self, emb, heads=8, mask=False):
        super(MultiHeadAttentionPolicy, self).__init__(emb, heads, mask)
        # nn.init.xavier_normal_(self.tokeys.weight,)
        #nn.init.normal_(self.tokeys.weight, mean=0, std=1)

    # def forward(self, q, k, mask, return_attention=False):
    #     h = self.heads
    #     # query shape
    #     b_q, t_q, e_q = q.size()
    #     # key shape
    #     b, t_k, e = k.size()
    #
    #     # check that key and values have the same batch and embedding dim
    #     assert b == b_q and e == e_q
    #
    #     # get keys, queries, values
    #     keys = self.tokeys(k).view(b, t_k, h, e)
    #     values = self.tovalues(k).view(b, t_k, h, e)
    #     queries = self.toqueries(q).view(b, t_q, h, e)
    #
    #     # fold heads into the batch dimension
    #     keys = keys.transpose(1, 2).contiguous().view(b * h, t_k, e)
    #     values = values.transpose(1, 2).contiguous().view(b * h, t_k, e)
    #     queries = queries.transpose(1, 2).contiguous().view(b * h, t_q, e)
    #
    #     # Instead of dividing the dot products by sqrt(e), we scale the keys and values.
    #     queries = queries / (e ** (1 / 2))
    #     keys = keys / (e ** (1 / 2))
    #
    #     # - get dot product of queries and keys
    #     dot = torch.bmm(queries, keys.transpose(1, 2))
    #     assert dot.size() == (b * h, t_q, t_k)  # (32,8,8)  dot.view(-1,8,4,8,8)
    #     if self.mask:  # mask out the upper half of the dot matrix, excluding the diagonal
    #         mask_(dot, maskval=float('-inf'), mask_diagonal=False)
    #
    #     if mask is not None:
    #         dot = dot.masked_fill(mask == 0, -1e9)
    #     # print(dot[0,0])
    #
    #     # dot as row-wise self-attention probabilities
    #     dot = F.softmax(dot, dim=2)
    #     # dot[:,:,OBSERVED_ENTITY_NUMBER[idx]:] = 0
    #     # sum_dot = dot.sum(dim=-1, keepdim=True)
    #     # dot = dot / (sum_dot + 1e-8)  # 加epsilon防止除0
    #     dot = dot.view(-1, 8, self.heads, 8, 8)
    #     mask_ = torch.ones_like(dot)
    #     for i in range(mask_.shape[1]):
    #         mask_[:, i, :, OBSERVED_ENTITY_NUMBER[i] + 1:, :] = 0
    #         mask_[:, i, :, :, OBSERVED_ENTITY_NUMBER[i] + 1:] = 0
    #     dot = dot * mask_
    #     for i in range(dot.shape[1]):
    #         # dot[:, i, :, OBSERVED_ENTITY_NUMBER[i]+1:, :] *= 0
    #         # dot[:, i, :, :, OBSERVED_ENTITY_NUMBER[i]+1:] *= 0
    #         sum_dot = dot[:,i,:].sum(dim=-1, keepdim=True)
    #         dot[:,i,:] /= (sum_dot + 1e-8)
    #     dot = dot.view(-1,8,8)
    #     # 保存注意力权重（如果需要的话）
    #     attention_weights = dot.clone() if return_attention else None
    #     # apply the self attention to the values
    #     out = torch.bmm(dot, values).view(b, h, t_q, e)
    #
    #     # swap h, t back, unify heads
    #     out = out.transpose(1, 2).contiguous().view(b, t_q, h * e)
    #
    #     if return_attention:
    #         # 重塑注意力权重为 (batch, heads, t_q, t_k)
    #         attention_weights = attention_weights.view(b, h, t_q, t_k)
    #         return self.unifyheads(out), attention_weights
    #     else:
    #         return self.unifyheads(out)


class TransformerBlock(nn.Module):
    def __init__(
            self,
            emb,
            heads,
            mask,
            ff_hidden_mult=4,
            dropout=0.0,
            factor=False,
            policy=True,
            use_gating=True,  # 新增：是否使用gating机制
            gate_init_bias=0.0,  # 新增：gate初始化偏置，0=中性，负值=倾向于关闭，正值=倾向于打开
    ):
        super().__init__()
        self.use_gating = use_gating

        if policy:
            self.attention = MultiHeadAttentionPolicy(emb, heads=heads, mask=mask)
        else:
            self.attention = MultiHeadAttention(emb, heads=heads, mask=mask)
        self.mask = mask

        self.norm1 = nn.LayerNorm(emb)
        self.norm2 = nn.LayerNorm(emb)

        self.ff = nn.Sequential(
            nn.Linear(emb, ff_hidden_mult * emb),
            nn.ReLU(),
            nn.Linear(ff_hidden_mult * emb, emb)
        )

        self.do = nn.Dropout(dropout)

        # 残差缩放因子
        if factor:
            self.alpha_attn = 1
            self.alpha_ff = 1
        else:
            self.alpha_attn = 1
            self.alpha_ff = 1

    def forward(self, q_k_mask, return_attention=False):
        q, k, mask = q_k_mask
        n_agent = 8
        embs = 64
        seq = 8
        if return_attention:
            attended, attention_weights = self.attention(q, k, mask, return_attention=True)
        else:
            attended = self.attention(q, k, mask)
        x = self.norm1(self.alpha_attn * attended + q)
        x = self.do(x)

        fedforward = self.ff(x)

        x = self.norm2(self.alpha_ff * fedforward + x)

        x = self.do(x)

        if return_attention:
            return x, k, mask, attention_weights
        else:
            return x, k, mask
        


class Transformer(nn.Module):
    def __init__(
        self,
        emb,
        heads,
        depth,
        ff_hidden_mult=4,
        dropout=0.0,
        factor=False,
        policy=True
    ):
        super().__init__()
        # transformer blocks
        tblocks = []
        for _ in range(depth):
            tblocks.append(
                TransformerBlock(
                    emb=emb,
                    heads=heads,
                    mask=False,
                    ff_hidden_mult=ff_hidden_mult,
                    dropout=dropout,
                    factor=factor,policy=policy
            ))

        self.tblocks = nn.Sequential(*tblocks)

    def forward(self, q, k, agent_idx=0, mask=None, return_attention=False):
        attentions = []

        for tblock in self.tblocks:
            if return_attention:
                q, k, mask, attn = tblock((q, k, mask), return_attention=True)
                attentions.append(attn)
            else:
                q, k, mask = tblock((q, k, mask), agent_idx)
        if return_attention:
            # 堆叠所有层的注意力权重: (layers, batch, heads, seq_len, seq_len)
            attentions = torch.stack(attentions, dim=0)
            return q, attentions
        else:
            return q