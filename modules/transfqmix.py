import torch
import torch.nn as nn
import torch.nn.functional as F
from .transformer import Transformer


class EntityEmbedding(nn.Module):
    """实体特征嵌入层"""

    def __init__(self, input_dim, emb_dim):
        super(EntityEmbedding, self).__init__()
        self.fc = nn.Linear(input_dim, emb_dim)

    def forward(self, entities):
        # entities: [batch_size, num_entities, input_dim]
        return self.fc(entities)  # [batch_size, num_entities, emb_dim]


class TransformerAgent(nn.Module):
    """Transformer智能体网络"""

    def __init__(self, input_dim, emb_dim, action_dim, heads=8, depth=3, ff_hidden_mult=4):
        super(TransformerAgent, self).__init__()
        self.emb_dim = emb_dim

        # 实体特征嵌入
        self.entity_embedding = EntityEmbedding(input_dim, emb_dim)
        # 可学习的初始隐藏状态
        self.initial_hidden = nn.Parameter(torch.randn(1, 1, emb_dim))
        # 自注意力Transformer
        self.transformer = Transformer(
            emb=emb_dim,
            heads=heads,
            depth=depth,
            ff_hidden_mult=ff_hidden_mult
        )

        # 输出层 - 动作值函数
        self.q_output = nn.Linear(emb_dim, action_dim)

        # 可选：用于实体相关动作的解耦输出层
        self.entity_action_output = nn.Linear(emb_dim, 1)


    def forward(self, obs_matrix, hidden_state=None):
        batch_size, num_entities, input_dim = obs_matrix.shape

        # 嵌入实体特征
        entity_embs = self.entity_embedding(obs_matrix)  # [batch_size, num_entities, emb_dim]

        # 如果hidden_state为None，则使用可学习的初始隐藏状态
        if hidden_state is None:
            hidden_state = self.initial_hidden.expand(batch_size, -1, -1)  # [batch_size, 1, emb_dim]
        else:
            hidden_state = hidden_state.unsqueeze(1)  # [batch_size, 1, emb_dim]

        # hidden_state = hidden_state.unsqueeze(1)  # [batch_size, 1, emb_dim]
        transformer_input = torch.cat([hidden_state, entity_embs], dim=1)  # [batch_size, num_entities+1, emb_dim]

        transformer_output = self.transformer(transformer_input,
                                              transformer_input)  # [batch_size, num_entities+1, emb_dim]

        new_hidden = transformer_output[:, 0, :]  # [batch_size, emb_dim]
        entity_outputs = transformer_output[:, 1:, :]  # [batch_size, num_entities, emb_dim]

        q_values = self.q_output(new_hidden)  # [batch_size, action_dim]

        entity_actions = self.entity_action_output(entity_outputs).squeeze(-1)  # [batch_size, num_entities]

        return q_values, entity_actions, new_hidden

class TransformerMixer(nn.Module):
    def __init__(self, state_input_dim, emb_dim, heads=8, depth=3, ff_hidden_mult=4):
        super(TransformerMixer, self).__init__()
        self.emb_dim = emb_dim

        self.state_embedding = EntityEmbedding(state_input_dim, emb_dim)

        self.agent_projection = nn.Linear(emb_dim, emb_dim)

        self.w_b1 = nn.Parameter(torch.zeros(1, emb_dim))
        self.w_w2 = nn.Parameter(torch.zeros(1, emb_dim))
        self.w_b2 = nn.Parameter(torch.zeros(1, emb_dim))

        # Transformer
        self.transformer = Transformer(
            emb=emb_dim,
            heads=heads,
            depth=depth,
            ff_hidden_mult=ff_hidden_mult
        )

        # 输出投影层
        self.b1_proj = nn.Linear(emb_dim, emb_dim)
        self.w2_proj = nn.Linear(emb_dim, emb_dim)
        self.b2_proj = nn.Linear(emb_dim, 1)

    def forward(self, agent_hiddens, state_matrix, prev_w_b1=None, prev_w_w2=None, prev_w_b2=None):
        batch_size, num_agents, _ = agent_hiddens.shape

        agent_embs = self.agent_projection(agent_hiddens)

        state_embs = self.state_embedding(state_matrix)

        w_b1 = prev_w_b1 if prev_w_b1 is not None else self.w_b1.expand(batch_size, -1)
        w_w2 = prev_w_w2 if prev_w_w2 is not None else self.w_w2.expand(batch_size, -1)
        w_b2 = prev_w_b2 if prev_w_b2 is not None else self.w_b2.expand(batch_size, -1)

        # 准备Transformer输入 [batch_size, num_agents + 3 + num_entities, emb_dim]
        transformer_input = torch.cat([
            agent_embs,
            w_b1.unsqueeze(1),
            w_w2.unsqueeze(1),
            w_b2.unsqueeze(1),
            state_embs
        ], dim=1)

        # 通过Transformer
        transformer_output = self.transformer(transformer_input, transformer_input)

        # 分解输出
        agent_outputs = transformer_output[:, :num_agents, :]  # [batch_size, num_agents, emb_dim]
        w_b1_out = transformer_output[:, num_agents, :]  # [batch_size, emb_dim]
        w_w2_out = transformer_output[:, num_agents + 1, :]  # [batch_size, emb_dim]
        w_b2_out = transformer_output[:, num_agents + 2, :]  # [batch_size, emb_dim]

        # W1: 使用agent_outputs构建 [batch_size, num_agents, emb_dim]
        W1 = torch.abs(agent_outputs)  # 应用绝对值保证单调性

        # b1: 从w_b1_out生成 [batch_size, 1, emb_dim]
        b1 = self.b1_proj(w_b1_out).unsqueeze(1)

        # W2: 从w_w2_out生成 [batch_size, emb_dim, 1]
        W2 = torch.abs(self.w2_proj(w_w2_out)).unsqueeze(2)

        # b2: 从w_b2_out生成 [batch_size, 1, 1]
        b2 = F.relu(self.b2_proj(w_b2_out)).unsqueeze(1)

        return W1, b1, W2, b2, w_b1_out, w_w2_out, w_b2_out


class TransfQMix(nn.Module):
    """完整的TransfQMix架构"""
    def __init__(self, num_agents, obs_input_dim, state_input_dim, action_dim, emb_dim=64):
        super(TransfQMix, self).__init__()
        self.num_agents = num_agents
        self.emb_dim = emb_dim

        # 共享参数的智能体网络
        self.agent = TransformerAgent(obs_input_dim, emb_dim, action_dim)

        # Mixer网络
        self.mixer = TransformerMixer(state_input_dim, emb_dim)

    def forward(self, obs_matrices, state_matrix, agent_hiddens=None, mixer_hiddens=None):
        """
        obs_matrices: [batch_size, num_agents, num_entities, obs_input_dim]
        state_matrix: [batch_size, num_entities, state_input_dim]
        agent_hiddens: [batch_size, num_agents, emb_dim] 或 None
        mixer_hiddens: (w_b1, w_w2, w_b2) 每个 [batch_size, emb_dim] 或 None
        """
        batch_size, num_agents, num_entities, obs_input_dim = obs_matrices.shape

        # 处理每个智能体的观察
        q_values = []
        entity_actions = []
        new_agent_hiddens = []

        for i in range(num_agents):
            agent_obs = obs_matrices[:, i, :, :]  # [batch_size, num_entities, obs_input_dim]
            agent_hidden = agent_hiddens[:, i, :] if agent_hiddens is not None else None

            q_val, ent_act, new_hidden = self.agent(agent_obs, agent_hidden)

            q_values.append(q_val)
            entity_actions.append(ent_act)
            new_agent_hiddens.append(new_hidden)

        # 堆叠结果
        q_values = torch.stack(q_values, dim=1)  # [batch_size, num_agents, action_dim]
        entity_actions = torch.stack(entity_actions, dim=1)  # [batch_size, num_agents, num_entities]
        new_agent_hiddens = torch.stack(new_agent_hiddens, dim=1)  # [batch_size, num_agents, emb_dim]

        # 合并Q值（主要动作和实体相关动作）
        # 这里需要根据具体动作空间设计合并逻辑
        # 简化示例：假设前action_dim-1个是常规动作，最后一个是实体选择动作
        combined_q_values = q_values.clone()
        # combined_q_values[:, :, -1] = combined_q_values[:, :, -1] + entity_actions.max(dim=-1)[0]

        # 通过Mixer计算Q_tot
        if mixer_hiddens is not None:
            w_b1, w_w2, w_b2 = mixer_hiddens
        else:
            w_b1, w_w2, w_b2 = None, None, None

        W1, b1, W2, b2, new_w_b1, new_w_w2, new_w_b2 = self.mixer(
            new_agent_hiddens, state_matrix, w_b1, w_w2, w_b2
        )

        # 计算Q_tot: (Q_A * W1 + b1) * W2 + b2
        # Q_A: [batch_size, num_agents] - 这里需要选择实际执行的动作的Q值
        # 这里简化处理，使用最大Q值
        selected_q = combined_q_values.max(dim=-1)[0]  # [batch_size, num_agents]
        # print(selected_q)
        # 混合计算
        hidden_q = torch.bmm(selected_q.unsqueeze(1), W1) + b1  # [batch_size, 1, emb_dim]
        q_tot = torch.bmm(hidden_q, W2) + b2  # [batch_size, 1, 1]
        q_tot = q_tot.squeeze(-1).squeeze(-1)  # [batch_size]

        return {
            'q_tot': q_tot,
            'q_values': combined_q_values,
            'agent_hiddens': new_agent_hiddens,
            'mixer_hiddens': (new_w_b1, new_w_w2, new_w_b2),
            'mixer_weights': (W1, b1, W2, b2, new_w_b1, new_w_w2, new_w_b2)
        }


class QMixer(nn.Module):
    def __init__(self, n_agents, state_dim, embed_dim, abs_):
        super(QMixer, self).__init__()

        self.args = args
        self.n_agents = args.n_agents
        self.state_dim = int(np.prod(args.state_shape))

        self.embed_dim = args.mixing_embed_dim
        self.abs = getattr(self.args, 'abs', True)

        # if getattr(args, "hypernet_layers", 1) == 1:
        self.hyper_w_1 = nn.Linear(self.state_dim, self.embed_dim * self.n_agents)
        self.hyper_w_final = nn.Linear(self.state_dim, self.embed_dim)
        # elif getattr(args, "hypernet_layers", 1) == 2:
        #     hypernet_embed = self.args.hypernet_embed
        #     self.hyper_w_1 = nn.Sequential(nn.Linear(self.state_dim, hypernet_embed),
        #                                    nn.ReLU(inplace=True),
        #                                    nn.Linear(hypernet_embed, self.embed_dim * self.n_agents))
        #     self.hyper_w_final = nn.Sequential(nn.Linear(self.state_dim, hypernet_embed),
        #                                        nn.ReLU(inplace=True),
        #                                        nn.Linear(hypernet_embed, self.embed_dim))
        # elif getattr(args, "hypernet_layers", 1) > 2:
        #     raise Exception("Sorry >2 hypernet layers is not implemented!")
        # else:
        #     raise Exception("Error setting number of hypernet layers.")

        # State dependent bias for hidden layer
        self.hyper_b_1 = nn.Linear(self.state_dim, self.embed_dim)

        # V(s) instead of a bias for the last layers
        self.V = nn.Sequential(nn.Linear(self.state_dim, self.embed_dim),
                               nn.ReLU(inplace=True),
                               nn.Linear(self.embed_dim, 1))

    def forward(self, agent_qs, states):
        bs = agent_qs.size(0)
        states = states.reshape(-1, self.state_dim)
        agent_qs = agent_qs.reshape(-1, 1, self.n_agents)
        # First layer
        w1 = self.hyper_w_1(states).abs() if self.abs else self.hyper_w_1(states)
        b1 = self.hyper_b_1(states)
        w1 = w1.view(-1, self.n_agents, self.embed_dim)
        b1 = b1.view(-1, 1, self.embed_dim)
        hidden = F.elu(torch.bmm(agent_qs, w1) + b1)

        # Second layer
        w_final = self.hyper_w_final(states).abs() if self.abs else self.hyper_w_final(states)
        w_final = w_final.view(-1, self.embed_dim, 1)
        # State-dependent bias
        v = self.V(states).view(-1, 1, 1)
        # Compute final output
        y = torch.bmm(hidden, w_final) + v
        # Reshape and return
        q_tot = y.view(bs, -1, 1)

        return q_tot

    def k(self, states):
        bs = states.size(0)
        w1 = torch.abs(self.hyper_w_1(states))
        w_final = torch.abs(self.hyper_w_final(states))
        w1 = w1.view(-1, self.n_agents, self.embed_dim)
        w_final = w_final.view(-1, self.embed_dim, 1)
        k = torch.bmm(w1, w_final).view(bs, -1, self.n_agents)
        k = k / torch.sum(k, dim=2, keepdim=True)
        return k

    def b(self, states):
        bs = states.size(0)
        w_final = torch.abs(self.hyper_w_final(states))
        w_final = w_final.view(-1, self.embed_dim, 1)
        b1 = self.hyper_b_1(states)
        b1 = b1.view(-1, 1, self.embed_dim)
        v = self.V(states).view(-1, 1, 1)
        b = torch.bmm(b1, w_final) + v
        return b
