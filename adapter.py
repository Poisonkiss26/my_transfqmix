import torch
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import random
from collections import deque
import matplotlib.pyplot as plt
from jupyter_client.adapter import Adapter
from config.config import *
from modules.transfqmix import TransfQMix
from Factory.config import Config
from Factory.environment.multi_factory_env import MultiFactoryEnv


class MultiFactoryAdapter:
    def __init__(self, env, reward_detail=False):
        self.env = env
        self.num_agents = env.n_agents
        self.reward_detail = reward_detail

        # 计算所有agent中的最大观测实体数量
        self.max_obs_entities = 0
        for m_name in Config.OBSERVATION_WAREHOUSE:
            warehouse_count = len(Config.OBSERVATION_WAREHOUSE[m_name])
            lorry_count = len(Config.OBSERVATION_LORRY[m_name])
            total_entities = warehouse_count + lorry_count
            self.max_obs_entities = max(self.max_obs_entities, total_entities)

        self.obs_entities = self.max_obs_entities
        self.obs_features = 13
        self.wh_emb_dim = len(Config.TOPOLOGY_ENCODING['export_warehouse_1'])
        self.lor_emb_dim = len(Config.TOPOLOGY_ENCODING['lorry_1'])
        self.obs_features += self.wh_emb_dim + self.lor_emb_dim
        self.state_entities = None  # 动态确定
        self.state_features = self.obs_features
        self.action_dim = len(Config.PRODUCTION_RATES)

    def reset(self):
        obs = self.env.reset()
        return self._format_obs(obs), self._get_state()

    def step(self, actions, detail=False,t_env=0):
        env_actions = []
        for i in range(self.num_agents):
            # act = actions[i] if not isinstance(actions[i], torch.Tensor) else torch.argmax(actions[i]).item()
            act = actions[i].cpu().item()
            env_actions.append(act)
        if not detail:
            obs, rew, done, info = self.env.step(env_actions, detail, t_env=t_env)
            return self._format_obs(obs), self._get_state(), sum(rew), all(done), info
        else:
            obs, rew, done, info, rev, sc, ec = self.env.step(env_actions, detail, t_env=t_env)
            return self._format_obs(obs), self._get_state(), sum(rew), all(done), info, rev, sc, ec

    def get_avail_actions(self):
        return np.ones((self.num_agents, self.action_dim), dtype=int)

    def _format_obs(self, obs_list):
        batch_size = 1
        obs_matrix = np.zeros((batch_size, self.num_agents, self.obs_entities+1, self.obs_features))
        for agent_idx, agent_obs in enumerate(obs_list):
            keys = list(Config.OBSERVATION_WAREHOUSE.keys())
            if agent_idx >= len(keys): continue
            m_name = keys[agent_idx]
            tp_encoding = np.array(Config.MACHINE_TOPOLOGY_ENCODING[m_name])
            tp_len = len(tp_encoding)
            wh_cnt = len(Config.OBSERVATION_WAREHOUSE[m_name])
            lor_cnt = len(Config.OBSERVATION_LORRY[m_name])
            wh_name = Config.OBSERVATION_WAREHOUSE[m_name]
            lor_name = Config.OBSERVATION_LORRY[m_name]
            expect_len = 13 * wh_cnt + 2 * lor_cnt
            if len(agent_obs) != expect_len:
                agent_obs = np.pad(agent_obs, (0, expect_len - len(agent_obs))) if len(
                    agent_obs) < expect_len else agent_obs[:expect_len]
            wh_feat = agent_obs[:13 * wh_cnt].reshape(-1, 13)
            lor_feat = agent_obs[13 * wh_cnt:].reshape(-1, 2)
            obs_matrix[0, agent_idx, :wh_cnt, :13] = wh_feat
            obs_matrix[0, agent_idx, wh_cnt:wh_cnt + lor_cnt, :2] = lor_feat
            obs_matrix[0,agent_idx,-1,:tp_len] = tp_encoding
            for i, wh in enumerate(wh_name):
                wh_emb = np.array(Config.TOPOLOGY_ENCODING[wh])
                obs_matrix[0,agent_idx,i,13:13+self.wh_emb_dim] = wh_emb
            for i, lor in enumerate(lor_name):
                lor_emb = np.array(Config.TOPOLOGY_ENCODING[lor])
                obs_matrix[0,agent_idx,i+wh_cnt,13+self.wh_emb_dim:] = lor_emb
            # obs_matrix[0,agent_idx,:wh_cnt + lor_cnt,13+agent_idx] = 1

        return obs_matrix

    def _get_state(self):
        batch_size = 1
        storage_status,wh_name = self.env.gather_storage_status(return_name=True)
        lorry_status = [lorry.get_operation_status() for _, lorry in self.env.lorries.items()]
        lor_name = list(self.env.lorries.keys())
        n_wh, n_lor = len(storage_status), len(lorry_status)
        if self.state_entities is None or self.state_entities != n_wh + n_lor:
            self.state_entities = n_wh + n_lor
        state_matrix = np.zeros((batch_size, self.state_entities, self.state_features))
        for i, sts in enumerate(storage_status):
            state_matrix[0, i, :min(len(sts), 13)] = sts[:13]
            wh = wh_name[i]
            wh_emb = np.array(Config.TOPOLOGY_ENCODING[wh])
            state_matrix[0, i, 13:13+self.wh_emb_dim] = wh_emb
        for i, sts in enumerate(lorry_status):
            state_matrix[0, n_wh + i, :min(len(sts), 13)] = sts[:13]
            lor = lor_name[i]
            lor_emb = np.array(Config.TOPOLOGY_ENCODING[lor])
            state_matrix[0, n_wh + i, 13+self.wh_emb_dim:] = lor_emb
            
        return state_matrix


if __name__ == '__main__':
    env = MultiFactoryEnv()
    adapter = MultiFactoryAdapter(env)
    adapter.reset()