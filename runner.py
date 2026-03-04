# from envs import REGISTRY as env_REGISTRY
# sys.path.append("")
import random
import copy
import os
import sys
import json
from collections import deque
from functools import partial
import torch
import pickle
from torch.distributions import Categorical
from torch.optim import RMSprop, Adam
from components.episode_buffer import EpisodeBatch
from adapter import MultiFactoryAdapter
from Factory.environment.multi_factory_env import MultiFactoryEnv
from config.config import *
from n_transf_agent import TransformerAgent
from n_transf_mixer import TransformerMixer
import numpy as np
import imageio
import time
from visualizer import TransfQMixVisualizer

def time_left(start_time, t_start, t_current, t_max):
    if t_current >= t_max:
        return "-"
    time_elapsed = time.time() - start_time
    t_current = max(1, t_current)
    time_left = time_elapsed * (t_max - t_current) / (t_current - t_start)
    # Just in case its over 100 days
    time_left = min(time_left, 60 * 60 * 24 * 100)
    return time_str(time_left)


def time_str(s):
    """
    Convert seconds to a nicer string showing days, hours, minutes and seconds
    """
    days, remainder = divmod(s, 60 * 60 * 24)
    hours, remainder = divmod(remainder, 60 * 60)
    minutes, seconds = divmod(remainder, 60)
    string = ""
    if days > 0:
        string += "{:d} days, ".format(int(days))
    if hours > 0:
        string += "{:d} hours, ".format(int(hours))
    if minutes > 0:
        string += "{:d} minutes, ".format(int(minutes))
    string += "{:d} seconds".format(int(seconds))
    return string


def build_td_lambda_targets(rewards, terminated, mask, target_qs, n_agents, gamma, td_lambda):
    # Assumes  <target_qs > in B*T*A and <reward >, <terminated >, <mask > in (at least) B*T-1*1
    # Initialise  last  lambda -return  for  not  terminated  episodes
    ret = target_qs.new_zeros(*target_qs.shape)
    ret[:, -1] = target_qs[:, -1] * (1 - torch.sum(terminated, dim=1))
    # Backwards  recursive  update  of the "forward  view"
    for t in range(ret.shape[1] - 2, -1, -1):
        ret[:, t] = td_lambda * gamma * ret[:, t + 1] + mask[:, t] \
                    * (rewards[:, t] + (1 - td_lambda) * gamma * target_qs[:, t + 1] * (1 - terminated[:, t]))
    # Returns lambda-return from t=0 to t=T-1, i.e. in B*T-1*A
    return ret[:, 0:-1]


class ReplayBuffer:
    def __init__(self, buf_size=5000):
        # self.buf = deque(maxlen=buf_size)
        self.buf = {'obs': deque(maxlen=buf_size),
                    'avail_actions': deque(maxlen=buf_size),
                    'states': deque(maxlen=buf_size),
                    'actions': deque(maxlen=buf_size),
                    'rewards': deque(maxlen=buf_size),
                    'terminated': deque(maxlen=buf_size),
                    'revenue': deque(maxlen=buf_size),
                    'storage cost': deque(maxlen=buf_size),
                    'energy cost': deque(maxlen=buf_size)}

    def add(self, batch):
        for k, v in batch.items():
            self.buf[k].append(v)

    def can_sample(self, batch_size):
        return len(self) >= batch_size

    def sample(self, batch_size):
        batch = {'obs': [],  # 32, 501, 8, 7, 13
                 'avail_actions': [],  # 32, 501, 8, 5
                 'states': [],  # 32, 501, 18, 13
                 'actions': [],  # 32, 501, 8, 1
                 'rewards': [],  # 32, 501, 1
                 'terminated': [],
                 'revenue': [],
                 'storage cost': [],
                 'energy cost': []
                 }  # 32, 501, 1
        l = len(self)
        ind = np.random.choice(np.arange(batch_size), batch_size, replace=False)
        for i in ind:
            for k in batch:
                batch[k].append(self.buf[k][i])
        for k in batch:
            batch[k] = torch.stack(batch[k])
        return batch

    def __len__(self):
        return len(self.buf['obs'])

    def save(self, path):
        """保存replay buffer到文件"""
        save_dict = {}
        for k, v in self.buf.items():
            save_dict[k] = list(v)  # 将deque转换为list
        with open(path, 'wb') as f:
            pickle.dump(save_dict, f)

    def load(self, path):
        """从文件加载replay buffer"""
        with open(path, 'rb') as f:
            save_dict = pickle.load(f)
        for k, v in save_dict.items():
            if k in self.buf:
                self.buf[k] = deque(v, maxlen=self.buf[k].maxlen)


class Agent:
    def __init__(self):
        # torch.manual_seed()
        self.policy_net = TransformerAgent().to(device)
        self.target_net = copy.deepcopy(self.policy_net).to(device)
        self.policy_mixer = TransformerMixer().to(device)
        self.target_mixer = copy.deepcopy(self.policy_mixer).to(device)
        # self.target_mixer = TransformerMixer().to(device)
        self.params = list(self.policy_net.parameters())
        self.params += list(self.policy_mixer.parameters())
        self.optimiser = Adam(params=self.params, lr=lr, weight_decay=weight_decay)
        self.last_target_update_episode = 0
        self.log_stats_t = -learner_log_interval - 1
        self.train_t = 0
        self.epsilon = start
        # self.policy_net.create_streams()
        # self.target_net.create_streams()
        self.visualizer = TransfQMixVisualizer(
            sub_folder,  # 从 config 导入的 sub_folder
            n_agents,
            n_actions
        )
        self.visualization_timestep = 0
    # def init(self):

    def forward(self, ep_batch, t, net='policy', train=False, test_mode=False, return_hs=False):
        if net == 'policy':
            model = self.policy_net
        else:
            model = self.target_net
        if test_mode:
            model.eval()

        # agent_inputs = self._build_inputs(ep_batch, t)
        if train:
            agent_inputs = ep_batch['obs'][:, t]
        else:
            agent_inputs = ep_batch['obs'][t]
        agent_outs, self.hidden_states = model(agent_inputs, self.hidden_states)
        if return_hs:
            return agent_outs, self.hidden_states
        else:
            return agent_outs

    def init_hidden(self, batch_size):
        self.hidden_states = torch.zeros(batch_size, n_agents, emb).to(device)
        # self.hidden_states = torch.zeros(1, emb).to(device)
        # if self.hidden_states is not None:
        #     self.hidden_states = self.hidden_states.unsqueeze(0).expand(batch_size, n_agents, -1)

    def select_actions(self, ep_batch, t_ep, t_env, test_mode=False):
        # Only select actions for the selected batch elements in bs
        avail_actions = ep_batch["avail_actions"][t_ep]
        qvals = self.forward(ep_batch, t_ep, test_mode=test_mode)
        chosen_actions = self.select_action(qvals, avail_actions, t_env, test_mode=test_mode)
        return chosen_actions, qvals

    def select_action(self, agent_inputs, avail_actions, t_env, test_mode=False):
        # Assuming agent_inputs is a batch of Q-Values for each agent bav
        biased_t_env = t_env
        self.epsilon = max(finish, start - delta * biased_t_env)

        if test_mode:
            # Greedy action selection only
            self.epsilon = test_noise

        # mask actions that are excluded from selection
        masked_q_values = agent_inputs.clone()
        masked_q_values[avail_actions == 0] = -float("inf")  # should never be selected!

        random_numbers = torch.rand_like(agent_inputs[:, :, 0])
        pick_random = (random_numbers < self.epsilon).long()
        random_actions = Categorical(avail_actions.float()).sample().long()

        picked_actions = pick_random * random_actions + (1 - pick_random) * masked_q_values.max(dim=2)[1]
        return picked_actions

    def train(self, batch, t_env, episode_num, bs, per_weight=None):
        # batch['obs'] = batch['obs'][0]
        rewards = batch["rewards"][:, :-1].to(device)
        actions = batch["actions"][:, :-1].to(device)
        terminated = batch["terminated"][:, :-1].float().to(device)
        # mask = batch["filled"][:, :-1].float()
        mask = torch.ones_like(terminated, device=device).float().to(device)
        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])
        avail_actions = batch["avail_actions"].to(device)

        self.policy_net.train()
        mac_out = torch.zeros(
            bs,
            max_seq_length + 1,
            n_agents,
            n_actions
        ).to(device)
        # initialize the hidden_sates of the agents
        mac_hs = torch.zeros(
            bs,
            max_seq_length + 1,
            n_agents,
            emb  # embedding dimension
        ).to(device)
        self.init_hidden(bs)
        for t in range(max_seq_length + 1):
            agent_outs, hidden_states = self.forward(batch, train=True, t=t,
                                                     return_hs=True)  # (batch_size, n_agents, n_actions)
            mac_out[:, t, :, :] = agent_outs
            mac_hs[:, t, :, :] = hidden_states  # torch.Size([1, 500, 8])
        chosen_action_qvals_ = torch.gather(mac_out[:, :-1], dim=3, index=actions).squeeze(3)
        with torch.no_grad():
            self.target_net.train()
            # for net in self.target_net_group:
            #     net.train()
            # initialize the q-values of the agents
            target_mac_out = torch.zeros(
                bs,
                max_seq_length + 1,
                n_agents,
                n_actions
            ).to(device)
            # initialize the hidden_sates of the agents
            target_mac_hs = torch.zeros(
                bs,
                max_seq_length + 1,
                n_agents,
                emb  # embedding dimension
            ).to(device)
            target_hidden_states = self.init_hidden(bs)
            for t in range(max_seq_length + 1):
                target_agent_outs, target_hidden_states = self.forward(batch, net='target', train=True, t=t,
                                                                       return_hs=True)
                target_mac_out[:, t] = target_agent_outs
                target_mac_hs[:, t] = target_hidden_states

            # Max over target Q-Values/ Double q learning -> consider only the qvals of the chosen actions
            mac_out_detach = mac_out.clone().detach()
            mac_out_detach[avail_actions == 0] = -9999999
            cur_max_actions = mac_out_detach.max(dim=3, keepdim=True)[1]
            target_max_qvals_ = torch.gather(target_mac_out, 3, cur_max_actions).squeeze(
                3)  # (batch_size, max_seq_length, n_agents)

            # Calculate n-step Q-Learning targets
            hyper_weights = self.target_mixer.init_hidden().expand(bs, n_agents, -1)
            target_max_qvals = torch.zeros(bs, max_seq_length + 1, 1).to(device)
            for t in range(max_seq_length + 1):
                target_mixer_out, hyper_weights = self.target_mixer(
                    target_max_qvals_[:, t].view(-1, 1, n_agents),  # (batch, 1, n_agents)
                    target_mac_hs[:, t],
                    hyper_weights,
                    batch["states"][:, t],  # [5,18,13]
                    batch["obs"][:, t]  # [5, 8, 7, 13]
                )
                target_max_qvals[:, t] = target_mixer_out.squeeze(-1)

            # target_max_qvals = self.target_mixer(target_max_qvals, batch["state"], batch["obs"])
            targets = build_td_lambda_targets(rewards, terminated, mask, target_max_qvals,
                                              n_agents, gamma, td_lambda)  # rewards mask terminated [32, 25, 1]

        # Mixer
        hyper_weights = self.policy_mixer.init_hidden().expand(bs, n_agents, -1)
        chosen_action_qvals = torch.zeros(bs, max_seq_length, 1).to(device)
        for t in range(max_seq_length):
            mixer_out, hyper_weights = self.policy_mixer(
                chosen_action_qvals_[:, t].view(-1, 1, n_agents),
                mac_hs[:, t,].detach(),
                hyper_weights,
                batch["states"][:, t],
                batch["obs"][:, t])
            chosen_action_qvals[:, t] = mixer_out.squeeze(-1)
        # chosen_action_qvals = self.mixer(chosen_action_qvals, batch["state"][:, :-1], batch["obs"][:, :-1])

        td_error = (chosen_action_qvals - targets.detach())  # [32,25,1]
        td_error2 = 0.5 * td_error.pow(2)

        mask = mask.expand_as(td_error2)  # [32, 25, 1]
        masked_td_error = td_error2 * mask
        # target_max_qvals [32, 26, 1] targets[32,25,1]

        loss = L_td = masked_td_error.sum() / mask.sum()

        # Optimise
        self.optimiser.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.params, grad_norm_clip)
        # torch.nn.utils.clip_grad_value_(self.params, grad_norm_clip)
        self.optimiser.step()

        if (episode_num - self.last_target_update_episode) / target_update_interval >= 1.0:
            print('updated')
            self._update_targets()
            self.last_target_update_episode = episode_num
        info = {}
        info["td_errors_abs"] = ((td_error.abs() * mask).sum(1) / torch.sqrt(mask.sum(1))).detach().to('cpu')
        info["loss"] = float(loss.detach().to('cpu').numpy())
        return info

    def save_checkpoint(self, subfolder, t_env):
        path = os.path.join(subfolder,f'test_step_{t_env}')
        if not os.path.exists(subfolder):
            os.makedirs(subfolder)
        pn_path = os.path.join(path, f'policy_net_{t_env}.pth')
        torch.save(self.policy_net.state_dict(), pn_path)
        pm_path = os.path.join(path, f'policy_mixer_{t_env}.pth')
        torch.save(self.policy_mixer.state_dict(), pm_path)
        # # 保存epsilon值到txt文件
        # epsilon_path = os.path.join(checkpoint_dir, f'info.txt')
        # with open(epsilon_path, 'w') as f:
        #     f.write(f't_env: {t_env}\\n')
        #     f.write(f'epsilon: {self.epsilon}\\n')

    def _update_targets(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())
        if self.policy_mixer is not None:
            self.target_mixer.load_state_dict(self.policy_mixer.state_dict())

    def _build_inputs(self, batch, t):
        # Assumes homogenous agents with flat observations.
        # Other MACs might want to e.g. delegate building inputs to each agent
        bs = batch.batch_size
        inputs = []
        inputs.append(batch["obs"][:, t])  # b1av
        if obs_last_action:
            if t == 0:
                inputs.append(torch.zeros_like(batch["actions_onehot"][:, t]))
            else:
                inputs.append(batch["actions_onehot"][:, t - 1])
        if obs_agent_id:
            inputs.append(torch.eye(n_agents, device=batch.device).unsqueeze(0).expand(bs, -1, -1))

        inputs = torch.cat([x.reshape(bs, n_agents, -1) for x in inputs], dim=-1)
        return inputs


class EpisodeRunner:
    def __init__(self, logger=None):
        # self.args = args
        self.logger = logger
        self.batch_size = 1
        self.sub_folder = sub_folder
        assert self.batch_size == 1
        env = MultiFactoryEnv()
        self.env = MultiFactoryAdapter(env)
        self.episode_limit = episode_limit
        self.t = 0

        self.t_env = start_t_env

        self.train_returns = []
        self.test_returns = []
        self.train_stats = {}
        self.test_stats = {}

        # Log the first run
        self.log_train_stats_t = -1000000
        # self.setup(scheme, groups,)

    def setup(self, scheme, groups, preprocess, mac):
        self.new_batch = partial(EpisodeBatch, scheme, groups, self.batch_size, self.episode_limit + 1,
                                 preprocess=preprocess, device=device)
        self.mac = mac

    def get_env_info(self):
        return self.env.get_env_info()

    def save_replay(self, path):
        imageio.mimsave(path + '.gif', self.frames, duration=.04)

    def save_animation(self, path):
        self.env.save_animation(path)

    def close_env(self):
        self.env.close()

    def reset(self):
        self.batch = {'obs': [], 'avail_actions': [], 'states': [], 'actions': [], 'rewards': [], 'terminated': [],
                      'revenue':[],'storage cost':[], 'energy cost':[]}
        self.env.env.reset()
        self.t = 0

    def update_batch(self, data):
        for k, v in data.items():
            if k == 'obs' or k == 'states':
                v = torch.FloatTensor(v).to(device)
            elif k == 'avail_actions':
                v = torch.from_numpy(v.astype(int)).unsqueeze(0).to(device)
            self.batch[k].append(v)

    def save_checkpoint(self):
        """
        保存完整的训练状态到指定目录
        Args:
            checkpoint_dir: 检查点保存目录，默认为config中的checkpoint_dir
        """
        # 确保目录存在
        os.makedirs(checkpoint_dir, exist_ok=True)

        # 1. 保存policy_net
        policy_net_path = os.path.join(checkpoint_dir, 'policy_net.pth')
        torch.save(self.mac.policy_net.state_dict(), policy_net_path)

        # 2. 保存target_net
        target_net_path = os.path.join(checkpoint_dir, 'target_policy_net.pth')
        torch.save(self.mac.target_net.state_dict(), target_net_path)

        # 保存 policy_mixer
        policy_mixer_path = os.path.join(checkpoint_dir, 'policy_mixer.pth')
        torch.save(self.mac.policy_mixer.state_dict(), policy_mixer_path)

        # 保存 target_mixer
        target_mixer_path = os.path.join(checkpoint_dir, 'target_mixer.pth')
        torch.save(self.mac.target_mixer.state_dict(), target_mixer_path)

        # 3. 保存optimizer状态
        optimizer_path = os.path.join(checkpoint_dir, 'optimizer.pth')
        torch.save(self.mac.optimiser.state_dict(), optimizer_path)

        # 4. 保存训练信息（t_env和epsilon）
        info_path = os.path.join(checkpoint_dir, 'training_info.json')
        with open(info_path, 'w') as f:
            json.dump({
                't_env': self.t_env,
                'epsilon': self.mac.epsilon,
                'last_target_update_episode': self.mac.last_target_update_episode,
                'hidden_dim': emb,
                'heads':heads,
                'lr':lr,
                'gamma':gamma,
                'td_lambda':td_lambda,
                'grad_norm_clip':grad_norm_clip,
                'depth':depth,
                'explore_steps':explore_episodes,
                'target_update_interval':target_update_interval
            }, f, indent=2)
        return checkpoint_dir

    def load_checkpoint(self,buffer):
        try:
            # 1. 加载policy_net
            policy_net_path = os.path.join(checkpoint_dir, 'policy_net.pth')
            if os.path.exists(policy_net_path):
                self.mac.policy_net.load_state_dict(torch.load(policy_net_path, map_location=device))
                print(f"Loaded policy_net from {policy_net_path}")

            # 2. 加载target_net
            target_net_path = os.path.join(checkpoint_dir, 'target_policy_net.pth')
            if os.path.exists(target_net_path):
                self.mac.target_net.load_state_dict(torch.load(target_net_path, map_location=device))
                print(f"Loaded target_net from {target_net_path}")

            # 加载 policy_mixer
            policy_mixer_path = os.path.join(checkpoint_dir, 'policy_mixer.pth')
            if os.path.exists(policy_mixer_path):
                self.mac.policy_mixer.load_state_dict(torch.load(policy_mixer_path, map_location=device))

            # 加载 target_mixer
            target_mixer_path = os.path.join(checkpoint_dir, 'target_mixer.pth')
            if os.path.exists(target_mixer_path):
                self.mac.target_mixer.load_state_dict(torch.load(target_mixer_path, map_location=device))

            # 3. 加载optimizer状态
            optimizer_path = os.path.join(checkpoint_dir, 'optimizer.pth')
            if os.path.exists(optimizer_path):
                self.mac.optimiser.load_state_dict(torch.load(optimizer_path, map_location=device))
                print(f"Loaded optimizer from {optimizer_path}")

            # 4. 加载训练信息
            info_path = os.path.join(checkpoint_dir, 'training_info.json')
            if os.path.exists(info_path):
                with open(info_path, 'r') as f:
                    info = json.load(f)
                    loaded_t_env = info.get('t_env', self.t_env)
                    self.mac.epsilon = info.get('epsilon', self.mac.epsilon)
                    self.mac.last_target_update_episode = info.get('last_target_update_episode', 0)
                    print(f"Loaded last_target_update_episode: {self.mac.last_target_update_episode}")

            # 5. 加载replay buffer（如果提供了buffer参数）
            if buffer is not None:
                buffer_path = os.path.join(checkpoint_dir, 'replay_buffer.pkl')
                if os.path.exists(buffer_path):
                    buffer.load(buffer_path)
                    print(f"Loaded replay_buffer from {buffer_path} ({len(buffer)} transitions)")
            print(f"Successfully loaded checkpoint from {checkpoint_dir}")
            return True

        except Exception as e:
            print(f"Error loading checkpoint: {e}")
            import traceback
            traceback.print_exc()
            return False


    def run(self, test_mode=False, detail=False, clip=500, render=False, save_animation=False, benchmark_mode=False):
        # if benchmark_mode:
        #     self.infos = []
        # if render:
        #     self.frames = [self.env.render()]
        self.reset()
        if detail and hasattr(self.env.env, 'monitor') and self.env.env.monitor:
            self.env.env.monitor.clear()

        terminated = False

        episode_return = 0
        self.mac.init_hidden(batch_size=self.batch_size)
        i = 0
        while not terminated and i < clip:
            pre_transition_data = {"states": self.env._get_state(),
                                   "avail_actions": self.env.get_avail_actions(),
                                   "obs": self.env._format_obs(self.env.env.get_obs())}

            # self.batch.update(pre_transition_data, ts=self.t)
            self.update_batch(pre_transition_data)

            # Pass the entire batch of experiences up till now to the agents
            # Receive the actions for each agent at this timestep in a batch of size 1
            actions, qvals = self.mac.select_actions(self.batch, t_ep=self.t, t_env=self.t_env, test_mode=test_mode)
            # print(qvals)
            i+=1
            # tell to the environment if the step must be animated
            # if save_animation:
            #     _,_,reward, terminated, env_info,_,_,_ = self.env.step(actions[0], animate=True)
            # else:
            rev, sc, ec = None, None, None
            if not detail:
                n_obs, n_state, reward, terminated, env_info = self.env.step(actions[0], detail, t_env= 0)
            else:
                n_obs, n_state, reward, terminated, env_info, rev, sc, ec = self.env.step(actions[0], detail, t_env=0)
            # append the frames if render
            # if benchmark_mode:
            #     env_info['t'] = self.t
            #     env_info['reward'] = reward
            #     self.infos.append(env_info)
            # if render:
            #     self.frames.append(self.env.render())

            episode_return += reward

            post_transition_data = {"actions": actions,
                                    "rewards": reward,
                                    "terminated": int(terminated),
                                    'revenue':rev,
                                    'storage cost':sc,
                                    'energy cost':ec}
            self.update_batch(post_transition_data)

            self.t += 1

        last_data = {"states": self.env._get_state(),
                     "avail_actions": self.env.get_avail_actions(),
                     "obs": self.env._format_obs(self.env.env.get_obs())}

        self.update_batch(last_data)

        # Select actions in the last stored state
        actions, qvals = self.mac.select_actions(self.batch, t_ep=self.t, t_env=self.t_env, test_mode=test_mode)
        self.update_batch({"actions": actions,
                           'terminated': 0,
                           'rewards': 0,
                           'revenue': 0,
                           'storage cost': 0,
                           'energy cost': 0})
        self.batch['terminated'] = torch.tensor(self.batch['terminated']).unsqueeze(1)
        self.batch['obs'] = torch.concat(self.batch['obs'])
        self.batch['states'] = torch.concat(self.batch['states'])
        self.batch['avail_actions'] = torch.concat(self.batch['avail_actions'])
        self.batch['actions'] = torch.concat(self.batch['actions']).unsqueeze(2)
        self.batch['rewards'] = torch.tensor(self.batch['rewards']).unsqueeze(1)
        self.batch['revenue'] = torch.tensor(self.batch['revenue']).unsqueeze(1)
        self.batch['storage cost'] = torch.tensor(self.batch['storage cost']).unsqueeze(1)
        self.batch['energy cost'] = torch.tensor(self.batch['energy cost']).unsqueeze(1)
        
        '''
        actions:[501,8,1]
        reward:[501, 1]
        '''
        # cur_stats = self.test_stats if test_mode else self.train_stats
        # cur_returns = self.test_returns if test_mode else self.train_returns
        # log_prefix = "test_" if test_mode else ""
        # cur_stats.update({k: cur_stats.get(k, 0) + env_info.get(k, 0) for k in set(cur_stats) | set(env_info)})
        # cur_stats["n_episodes"] = 1 + cur_stats.get("n_episodes", 0)
        # cur_stats["ep_length"] = self.t + cur_stats.get("ep_length", 0)
        if detail and test_mode and hasattr(self.env.env, 'monitor') and self.env.env.monitor:
            path = os.path.join(sub_folder, f'test_step_{self.t_env}')
            if not os.path.exists(path):
                os.makedirs(path)
            save_path = os.path.join(path,'monitoring.png')
            self.env.env.monitor.visualize(save_path=save_path)
        if not test_mode:
            self.t_env += self.t
        else:
            self.collect_visualization_data(self.mac, timestep=self.t_env)
            self.mac.save_checkpoint(self.sub_folder, self.t_env)
        return self.batch

    def collect_visualization_data(self, mac, timestep):
            """收集可视化数据 - 使用真实的测试数据"""
            # 1. 收集梯度信息（使用训练后的模型）
            gradients = {}
            for name, param in mac.policy_net.named_parameters():
                if param.grad is not None:
                    gradients[f'policy_net.{name}'] = param.grad.norm().item()

            for name, param in mac.policy_mixer.named_parameters():
                if param.grad is not None:
                    gradients[f'policy_mixer.{name}'] = param.grad.norm().item()

            # 2. 获取测试batch（从最近的测试episode）
            # 这里假设测试已经完成，我们可以使用当前episode的数据
            if not hasattr(self, 'batch') or 'obs' not in self.batch:
                print("No test data available for visualization")
                return

            # 3. 使用真实的测试数据获取Mixer权重和注意力分数
            batch_size = 1  # 测试时batch_size=1
            seq_length = self.batch['obs'].shape[0]  # 序列长度

            mixer_weights = None
            mixer_attn = None
            policy_attn = None
            test_actions = []
            test_qvals = []

            # 初始化hidden states
            mac.init_hidden(batch_size)

            # 遍历测试序列（取前几个时间步进行可视化）
            num_steps_for_viz = min(visual_steps, seq_length)
            with torch.no_grad():
                for t in range(num_steps_for_viz):
                    # 获取当前时间步的观测和状态
                    obs_t = self.batch['obs'][t:t+1]  # (1, n_agents, n_entities, feat_dim)
                    state_t = self.batch['states'][t:t+1]  # (1, global_n_entities, feat_dim)

                    # 运行agent获取Q值和注意力
                    agent_qvals, hidden_states, agent_attn = mac.policy_net(
                        obs_t, mac.hidden_states, return_attention=True
                    )

                    # 获取动作（从batch中）
                    if 'actions' in self.batch and t < self.batch['actions'].shape[0]:
                        actions = self.batch['actions'][t].cpu().numpy()  # (n_agents, 1)
                    else:
                        # 如果没有保存动作，使用epsilon-greedy选择
                        avail_actions = self.batch['avail_actions'][t] if 'avail_actions' in self.batch else None
                        actions = mac.select_action(agent_qvals, avail_actions, timestep, test_mode=True)
                        actions = actions.cpu().numpy()[0]

                    # 只在第一个时间步获取Mixer权重和注意力（避免重复）
                    if t == num_steps_for_viz-1:
                        policy_attn = agent_attn
                        # 准备Mixer输入
                        # 获取每个智能体选择的动作的Q值
                        actions_tensor = torch.tensor(actions).long().unsqueeze(0)  # (1, n_agents, 1)
                        chosen_action_qvals = torch.gather(agent_qvals.cpu(), dim=2, index=actions_tensor).squeeze(-1)
                        chosen_action_qvals = chosen_action_qvals.unsqueeze(1)  # (1, 1, n_agents)

                        # 初始化hyper_weights
                        hyper_weights = mac.policy_mixer.init_hidden().expand(batch_size, n_agents, -1)

                        # 运行Mixer并获取权重和注意力
                        mixer_output, _, weight_info, attn = mac.policy_mixer(
                            chosen_action_qvals.to(device),
                            hidden_states.to(device),
                            hyper_weights.to(device),
                            state_t.to(device),
                            obs_t.to(device),
                            return_weights=True,
                            return_attention=True
                        )

                        mixer_weights = weight_info
                        mixer_attn = attn  # 获取最后一层的注意力权重

                    # 保存动作和Q值
                    test_actions.append(actions.flatten())  # (n_agents,)
                    test_qvals.append(agent_qvals.squeeze(0).cpu().numpy())  # (n_agents, n_actions)

                    # 更新hidden states
                    mac.hidden_states = hidden_states

            # 转换为numpy数组
            test_actions = np.array(test_actions)  # (num_steps, n_agents)
            test_qvals = np.array(test_qvals)  # (num_steps, n_agents, n_actions)

            # 4. 传递给可视化器
            mac.visualizer.record_test_data(
                actions=test_actions,
                q_values=test_qvals,
                gradients=gradients,
                mixer_weights=mixer_weights,
                mixer_attn=mixer_attn,
                policy_attn=policy_attn,
                timestep=timestep
            )

            # 5. 生成所有可视化图表
            mac.visualizer.generate_all_plots(timestep)

    def _log(self, returns, stats, prefix):
        if self.logger is None:
            return
        self.logger.log_stat(prefix + "return_mean", np.mean(returns), self.t_env)
        self.logger.log_stat(prefix + "return_std", np.std(returns), self.t_env)
        returns.clear()

        for k, v in stats.items():
            if k != "n_episodes":
                self.logger.log_stat(prefix + k + "_mean", v / stats["n_episodes"], self.t_env)
        stats.clear()
