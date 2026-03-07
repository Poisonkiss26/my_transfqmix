import torch
import time
import os

torch.manual_seed(2)
n_agents = 8
n_actions = 5
n_entities = 7
global_n_entities = 18
buffer_size = 2000
start_t_env = 200000  # 默认为0
t_max = 700000
# t_max = 150000
checkpoint_interval = 100
episode_limit = 25
gamma = 0.99
td_lambda = 0.9
lr = 1e-4
weight_decay = 0
grad_norm_clip = 1
test_interval = 4000
target_update_interval = 50
learner_log_interval = 40000
save_interval = 4000
test_nepisode = 1
bs = 2
batch_size_run = 1
emb = 64
mixer_emb = 64
heads = 4
depth = 6
ff_hidden_mult = 4
dropout = 0.0
device = 'cuda'
finish = 0.05
start = 1.0
delta = 1e-5
explore_episodes = round((1 - finish)/delta)
max_seq_length = 500
visual_steps = 50
# sub_folder = f'/scratch/e1520555/transfqmix/negate_mixerweight_260223'
sub_folder = f'checkpoints/policy_mlp_gradient_clip_1_260304'
checkpoint_dir = os.path.join(sub_folder,'training_state')  # 保存目录
if not os.path.exists(sub_folder):
    os.makedirs(sub_folder)
if not os.path.exists(checkpoint_dir):
    os.makedirs(checkpoint_dir)
test_noise = 0
obs_last_action = False
obs_agent_id = False
scheme = {'state': {'vshape': 13},
          'obs': {'vshape': 13, 'group': 'agents'},
          'actions': {'vshape': (1,), 'group': 'agents', 'dtype': torch.int64},
          'avail_actions': {'vshape': (n_actions,), 'group': 'agents', 'dtype': torch.int32},
          'reward': {'vshape': (1,)},
          'terminated': {'vshape': (1,), 'dtype': torch.uint8}}
