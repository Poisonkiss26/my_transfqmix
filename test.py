import time
import random
from collections import deque
import logging
import matplotlib.pyplot as plt
import numpy as np
from components.transforms import OneHot
from config.config import *
from runner import *

def log_gpu_memory():
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024 ** 3
        reserved = torch.cuda.memory_reserved() / 1024 ** 3
        print(f"GPU Memory: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved")

groups = {"agents": n_agents}
preprocess = {"actions": ("actions_onehot", [OneHot(out_dim=n_actions)])}

buffer = ReplayBuffer()

mac = Agent()

episode = 0
last_test_T = -test_interval - 1
start_time = time.time()
last_time = start_time
bs = 2
t_env = 0
loss_env = []
reward_env = []
runner = EpisodeRunner()
runner.setup(scheme, groups, preprocess, mac)
test_returns = []
test_revenue = []
test_sc = []
test_ec = []
stage_num = 10
test_returns_stages = [[] for _ in range(stage_num)]
test_revenue_stages = [[] for _ in range(stage_num)]
test_ec_stages = [[] for _ in range(stage_num)]
test_sc_stages = [[] for _ in range(stage_num)]
assert max_seq_length % stage_num == 0
matrices_stages = [test_returns_stages, test_revenue_stages, test_ec_stages, test_sc_stages]
stages_steps = np.arange(0, max_seq_length + 1, max_seq_length // stage_num)
test_iter_ = 0
loss_list = []
# checkpoint_dir = 'checkpoints/share_params_20260209_λ=0.9_gamma=0.99_step=500_emb=64_mixer_emb=64_heads=4_depth=6_exploreEpisodes=1900000'
curve_path = os.path.join(checkpoint_dir, 'curves.pkl')
resume_reward_scale = 0.08
# if start_t_env > 0:
print(f"Attempting to load checkpoint from {checkpoint_dir}...")
success = runner.load_checkpoint(buffer)
if success:
    print(f"Successfully resumed training from t_env = {runner.t_env}")
    episode = start_t_env // max_seq_length  # 恢复episode计数
else:
    print("Failed to load checkpoint, starting from scratch")
with open(curve_path, 'rb') as f:
    curves = pickle.load(f)
    loss_env, loss_list, reward_env, test_returns, test_revenue, test_sc, test_ec = curves

# while runner.t_env <= t_max + start_t_env:
#     episode_batch = runner.run(test_mode=False, detail=True)
#     buffer.add(episode_batch)
#     log_gpu_memory()
    # if buffer.can_sample(bs):
    #     train_batch = buffer.sample(bs)
    #     loss_info = mac.train(train_batch, t_env, episode, bs)
    #     print(
    #         f'\r{runner.t_env}/{t_max + start_t_env}\tepisode {episode}\tloss: {round(loss_info["loss"], 2)}\tepsilon: {round(runner.mac.epsilon, 3)}',
    #         end='')
    #     loss_list.append(loss_info['loss'])
    #     loss_env.append(runner.t_env)
    # n_test_runs = max(1, test_nepisode // runner.batch_size)
    # if (runner.t_env - last_test_T) / test_interval >= 1.0:
    #     last_time = time.time()
    #     last_test_T = runner.t_env
    #     returns = []
    #     revenues = []
    #     scs = []
    #     ecs = []
    #     test_iter_ += 1
    #     for _ in range(n_test_runs):
test_batch = runner.run(test_mode=True, detail=True)
reward =  test_batch['rewards'].sum().detach().numpy() / resume_reward_scale
revenue = np.sum(test_batch['revenue'].cpu().numpy())
sc = np.sum(test_batch['storage cost'].cpu().numpy())
ec = np.sum(test_batch['energy cost'].cpu().numpy())
print(f'reward: {reward},'
      f'revenue: {revenue},'
      f'storage cost: {sc},'
      f'energy cost: {ec}')
    #         test_rewards = test_batch['rewards']
    #         returns.append(test_rewards.sum().detach().numpy() / resume_reward_scale)
    #         revenues.append(np.sum(test_batch['revenue'].cpu().numpy()))
    #         scs.append(np.sum(test_batch['storage cost'].cpu().numpy()))
    #         ecs.append(np.sum(test_batch['energy cost'].cpu().numpy()))
    #     returns = np.round(np.mean(returns))
    #     print(f'\ttest return: {returns}')
    #     test_returns.append(returns)
    #     reward_env.append(runner.t_env)
    #     test_revenue.append(np.mean(revenues))
    #     test_sc.append(np.mean(scs))
    #     test_ec.append(np.mean(ecs))
    #
    #     for j in range(stage_num):
    #         start = stages_steps[j]
    #         end = stages_steps[j + 1]
    #         test_returns_stages[j].append(test_batch['rewards'][start:end].sum().detach().numpy() / resume_reward_scale)
    #         test_revenue_stages[j].append(test_batch['revenue'][start:end].cpu().numpy().sum())
    #         test_sc_stages[j].append(test_batch['storage cost'][start:end].cpu().numpy().sum())
    #         test_ec_stages[j].append(test_batch['energy cost'][start:end].cpu().numpy().sum())
    #
    #     fig, axes = plt.subplots(2, 5, figsize=(40, 12))
    #     axes = axes.flatten()
    #     for k, ax in enumerate(axes):
    #         start = stages_steps[k]
    #         end = stages_steps[k + 1]
    #         ax.plot(reward_env, test_returns_stages[k])
    #         ax.set_xlabel('steps')
    #         ax.set_ylabel('Return')
    #         ax.set_title(f'Step {start}-{end}')
    #     plt.suptitle('Returns by stages')
    #     plt.tight_layout()
    #     plt.savefig(f'{sub_folder}/rewards_by_stages.png')
    #     plt.close()
    #
    #     fig, axes = plt.subplots(2, 5, figsize=(40, 12))
    #     axes = axes.flatten()
    #     for k, ax in enumerate(axes):
    #         start = stages_steps[k]
    #         end = stages_steps[k + 1]
    #         ax.plot(reward_env, test_revenue_stages[k])
    #         ax.set_xlabel('steps')
    #         ax.set_ylabel('Return')
    #         ax.set_title(f'Step {start}-{end}')
    #     plt.suptitle('Revenue by stages')
    #     plt.tight_layout()
    #     plt.savefig(f'{sub_folder}/revenue_by_stages.png')
    #     plt.close()
    #
    #     fig, axes = plt.subplots(2, 5, figsize=(40, 12))
    #     axes = axes.flatten()
    #     for k, ax in enumerate(axes):
    #         start = stages_steps[k]
    #         end = stages_steps[k + 1]
    #         ax.plot(reward_env, test_sc_stages[k])
    #         ax.set_xlabel('steps')
    #         ax.set_ylabel('Storage Cost')
    #         ax.set_title(f'Step {start}-{end}')
    #     plt.suptitle('Storage Cost by stages')
    #     plt.tight_layout()
    #     plt.savefig(f'{sub_folder}/storage_cost_by_stages.png')
    #     plt.close()
    #
    #     fig, axes = plt.subplots(2, 5, figsize=(40, 12))
    #     axes = axes.flatten()
    #     for k, ax in enumerate(axes):
    #         start = stages_steps[k]
    #         end = stages_steps[k + 1]
    #         ax.plot(reward_env, test_ec_stages[k])
    #         ax.set_xlabel('steps')
    #         ax.set_ylabel('Energy Cost')
    #         ax.set_title(f'Step {start}-{end}')
    #     plt.suptitle('Energy Cost by stages')
    #     plt.tight_layout()
    #     plt.savefig(f'{sub_folder}/energy_cost_by_stages.png')
    #     plt.close()
    #
    #     if loss_env and loss_list:
    #         plt.figure(figsize=(10, 6))
    #         plt.plot(loss_env, loss_list, 'b-', linewidth=2)
    #         plt.xlabel('steps')
    #         plt.ylabel('loss')
    #         plt.title('Training Loss Curve')
    #         plt.grid(True, alpha=0.3)
    #         plt.tight_layout()
    #         plt.savefig(f'{sub_folder}/loss.png', dpi=300, bbox_inches='tight')
    #         plt.close()
    #
    #     if reward_env and test_returns:
    #         plt.figure(figsize=(10, 6))
    #         plt.plot(reward_env, test_returns, 'g-', linewidth=2)
    #         plt.xlabel('steps')
    #         plt.ylabel('test_reward')
    #         plt.title('Test Reward Curve')
    #         plt.grid(True, alpha=0.3)
    #         plt.tight_layout()
    #         plt.savefig(f'{sub_folder}/rewards.png', dpi=300, bbox_inches='tight')
    #         plt.close()
    #
    #     if reward_env and test_revenue:
    #         plt.figure(figsize=(10, 6))
    #         plt.plot(reward_env, test_revenue, 'r-', linewidth=2)
    #         plt.xlabel('steps')
    #         plt.ylabel('test_revenue')
    #         plt.title('Test Revenue Curve')
    #         plt.grid(True, alpha=0.3)
    #         plt.tight_layout()
    #         plt.savefig(f'{sub_folder}/revenue.png', dpi=300, bbox_inches='tight')
    #         plt.close()
    #
    #     if reward_env and test_sc:
    #         plt.figure(figsize=(10, 6))
    #         plt.plot(reward_env, test_sc, 'm-', linewidth=2)
    #         plt.xlabel('steps')
    #         plt.ylabel('storage_cost')
    #         plt.title('Storage Cost Curve')
    #         plt.grid(True, alpha=0.3)
    #         plt.tight_layout()
    #         plt.savefig(f'{sub_folder}/storage cost.png', dpi=300, bbox_inches='tight')
    #         plt.close()
    #
    #     if reward_env and test_ec:
    #         plt.figure(figsize=(10, 6))
    #         plt.plot(reward_env, test_ec, 'c-', linewidth=2)
    #         plt.xlabel('steps')
    #         plt.ylabel('energy_cost')
    #         plt.title('Energy Cost Curve')
    #         plt.grid(True, alpha=0.3)
    #         plt.tight_layout()
    #         plt.savefig(f'{sub_folder}/energy cost.png', dpi=300, bbox_inches='tight')
    #         plt.close()
    # episode += batch_size_run
    # if episode % checkpoint_interval == 0:
    #     # 保存训练状态检查点（包括replay buffer）
    #     runner.save_checkpoint()
    #     # 单独保存replay buffer（因为可能很大）
    #     buffer_path = os.path.join(checkpoint_dir, 'replay_buffer.pkl')
    #     buffer.save(buffer_path)
    #     print(f"  - Saved replay_buffer ({len(buffer)} episodes)")
    #     with open(curve_path, 'wb') as f:
    #         pickle.dump([loss_env, loss_list, reward_env, test_returns, test_revenue, test_sc, test_ec], f)







