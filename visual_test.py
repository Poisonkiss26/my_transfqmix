# visual_run.py
import torch, numpy as np, matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from Factory.config import Config
from Factory.environment.multi_factory_env import MultiFactoryEnv
from modules.transfqmix import TransfQMix
from main import MultiFactoryAdapter

# ---------------- 参数 ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EMB_DIM = 512
ACTION_DIM = len(Config.PRODUCTION_RATES)
ACTION_MEANING = {i: f"{rate} piece/t" for i, rate in enumerate(Config.PRODUCTION_RATES)}

policy_net = TransfQMix(
    num_agents=sum(
        len(cfg["machines"]) for cfg in [Config.FACTORY_1, Config.FACTORY_2, Config.FACTORY_3, Config.FACTORY_4]),
    obs_input_dim=13, state_input_dim=13, action_dim=ACTION_DIM, emb_dim=EMB_DIM
).to(device)
policy_net.load_state_dict(torch.load("transfqmix_agv_400.pth", map_location=device))
policy_net.eval()

reward_detail = True
env = MultiFactoryEnv()
adapter = MultiFactoryAdapter(env, reward_detail)

# ---------------- 数据容器 ----------------
MAX_STEPS = 200
frames = []  # 存每步图像数组
info_cache = []  # 存文字信息

# ---------------- 画图模板 ----------------
plt.style.use("ggplot")
fig, ax = plt.subplots(figsize=(8, 6))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

title = ax.text(0.5, 0.99, "", ha="center", fontsize=14, weight="bold")
wh_text = ax.text(0, 0.4, "", fontsize=10, family="monospace")
lorry_text = ax.text(0.5, 0.7, "", fontsize=10, family="monospace")
agent_text = ax.text(0.5, 0.2, "", fontsize=10, family="monospace")
reward_text = ax.text(0.0, 0.1, "", fontsize=10, family="monospace")


def init():
    for artist in [title, wh_text, lorry_text, agent_text, reward_text]:
        artist.set_text("")
    return title, wh_text, lorry_text, agent_text, reward_text


def update(step):
    # 取出预先跑好的第 step 步信息
    txt = info_cache[step]
    title.set_text(f"TransfQMix test episode  —  step {step}")
    wh_text.set_text(txt["warehouse"])
    lorry_text.set_text(txt["lorry"])
    agent_text.set_text(txt["agent"])
    reward_text.set_text(txt["reward"])
    return title, wh_text, lorry_text, agent_text, reward_text


obs, state = adapter.reset()
agent_h, mixer_h = None, None
for step in range(MAX_STEPS):
    # 选动作
    with torch.no_grad():
        out = policy_net(torch.FloatTensor(obs).to(device),
                         torch.FloatTensor(state).to(device), agent_h, mixer_h)
        actions = out['q_values'].squeeze(0).argmax(dim=-1).cpu().numpy()
    next_obs, next_state, reward, done, info, rev, sc, ec = adapter.step(actions)

    # 拼装文字
    warehouse_lines = ["Warehouse inventory|Increment|Warehouse penalty"]
    storage_status = env.gather_storage_status()
    for idx, sts in enumerate(storage_status):
        # level, penalty = sts[0], level * Config.VOLUME_COEFF[idx] if idx < len(Config.VOLUME_COEFF) else 0
        level = sts[0]
        penalty = level * Config.VOLUME_COEFF[idx] if idx < len(Config.VOLUME_COEFF) else 0
        warehouse_lines.append(f"  WH{idx}: {level:6.2f}  | Penalty={penalty:6.4f}")
    lorry_lines = ["Truck load factor|Progress"]
    for name, lor in env.lorries.items():
        cargo, prog = lor.get_operation_status()
        lorry_lines.append(f"  {name}: {cargo:5.1%} | {prog:5.1%}")
    agent_lines = ["Agent action"]
    for i, act in enumerate(actions):
        agent_lines.append(f"  Agent{i}: {act}  ({ACTION_MEANING[act]})")
    reward_line = [f"Team reward = {reward:.4f}\n"
                   f"Revenue = {rev}\n"
                   f"Storage cost = {sc}\n"
                   f"Energy cost = {ec}"]

    info_cache.append({
        "warehouse": "\n".join(warehouse_lines),
        "lorry": "\n".join(lorry_lines),
        "agent": "\n".join(agent_lines),
        "reward": "\n".join(reward_line),
    })

    # 滚动隐藏状态
    with torch.no_grad():
        out = policy_net(torch.FloatTensor(obs).to(device),
                         torch.FloatTensor(state).to(device), agent_h, mixer_h)
        agent_h, mixer_h = out['agent_hiddens'], out['mixer_hiddens']
    obs, state = next_obs, next_state
    if done:
        break

# ---------------- 生成 GIF ----------------
ani = FuncAnimation(fig, update, frames=len(info_cache),
                    init_func=init, blit=True, interval=300, repeat=True)
ani.save("test_episode.gif", writer='pillow')  # 不需要 ffmpeg
plt.close()
print("已生成 test_episode.gif ，帧数：", len(info_cache))
