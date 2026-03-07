import numpy as np
import torch
from Factory.config import Config
from Factory.environment.multi_factory_env import MultiFactoryEnv
from adapter import MultiFactoryAdapter

class ActionHoldingAdapter:
    """
    动作保持适配器
    将动作扩展为(生产速率, 保持步数)的元组形式
    生产速率: 0-4 (对应Config.PRODUCTION_RATES中的5个速率)
    保持步数: 0-2 (对应1, 5, 10步)
    """

    def __init__(self, env, reward_detail=False):
        self.env = env
        self.inner_adapter = MultiFactoryAdapter(env, reward_detail)

        self.num_agents = self.inner_adapter.num_agents
        self.reward_detail = reward_detail

        # 动作保持相关参数
        self.hold_step_options = [1, 5, 10]  # 保持步数选项
        self.current_actions = None  # 当前正在执行的动作(生产速率)
        self.hold_counters = None  # 每个agent剩余的保持步数
        self.action_history = []  # 动作历史记录

        # 新的动作空间定义
        # 每个agent的动作是(rate_idx, hold_idx)的元组
        self.action_rate_dim = len(Config.PRODUCTION_RATES)  # 5
        self.action_hold_dim = len(self.hold_step_options)  # 3

        # 用于获取原始环境的属性
        self.obs_entities = self.inner_adapter.obs_entities
        self.obs_features = self.inner_adapter.obs_features
        self.state_entities = self.inner_adapter.state_entities
        self.state_features = self.inner_adapter.state_features

        # 原始动作维度(仅用于兼容性)
        self.action_dim = self.action_rate_dim

    def reset(self):
        """重置环境"""
        obs, state = self.inner_adapter.reset()

        # 初始化动作保持状态
        self.current_actions = [0] * self.num_agents  # 初始动作为0
        self.hold_counters = [0] * self.num_agents  # 初始保持计数器为0
        self.action_history = []  # 清空动作历史

        return obs, state

    def step(self, actions, detail=False):
        """
        执行一步动作

        Args:
            actions: 形状为[num_agents, 2]的数组，每行是[rate_idx, hold_idx]
            detail: 是否返回详细奖励信息

        Returns:
            obs, state, reward, done, info [, 详细奖励信息]
        """
        # 转换动作格式
        env_actions = []
        new_actions_info = []  # 记录哪些agent执行了新动作

        for i in range(self.num_agents):
            # 解析动作
            if isinstance(actions[i], torch.Tensor):
                rate_idx = actions[i][0].item() if actions[i].dim() > 0 else actions[i].item()
                hold_idx = actions[i][1].item() if actions[i].dim() > 0 and len(actions[i]) > 1 else 0
            elif isinstance(actions[i], (list, tuple, np.ndarray)):
                rate_idx = int(actions[i][0])
                hold_idx = int(actions[i][1]) if len(actions[i]) > 1 else 0
            else:
                # 如果是标量，假设只提供了rate_idx
                rate_idx = int(actions[i])
                hold_idx = 0

            # 确保索引在有效范围内
            rate_idx = max(0, min(rate_idx, self.action_rate_dim - 1))
            hold_idx = max(0, min(hold_idx, self.action_hold_dim - 1))

            # 检查是否需要执行新动作
            if self.hold_counters[i] <= 0:
                # 执行新动作
                self.current_actions[i] = rate_idx
                self.hold_counters[i] = self.hold_step_options[hold_idx]
                new_actions_info.append((i, rate_idx, hold_idx, self.hold_counters[i]))

            # 减少保持计数器
            self.hold_counters[i] -= 1

            # 添加到环境动作列表
            env_actions.append(self.current_actions[i])

        # 记录动作历史
        self.action_history.append({
            'env_actions': env_actions.copy(),
            'new_actions': new_actions_info.copy()
        })

        # 调用内部适配器的step方法
        if not detail:
            obs, state, reward, done, info = self.inner_adapter.step(torch.tensor(env_actions), detail)
            return obs, state, reward, done, info
        else:
            obs, state, reward, done, info, rev, sc, ec = self.inner_adapter.step(torch.tensor(env_actions), detail)
            return obs, state, reward, done, info, rev, sc, ec

    def get_avail_actions(self):
        """获取可用动作掩码"""
        # 对于动作保持适配器，所有动作组合都是可用的
        return np.ones((self.num_agents, 2), dtype=int)

    def get_action_mask(self):
        """
        获取动作掩码（可选）
        可以用于实现某些约束，如特定状态下不允许某些动作
        """
        mask = np.ones((self.num_agents, 2, 1), dtype=int)  # 形状: [num_agents, 动作类型数, 1]
        return mask

    def get_hold_info(self):
        """获取当前保持状态信息"""
        return {
            'current_actions': self.current_actions.copy(),
            'hold_counters': self.hold_counters.copy(),
            'action_history': self.action_history.copy()
        }

    def format_actions_for_policy(self, raw_actions):
        """
        将原始策略输出格式化为动作保持格式

        Args:
            raw_actions: 策略网络的原始输出，可能是各种格式

        Returns:
            格式化为[num_agents, 2]的动作数组
        """
        formatted_actions = np.zeros((self.num_agents, 2), dtype=int)

        for i in range(self.num_agents):
            if isinstance(raw_actions[i], torch.Tensor):
                # 假设策略输出的是每个动作类型的概率分布
                if raw_actions[i].dim() > 1 and raw_actions[i].shape[0] == 2:
                    # 形状为[2, n]的情况
                    rate_probs = raw_actions[i][0]
                    hold_probs = raw_actions[i][1]
                    rate_idx = torch.argmax(rate_probs).item()
                    hold_idx = torch.argmax(hold_probs).item()
                else:
                    # 展平的情况
                    rate_idx = torch.argmax(raw_actions[i][:self.action_rate_dim]).item()
                    hold_idx = torch.argmax(raw_actions[i][self.action_rate_dim:]).item()
            elif isinstance(raw_actions[i], (list, tuple, np.ndarray)):
                if len(raw_actions[i]) == 2:
                    rate_idx = int(raw_actions[i][0])
                    hold_idx = int(raw_actions[i][1])
                else:
                    # 尝试从展平数组中解析
                    rate_idx = int(raw_actions[i][0] if raw_actions[i][0] < self.action_rate_dim else 0)
                    hold_idx = int(raw_actions[i][1] if len(raw_actions[i]) > 1 else 0)
            else:
                # 标量情况，只设置rate_idx，hold_idx设为默认值
                rate_idx = int(raw_actions[i])
                hold_idx = 0

            formatted_actions[i] = [rate_idx, hold_idx]

        return formatted_actions

    def get_extended_action_space(self):
        """获取扩展的动作空间信息"""
        return {
            'rate_dim': self.action_rate_dim,
            'hold_dim': self.action_hold_dim,
            'hold_options': self.hold_step_options,
            'total_actions': self.action_rate_dim * self.action_hold_dim
        }

    def _format_obs(self, obs_list):
        """兼容性方法：格式化观测"""
        return self.inner_adapter._format_obs(obs_list)

    def _get_state(self):
        """兼容性方法：获取状态"""
        return self.inner_adapter._get_state()


class SimplifiedActionHoldingAdapter(ActionHoldingAdapter):
    """
    简化的动作保持适配器
    假设策略网络直接输出格式正确的动作
    """

    def step(self, actions, detail=False):
        """
        简化的step方法，假设actions已经是正确的格式

        Args:
            actions: 形状为[num_agents, 2]的numpy数组或张量
            detail: 是否返回详细奖励信息
        """
        # 确保actions是numpy数组
        if isinstance(actions, torch.Tensor):
            actions = actions.cpu().numpy()

        # 调用父类的step方法
        return super().step(actions, detail)


if __name__ == '__main__':
    # 测试代码
    env = MultiFactoryEnv()

    # 创建动作保持适配器
    adapter = ActionHoldingAdapter(env)

    # 重置环境
    obs, state = adapter.reset()
    print(f"观测形状: {obs.shape}")
    print(f"状态形状: {state.shape}")
    print(f"Agent数量: {adapter.num_agents}")
    print(f"动作空间: {adapter.get_extended_action_space()}")

    # 测试步进
    num_steps = 3
    for step in range(num_steps):
        # 生成随机动作
        actions = np.random.randint(0, 5, (adapter.num_agents, 2))
        actions[:, 1] = np.random.randint(0, 3, adapter.num_agents)  # hold_idx

        print(f"\nStep {step + 1}:")
        print(f"输入动作: {actions}")

        # 执行一步
        obs, state, reward, done, info = adapter.step(actions)

        # 获取保持信息
        hold_info = adapter.get_hold_info()
        print(f"当前动作: {hold_info['current_actions']}")
        print(f"保持计数器: {hold_info['hold_counters']}")
        print(f"奖励: {reward}")