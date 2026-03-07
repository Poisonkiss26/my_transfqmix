import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from config.config import depth, visual_steps


class TransfQMixVisualizer:
    def __init__(self, base_save_dir, n_agents, n_actions):
        """
        Args:
            base_save_dir: config.py 中的 sub_folder
            n_agents: 智能体数量
            n_actions: 动作数量
        """
        self.base_save_dir = base_save_dir
        self.n_agents = n_agents
        self.n_actions = n_actions

        # 存储最近的数据（只保留最近几次测试的数据）
        self.action_history = defaultdict(list)
        self.q_value_history = defaultdict(list)
        self.gradient_history = defaultdict(list)
        self.mixer_weight_history = []
        self.mixer_attention_history = []
        self.policy_attention_history = []

    def setup_save_dir(self, timestep):
        """为当前测试步骤创建保存目录"""
        self.current_save_dir = os.path.join(
            self.base_save_dir,
            f'test_step_{timestep}'
        )
        self.current_save_dir = self.current_save_dir.replace('\\','/')
        os.makedirs(self.current_save_dir, exist_ok=True)
        return self.current_save_dir

    def record_test_data(self, actions, q_values, gradients=None,
                         mixer_weights=None, mixer_attn=None, policy_attn=None,
                         timestep=None):
        """记录测试数据"""
        # 清空历史数据，只保留当前测试的数据
        self.action_history.clear()
        self.q_value_history.clear()

        # 记录动作和Q值
        actions_np = actions.cpu().numpy() if torch.is_tensor(actions) else actions
        q_values_np = q_values.cpu().numpy() if torch.is_tensor(q_values) else q_values

        for agent_id in range(self.n_agents):
            self.action_history[agent_id].append(actions_np[:, agent_id])
            self.q_value_history[agent_id].append(q_values_np[:, agent_id])

        # 记录梯度
        if gradients:
            self.gradient_history.clear()
            for name, grad_norm in gradients.items():
                self.gradient_history[name].append(grad_norm)

        # 记录Mixer权重
        if mixer_weights:
            self.mixer_weight_history = mixer_weights

        # 记录注意力权重
        if mixer_attn is not None:
            self.mixer_attention_history = mixer_attn
        if policy_attn is not None:
            self.policy_attention_history = policy_attn

    def plot_gradients(self, save=True):
        """绘制梯度分布图"""
        if not self.gradient_history:
            return

        policy_net_gradients = {}
        policy_mixer_gradients = {}

        for name, gradients in self.gradient_history.items():
            if gradients:
                if name.startswith('policy_net.'):
                    layer_name = name[len('policy_net.'):]
                    policy_net_gradients[layer_name] = gradients[-1]
                elif name.startswith('policy_mixer.'):
                    layer_name = name[len('policy_mixer.'):]
                    policy_mixer_gradients[layer_name] = gradients[-1]

        # 创建2x2的子图布局，但调整尺寸为更宽更短
        fig, axes = plt.subplots(2, 2, figsize=(22, 12))

        # 设置全局标题
        fig.suptitle('Gradient - Policy Net & Mixer Net', fontsize=16, y=1.02)

        # 辅助函数：绘制水平条形图
        def plot_horizontal_bar(ax, names, grads, title, color='blue'):
            # 按梯度值排序，便于查看
            sorted_indices = np.argsort(grads)
            sorted_names = [names[i] for i in sorted_indices]
            sorted_grads = [grads[i] for i in sorted_indices]

            # 绘制水平条形图
            y_pos = np.arange(len(sorted_names))
            bars = ax.barh(y_pos, sorted_grads, color=color, alpha=0.7)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(sorted_names, fontsize=4)
            ax.set_xlabel('Gradient Norm', fontsize=10)
            ax.set_title(title, fontsize=12)
            ax.grid(True, alpha=0.3, axis='x')

            # 在每个条形上添加数值
            for i, (bar, grad) in enumerate(zip(bars, sorted_grads)):
                width = bar.get_width()
                ax.text(width * 1.01, bar.get_y() + bar.get_height() / 2.,
                        f'{grad:.2e}', ha='left', va='center', fontsize=4)

            # 添加统计信息
            mean_grad = np.mean(sorted_grads)
            stats_text = f'Mean: {mean_grad:.2e}\nLayers: {len(sorted_grads)}'
            ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
                    verticalalignment='top', fontsize=9,
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        # 1. Policy Net 梯度范数水平条形图
        if policy_net_gradients:
            policy_names = list(policy_net_gradients.keys())
            policy_grads = list(policy_net_gradients.values())
            plot_horizontal_bar(axes[0, 0], policy_names, policy_grads,
                                'Policy Net - Gradient Norms by Layer', 'blue')
        else:
            axes[0, 0].text(0.5, 0.5, 'No Policy Net Gradients',
                            ha='center', va='center', fontsize=12)
            axes[0, 0].set_title('Policy Net - Gradient Norms by Layer')

        # 2. Policy Net 梯度分布直方图
        if policy_net_gradients:
            ax2 = axes[0, 1]
            policy_grads_list = list(policy_net_gradients.values())

            ax2.hist(policy_grads_list, bins=20, alpha=0.7, edgecolor='black', log=True)
            ax2.set_title('Policy Net - Gradient Distribution', fontsize=12)
            ax2.set_xlabel('Gradient Norm (log scale)', fontsize=10)
            ax2.set_ylabel('Frequency (log scale)', fontsize=10)
            ax2.grid(True, alpha=0.3)

            # 添加统计信息
            stats_text = (f'Mean: {np.mean(policy_grads_list):.2e}\n'
                          f'Std: {np.std(policy_grads_list):.2e}\n'
                          f'Min: {np.min(policy_grads_list):.2e}\n'
                          f'Max: {np.max(policy_grads_list):.2e}')
            ax2.text(0.98, 0.98, stats_text, transform=ax2.transAxes,
                     verticalalignment='top', horizontalalignment='right', fontsize=9,
                     bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        else:
            axes[0, 1].text(0.5, 0.5, 'No Policy Net Gradients',
                            ha='center', va='center', fontsize=12)
            axes[0, 1].set_title('Policy Net - Gradient Distribution')

        # 3. Policy Mixer 梯度范数水平条形图
        if policy_mixer_gradients:
            mixer_names = list(policy_mixer_gradients.keys())
            mixer_grads = list(policy_mixer_gradients.values())
            plot_horizontal_bar(axes[1, 0], mixer_names, mixer_grads,
                                'Policy Mixer - Gradient Norms by Layer', 'orange')
        else:
            axes[1, 0].text(0.5, 0.5, 'No Policy Mixer Gradients',
                            ha='center', va='center', fontsize=12)
            axes[1, 0].set_title('Policy Mixer - Gradient Norms by Layer')

        # 4. Policy Mixer 梯度分布直方图
        if policy_mixer_gradients:
            ax4 = axes[1, 1]
            mixer_grads_list = list(policy_mixer_gradients.values())

            ax4.hist(mixer_grads_list, bins=20, alpha=0.7, edgecolor='black',
                     color='orange', log=True)
            ax4.set_title('Policy Mixer - Gradient Distribution', fontsize=12)
            ax4.set_xlabel('Gradient Norm (log scale)', fontsize=10)
            ax4.set_ylabel('Frequency (log scale)', fontsize=10)
            ax4.grid(True, alpha=0.3)

            # 添加统计信息
            stats_text = (f'Mean: {np.mean(mixer_grads_list):.2e}\n'
                          f'Std: {np.std(mixer_grads_list):.2e}\n'
                          f'Min: {np.min(mixer_grads_list):.2e}\n'
                          f'Max: {np.max(mixer_grads_list):.2e}')
            ax4.text(0.98, 0.98, stats_text, transform=ax4.transAxes,
                     verticalalignment='top', horizontalalignment='right', fontsize=9,
                     bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        plt.tight_layout()

        if save:
            plt.savefig(f'{self.current_save_dir}/gradients_horizontal.png',
                        dpi=450, bbox_inches='tight')
            plt.close()
        else:
            plt.show()

    def plot_attention_weights(self, layer_idx=0, head_idx=0, save=True):
        """绘制注意力权重热图"""
        if self.mixer_attention_history is None:
            return

        n_layers_to_plot = self.mixer_attention_history.shape[0]  # 最多绘制6层

        # 创建子图：每层两个子图（热图+直方图）
        fig, axes = plt.subplots(n_layers_to_plot, 2, figsize=(16, 4 * n_layers_to_plot))

        # 如果只有一层，确保axes是二维的
        if n_layers_to_plot == 1:
            axes = axes.reshape(1, -1)

        for layer_idx in range(n_layers_to_plot):
            # 获取当前层的注意力权重
            attn = self.mixer_attention_history[layer_idx, 0, head_idx].cpu().numpy()

            # 1. 热图 (左侧子图)
            ax1 = axes[layer_idx, 0]
            im = ax1.imshow(attn, cmap='viridis', aspect='auto')
            ax1.set_title(f'Layer {layer_idx}, Head {head_idx} - Attention Heatmap')
            ax1.set_xlabel('Key Position')
            ax1.set_ylabel('Query Position')

            # 添加颜色条
            if layer_idx == 0:
                cbar = fig.colorbar(im, ax=ax1, orientation='vertical', fraction=0.046, pad=0.04)
                cbar.ax.set_ylabel('Attention Weight', rotation=270, labelpad=15)
            else:
                fig.colorbar(im, ax=ax1, orientation='vertical', fraction=0.046, pad=0.04)

            # 2. 直方图 (右侧子图)
            ax2 = axes[layer_idx, 1]
            ax2.hist(attn.flatten(), bins=50, alpha=0.7, edgecolor='black', density=True)
            ax2.set_title(f'Layer {layer_idx}, Head {head_idx} - Attn Distribution')
            ax2.set_xlabel('Attention Weight')
            ax2.set_ylabel('Density')
            ax2.grid(True, alpha=0.3)

            # 添加统计信息
            stats_text = (f'Mean: {attn.mean():.4f}\n'
                          f'Std: {attn.std():.4f}\n'
                          f'Min: {attn.min():.4f}\n'
                          f'Max: {attn.max():.4f}')
            ax2.text(0.95, 0.95, stats_text, transform=ax2.transAxes,
                     verticalalignment='top', horizontalalignment='right',
                     bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

            # 添加正态分布参考线（如果数据大致正态）
            if attn.std() > 0:
                from scipy.stats import norm
                x = np.linspace(attn.min(), attn.max(), 100)
                pdf = norm.pdf(x, attn.mean(), attn.std())
                ax2.plot(x, pdf, 'r--', linewidth=1, alpha=0.7, label='Normal dist.')
                ax2.legend(fontsize=8)

        plt.suptitle(f'Attention Weights Analysis (First Head) - All {n_layers_to_plot} Layers',
                     fontsize=16, y=1.02)
        plt.tight_layout()

        if save:
            plt.savefig(f'{self.current_save_dir}/attention_all_layers_head{head_idx}.png',
                        dpi=150, bbox_inches='tight')
            plt.close()

    def plot_mixer_weights(self, save=True):
        """绘制Mixer权重分析"""
        if not self.mixer_weight_history:
            return

        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.flatten()

        # 绘制每个权重的直方图
        for idx, (name, weight_tensor) in enumerate(self.mixer_weight_history.items()):
            if idx >= 4:  # 最多显示4个权重
                break

            weight = weight_tensor.cpu().numpy().flatten()

            ax = axes[idx]
            ax.hist(weight, bins=30, alpha=0.7, edgecolor='black')
            ax.set_title(f'Mixer {name} Distribution')
            ax.set_xlabel('Weight Value')
            ax.set_ylabel('Frequency')
            ax.grid(True, alpha=0.3)

            # 添加统计信息
            stats_text = (f'Mean: {weight.mean():.4f}\n'
                          f'Std: {weight.std():.4f}\n'
                          f'Min: {weight.min():.4f}\n'
                          f'Max: {weight.max():.4f}')
            ax.text(0.95, 0.95, stats_text, transform=ax.transAxes,
                    verticalalignment='top', horizontalalignment='right',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        plt.suptitle('Mixer Weights Distribution')
        plt.tight_layout()

        if save:
            plt.savefig(f'{self.current_save_dir}/mixer_weights.png',
                        dpi=150, bbox_inches='tight')
            plt.close()
        else:
            plt.show()

    def plot_action_distribution(self, save=True):
        """绘制动作分布"""
        if not self.action_history:
            return

        fig, axes = plt.subplots(2, self.n_agents // 2, figsize=(20, 10))
        if self.n_agents > 1:
            axes = axes.flatten()
        else:
            axes = [axes]

        for agent_id in range(self.n_agents):
            if agent_id in self.action_history and self.action_history[agent_id]:
                actions = np.array(self.action_history[agent_id])

                ax = axes[agent_id]
                action_counts = np.bincount(actions.flatten(), minlength=self.n_actions)

                bars = ax.bar(range(self.n_actions), action_counts,
                              color=plt.cm.Set3(range(self.n_actions)))
                ax.set_title(f'Agent {agent_id} Action Distribution')
                ax.set_xlabel('Action')
                ax.set_ylabel('Count')
                ax.set_ylim(0, visual_steps)
                ax.set_xticks(range(self.n_actions))

                # 在柱状图上添加数值
                for bar, count in zip(bars, action_counts):
                    height = bar.get_height()
                    if height > 0:
                        ax.text(bar.get_x() + bar.get_width() / 2., height,
                                f'{int(count)}', ha='center', va='bottom')

        plt.suptitle('Action Distribution Across Agents')
        plt.tight_layout()

        if save:
            plt.savefig(f'{self.current_save_dir}/action_distribution.png',
                        dpi=150, bbox_inches='tight')
            plt.close()
        else:
            plt.show()

    def plot_q_value_evolution(self, agent_ids=None, save=True):
        """绘制Q值演化"""
        if not self.q_value_history:
            return

        # 确定要绘制的智能体
        if agent_ids is None:
            agent_ids = list(self.q_value_history.keys())

        # 创建子图布局
        n_agents = len(agent_ids)
        n_cols = min(4, n_agents)  # 每行最多4个子图
        n_rows = (n_agents + n_cols - 1) // n_cols  # 计算需要的行数

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))

        # 如果只有一个子图，确保axes是数组
        if n_rows == 1 and n_cols == 1:
            axes = np.array([[axes]])
        elif n_rows == 1:
            axes = axes.reshape(1, -1)
        elif n_cols == 1:
            axes = axes.reshape(-1, 1)

        # 绘制每个智能体的Q值热图
        for idx, agent_id in enumerate(agent_ids):
            if agent_id in self.q_value_history and self.q_value_history[agent_id]:
                # 获取Q值数据 (steps, actions) -> (20, 5)
                q_values = np.array(self.q_value_history[agent_id][0])

                # 计算行和列索引
                row_idx = idx // n_cols
                col_idx = idx % n_cols

                # 创建热图数据：需要转置，使行为动作，列为步数
                # q_values 形状: (steps, actions) -> 转置为 (actions, steps)
                heatmap_data = q_values  # 现在形状为 (5, 20)

                # 创建热图
                ax = axes[row_idx, col_idx]
                im = ax.imshow(heatmap_data, cmap='viridis', aspect='auto')

                # 设置坐标轴
                ax.set_title(f'Agent {agent_id} Q-Values')
                ax.set_ylabel('Step')
                ax.set_xlabel('Action')

                # 设置y轴刻度（步数，整数）
                steps = np.arange(q_values.shape[0])
                ax.set_yticks(steps)
                ax.set_yticklabels([str(int(s)) for s in steps], rotation=0)

                # 设置x轴刻度（动作）
                actions = np.arange(self.n_actions)
                ax.set_xticks(actions)
                ax.set_xticklabels([str(int(a)) for a in actions])

                # # 在热图上添加数值（可选，如果数据不多可以显示）
                # if q_values.shape[0] <= 20 and self.n_actions <= 10:
                #     for i in range(self.n_actions):
                #         for j in range(q_values.shape[0]):
                #             # 显示两位小数
                #             text = ax.text(j, i, f'{heatmap_data[i, j]:.2f}',
                #                            ha="center", va="center",
                #                            color="w", fontsize=8)

                # 添加颜色条
                plt.colorbar(im, ax=ax, orientation='vertical',
                             fraction=0.046, pad=0.04, label='Q-Value')

        # # 隐藏多余的子图
        # for idx in range(n_agents, n_rows * n_cols):
        #     row_idx = idx // n_cols
        #     col_idx = idx % n_cols
        #     axes[row_idx, col_idx].axis('off')

        plt.suptitle(f'Q-Value Heatmaps (Steps: {q_values.shape[0]}, Actions: {self.n_actions})',
                     fontsize=14, y=1.02)
        plt.tight_layout()

        if save:
            plt.savefig(f'{self.current_save_dir}/q_value_evolution_heatmap.png',
                        dpi=150, bbox_inches='tight')
            plt.close()
        else:
            plt.show()

    def generate_all_plots(self, timestep):
        """生成所有可视化图表"""
        # 设置保存目录
        self.setup_save_dir(timestep)

        # print(f"Generating visualizations for timestep {timestep}...")
        # print(f"Saving to: {self.current_save_dir}")

        # 生成所有图表
        self.plot_gradients(save=True)
        self.plot_attention_weights(save=True)
        self.plot_mixer_weights(save=True)
        self.plot_action_distribution(save=True)
        self.plot_q_value_evolution(save=True)
        self.plot_policy_attention(save=True)
        # 生成汇总报告
        self.generate_summary_report(timestep)

    def generate_summary_report(self, timestep):
        """生成汇总报告"""
        report_lines = [
            '\n' + "=" * 60,
            f"TransfQMix Visualization Summary - Timestep {timestep}",
        ]

        # 动作分布摘要
        if self.action_history:
            report_lines.append("\nAction Distribution Summary:")
            for agent_id in range(self.n_agents):
                if agent_id in self.action_history and self.action_history[agent_id]:
                    actions = np.array(self.action_history[agent_id])
                    unique_actions = np.unique(actions)
                    report_lines.append(f"  Agent {agent_id}: {len(unique_actions)} unique actions")

        # 梯度摘要
        if self.gradient_history:
            report_lines.append("\nGradient Summary:")
            grad_norms = []
            for name, gradients in self.gradient_history.items():
                if gradients:
                    grad_norms.append(gradients[-1])

            if grad_norms:
                report_lines.append(f"  Min gradient norm: {min(grad_norms):.2e}")
                report_lines.append(f"  Max gradient norm: {max(grad_norms):.2e}")
                report_lines.append(f"  Mean gradient norm: {np.mean(grad_norms):.2e}")

        report_lines.append("\n" + "=" * 60)

        report = "\n".join(report_lines)
        # 保存报告
        with open(f'{self.current_save_dir}/summary_report.txt', 'w') as f:
            f.write(report)
        # print(report)
        return report

    def plot_policy_attention(self, save=True):
        """绘制Policy网络每个智能体每层注意力权重 - 8行6列布局，共享colorbar"""
        if self.policy_attention_history is None or len(self.policy_attention_history)==0:
            return

        n_agents = self.policy_attention_history.shape[1]  # 8
        n_layers = self.policy_attention_history.shape[0]

        # 创建图形，右侧预留空间给colorbar
        fig = plt.figure(figsize=(9 * n_layers, 9 * n_agents))

        # 创建grid: 8行n_layer列的子图 + 右侧1列给colorbar
        gs = fig.add_gridspec(n_agents, n_layers + 1, width_ratios=[1] * n_layers + [0.05],
                              hspace=0.15, wspace=0.15)

        axes = [[fig.add_subplot(gs[i, j]) for j in range(n_layers)] for i in range(n_agents)]

        # 计算全局min/max用于统一color scale
        all_attns = []
        for agent_id in range(n_agents):
            attn_data = self.policy_attention_history[:, agent_id]
            for layer_idx in range(n_layers):
                attn = torch.mean(attn_data[layer_idx],dim=0)
                if torch.is_tensor(attn):
                    attn = attn.cpu().numpy()
                all_attns.append(attn)
        vmin = min(a.min() for a in all_attns)
        vmax = max(a.max() for a in all_attns)

        # 绘制48张热图
        for agent_id in range(n_agents):
            attn_data = self.policy_attention_history[:, agent_id]

            for layer_idx in range(n_layers):
                ax = axes[agent_id][layer_idx]

                attn = torch.mean(attn_data[layer_idx],dim=0)
                if torch.is_tensor(attn):
                    attn = attn.cpu().numpy()

                # 使用统一的vmin/vmax
                im = ax.imshow(attn, cmap='viridis', aspect='auto', vmin=vmin, vmax=vmax)

                # 标题：第一行显示层号，第一列显示agent号
                if agent_id == 0:
                    ax.set_title(f'Layer {layer_idx}', fontsize=11, fontweight='bold')
                if layer_idx == 0:
                    ax.set_ylabel(f'Agent {agent_id}', fontsize=11, fontweight='bold')

                ax.set_xticks([])
                ax.set_yticks([])

        # 在右侧添加共享的colorbar
        cbar_ax = fig.add_subplot(gs[:, -1])
        cbar = fig.colorbar(im, cax=cbar_ax)
        cbar.set_label('Attention Weight', rotation=270, labelpad=20, fontsize=12)
        cbar.ax.tick_params(labelsize=10)

        plt.suptitle('Policy Network Attention Weights (8 Agents × 6 Layers)',
                     fontsize=16, y=0.998)

        if save:
            plt.savefig(f'{self.current_save_dir}/policy_attention_heads_means.png',
                        dpi=200, bbox_inches='tight', facecolor='white')
            plt.close()
        else:
            plt.show()
