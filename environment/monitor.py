import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from collections import defaultdict

class EnvironmentMonitor:
    """环境状态监控器，记录并可视化多工厂生产环境的全流程状态"""

    def __init__(self):
        self.history = {
            'steps': [],
            'machine_actions': defaultdict(list),  # {machine_name: [action_history]}
            'warehouse_storage': defaultdict(list),  # {warehouse_name: [storage_history]}
            'warehouse_full': defaultdict(list),  # {warehouse_name: [is_full_history]}
            'lorry_transport_start': defaultdict(list),  # {lorry_name: [start_times]}
            'lorry_status': defaultdict(list),  # {lorry_name: [(cargo, progress)]}
            'ec_weight': [],
            'machine_breakdowns': defaultdict(list),
            'rewards': {'revenue': [], 'storage_cost': [], 'energy_cost': [], 'total': []}
        }
        self.current_step = 0

        # 定义需要忽略的仓库（不产生存储成本的仓库）
        self.ignored_warehouses = {
            # 原材料仓库（无限容量，不在监控列表中）
            'in_warehouse_1', 'in_warehouse_2', 'in_warehouse_3', 'in_warehouse_4',
            # 最终产品仓库（VOLUME_COEFF=0，不计入存储成本）
            'out_warehouse_1-2-3', 'out_warehouse_2-3-4'
        }

        # 定义关键监控仓库（产生存储成本且对系统性能重要）
        self.critical_warehouses = [
            'export_warehouse_1',
            'import_warehouse_1', 'out_warehouse_2', 'export_warehouse_2', 'export_warehouse_1-2',
            'out_warehouse_3a', 'out_warehouse_3b', 'import_warehouse_1-2', 'import_warehouse_2',
            'export_warehouse_2-3',
            'out_warehouse_4', 'import_warehouse_2-3'
        ]

    def record_step(self, step, actions, factories, lorries, reward_info,t_env=0):
        """记录单步状态"""
        self.current_step = step
        self.history['steps'].append(step)

        # 记录机器动作
        action_idx = 0
        for f_name in factories:
            factory = factories[f_name]
            for m_name in factory.machines:
                machine = factory.machines[m_name]
                self.history['machine_actions'][m_name].append(actions[action_idx])
                action_idx += 1

        # 记录仓库状态（过滤不产生存储成本的仓库）
        for f_name in factories:
            factory = factories[f_name]
            for w_name in factory.warehouses:
                if w_name in self.ignored_warehouses:
                    continue  # 跳过不产生存储成本的仓库

                warehouse = factory.warehouses[w_name]
                storage_level = warehouse.storage.level
                capacity = warehouse.storage.capacity
                self.history['warehouse_storage'][w_name].append(storage_level)
                # 95%容量视为满
                self.history['warehouse_full'][w_name].append(storage_level >= capacity*0.99)

        # 记录卡车状态
        for l_name, lorry in lorries.items():
            status = lorry.get_operation_status()
            self.history['lorry_status'][l_name].append({
                'cargo': status[0] * lorry.capacity,  # 实际货物量
                'progress': status[1],  # 运输进度
                'in_transport': lorry.in_operation()
            })
            # 检测运输开始（从空闲变为运输中）
            if len(self.history['lorry_status'][l_name]) > 1:
                prev = self.history['lorry_status'][l_name][-2]
                curr = self.history['lorry_status'][l_name][-1]
                if not prev['in_transport'] and curr['in_transport']:
                    self.history['lorry_transport_start'][l_name].append(step)
        ec_weight = self._compute_ec_weight(t_env=t_env)
        self.history['ec_weight'].append(ec_weight)
        # 记录奖励
        self.history['rewards']['revenue'].append(reward_info['rev'])
        self.history['rewards']['storage_cost'].append(reward_info['sc'])
        self.history['rewards']['energy_cost'].append(reward_info['ec'])
        self.history['rewards']['total'].append(reward_info['total'])
    def _compute_ec_weight(self, t_env):
        """计算动态 EC 权重"""
        base_weight = 2.0
        max_weight = 10.0
        start_t = 600000
        end_t = 800000

        if t_env <= start_t:
            return base_weight
        elif t_env >= end_t:
            return max_weight
        else:
            # 线性插值
            progress = (t_env - start_t) / (end_t - start_t)
            return base_weight + progress * (max_weight - base_weight)
    def visualize(self, save_path=None):
        """生成全流程可视化图表"""
        fig = plt.figure(figsize=(20, 32))  # 增加高度
        gs = GridSpec(8, 2, figure=fig, hspace=0.4, wspace=0.3)  # 8行

        # ... 原有子图 0-4 不变 ...
        # 1. 机器动作历史热力图
        ax1 = fig.add_subplot(gs[0, :])
        self._plot_machine_actions(ax1)

        # 2. 关键仓库储量变化
        ax2 = fig.add_subplot(gs[1, 0])
        self._plot_warehouse_storage(ax2)

        # 3. 所有仓库储量热力图
        ax3 = fig.add_subplot(gs[1, 1])
        self._plot_warehouse_heatmap(ax3)

        # 4. 卡车运输状态
        ax4 = fig.add_subplot(gs[2, 0])
        self._plot_lorry_status(ax4)

        # 5. 卡车运输事件时间线
        ax5 = fig.add_subplot(gs[2, 1])
        self._plot_lorry_timeline(ax5)

        # 6. 仓库满状态指示器
        ax6 = fig.add_subplot(gs[3, 0])
        self._plot_warehouse_full_indicator(ax6)

        # 7-10. 奖励分解 - 四个独立子图
        self._plot_rewards_separate(fig, gs[3, 1], gs[4, 0], gs[4, 1], gs[5, 0])

        # 12. 卡车运输进度（新增）
        ax12 = fig.add_subplot(gs[5, 1])
        self._plot_lorry_progress(ax12)

        # 13. 卡车运输状态时间线（新增，替代原有的timeline）
        ax13 = fig.add_subplot(gs[6, 0])
        self._plot_lorry_state_timeline(ax13)

        # ec权重曲线
        ax14 = fig.add_subplot(gs[6, 1])
        self._plot_breakdowns(ax14)

        # 14. 系统总览仪表盘
        ax15 = fig.add_subplot(gs[7, :])
        self._plot_dashboard(ax15)

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            # print(f"Visualization saved to {save_path}")

        # plt.show()
        plt.close(fig)
        return fig

    def _plot_ec_weight(self, ax):
        """绘制 EC 权重课程学习曲线"""
        steps = self.history['steps']
        weights = self.history['ec_weight']

        # 绘制权重曲线
        ax.plot(steps, weights, color='purple', linewidth=2.5, label='EC Weight')
        ax.fill_between(steps, weights, alpha=0.3, color='purple')

        # 标记关键阶段
        ax.axhline(y=2, color='green', linestyle='--', alpha=0.5, label='Base (2.0)')
        ax.axhline(y=10, color='red', linestyle='--', alpha=0.5, label='Max (10.0)')

        # 如果数据跨越课程学习阶段，标记区域
        # if max(steps) > 700000:
        #     ax.axvline(x=700000, color='orange', linestyle=':', alpha=0.7, label='Curriculum Start')
        # if max(steps) > 900000:
        #     ax.axvline(x=900000, color='red', linestyle=':', alpha=0.7, label='Curriculum End')

        # 标注当前值
        if weights:
            current_weight = weights[-1]
            ax.text(0.98, 0.95, f'Current: {current_weight:.2f}',
                    transform=ax.transAxes, fontsize=10,
                    verticalalignment='top', horizontalalignment='right',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        ax.set_xlabel('Decision Step', fontsize=10)
        ax.set_ylabel('EC Weight', fontsize=10)
        ax.set_title('Energy Cost Weight (Curriculum Learning)\n2.0 → 10.0',
                     fontsize=12, fontweight='bold', color='purple')
        ax.legend(loc='lower right', fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 12)

    def _plot_machine_actions(self, ax):
        """绘制机器动作历史热力图"""
        machines = list(self.history['machine_actions'].keys())
        n_machines = len(machines)
        n_steps = len(self.history['steps'])

        action_matrix = np.zeros((n_machines, n_steps))
        for i, m_name in enumerate(machines):
            actions = self.history['machine_actions'][m_name]
            action_matrix[i, :len(actions)] = actions

        im = ax.imshow(action_matrix, aspect='auto', cmap='YlOrRd',
                       interpolation='nearest', vmin=0, vmax=4)
        ax.set_yticks(range(n_machines))
        ax.set_yticklabels(machines, fontsize=8)
        ax.set_xlabel('Decision Step')
        ax.set_title('Machine Production Rate Actions (0-4: Low-High)', fontsize=12, fontweight='bold')
        plt.colorbar(im, ax=ax, label='Action Level')

        # 添加网格线
        ax.set_xticks(np.arange(0, n_steps, 50), minor=False)
        ax.grid(True, alpha=0.3)

    def _plot_warehouse_storage(self, ax):
        """绘制关键仓库储量变化曲线"""
        colors = plt.cm.tab10(np.linspace(0, 1, len(self.critical_warehouses)))

        for i, wh_name in enumerate(self.critical_warehouses):
            if wh_name in self.history['warehouse_storage']:
                data = self.history['warehouse_storage'][wh_name]
                ax.plot(self.history['steps'][:len(data)], data,
                        label=wh_name, color=colors[i], linewidth=2)

        ax.axhline(y=100, color='r', linestyle='--', alpha=0.5, label='Capacity')
        ax.set_xlabel('Decision Step')
        ax.set_ylabel('Storage Level')
        ax.set_title('Critical Warehouses Storage Level (Cost-Causing)', fontsize=12, fontweight='bold')
        ax.legend(loc='upper left', fontsize=8)
        ax.grid(True, alpha=0.3)

    def _plot_warehouse_heatmap(self, ax):
        """绘制所有监控仓库储量热力图"""
        warehouses = list(self.history['warehouse_storage'].keys())
        n_wh = len(warehouses)
        n_steps = len(self.history['steps'])

        if n_wh == 0:
            ax.text(0.5, 0.5, 'No Monitored Warehouses', ha='center', va='center', transform=ax.transAxes)
            return

        storage_matrix = np.zeros((n_wh, n_steps))
        for i, w_name in enumerate(warehouses):
            data = self.history['warehouse_storage'][w_name]
            storage_matrix[i, :len(data)] = data

        # 归一化到0-1
        storage_matrix = storage_matrix / 100.0

        im = ax.imshow(storage_matrix, aspect='auto', cmap='RdYlGn_r',
                       interpolation='nearest', vmin=0, vmax=1)
        ax.set_yticks(range(n_wh))
        ax.set_yticklabels(warehouses, fontsize=7)
        ax.set_xlabel('Decision Step')
        ax.set_title('Monitored Warehouses Storage Heatmap (Green=Empty, Red=Full)', fontsize=12, fontweight='bold')
        plt.colorbar(im, ax=ax, label='Storage Ratio')

    def _plot_lorry_status(self, ax):
        """绘制卡车运输状态"""
        lorries = list(self.history['lorry_status'].keys())

        for i, l_name in enumerate(lorries):
            status_history = self.history['lorry_status'][l_name]
            steps = range(len(status_history))

            cargo = [s['cargo'] for s in status_history]

            ax.plot(steps, cargo, label=f'{l_name}', linewidth=2)

        ax.set_xlabel('Decision Step')
        ax.set_ylabel('Cargo Amount')
        ax.set_title('Lorry Cargo Load Over Time', fontsize=12, fontweight='bold')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)

    def _plot_lorry_timeline(self, ax):
        """绘制卡车运输事件时间线"""
        lorries = list(self.history['lorry_transport_start'].keys())
        colors = plt.cm.Set2(np.linspace(0, 1, len(lorries)))

        for i, l_name in enumerate(lorries):
            start_times = self.history['lorry_transport_start'][l_name]
            if start_times:
                y_pos = [i] * len(start_times)
                ax.scatter(start_times, y_pos, c=[colors[i]], s=100, marker='>', label=l_name)

        ax.set_yticks(range(len(lorries)))
        ax.set_yticklabels(lorries)
        ax.set_xlabel('Decision Step')
        ax.set_title('Lorry Transport Start Events', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        ax.set_ylim(-0.5, len(lorries) - 0.5)

    def _plot_warehouse_full_indicator(self, ax):
        """绘制仓库满状态指示器"""
        warehouses = list(self.history['warehouse_full'].keys())
        n_wh = len(warehouses)
        n_steps = len(self.history['steps'])

        if n_wh == 0:
            ax.text(0.5, 0.5, 'No Monitored Warehouses', ha='center', va='center', transform=ax.transAxes)
            return

        full_matrix = np.zeros((n_wh, n_steps))
        for i, w_name in enumerate(warehouses):
            data = self.history['warehouse_full'][w_name]
            full_matrix[i, :len(data)] = data

        # 使用红色表示满，白色表示未满
        colors = ['white', 'red']
        cmap = plt.matplotlib.colors.ListedColormap(colors)

        im = ax.imshow(full_matrix, aspect='auto', cmap=cmap, interpolation='nearest')
        ax.set_yticks(range(n_wh))
        ax.set_yticklabels(warehouses, fontsize=7)
        ax.set_xlabel('Decision Step')
        ax.set_title('Warehouse Full Status (Red=Full)', fontsize=12, fontweight='bold')

        # 添加图例
        legend_elements = [mpatches.Patch(facecolor='red', label='Full'),
                           mpatches.Patch(facecolor='white', label='Not Full')]
        ax.legend(handles=legend_elements, loc='upper right')

    def _plot_rewards_separate(self, fig, *axes_positions):
        """绘制奖励分解 - 四个独立子图"""
        steps = self.history['steps']
        colors = {'revenue': 'green', 'storage_cost': 'orange',
                  'energy_cost': 'red', 'total': 'blue'}
        titles = {
            'revenue': 'Revenue',
            'storage_cost': 'Storage Cost (Penalty for Full Warehouses)',
            'energy_cost': 'Energy Cost (Penalty for Idle Capacity)',
            'total': 'Total Reward (Scaled ×0.01)'
        }

        keys = ['revenue', 'storage_cost', 'energy_cost', 'total']

        for i, (key, gs_pos) in enumerate(zip(keys, axes_positions)):
            ax = fig.add_subplot(gs_pos)
            data = self.history['rewards'][key]

            ax.plot(steps, data, color=colors[key], linewidth=1.5, alpha=0.8)
            ax.fill_between(steps, data, alpha=0.3, color=colors[key])

            ax.set_ylabel('Value', fontsize=9)
            ax.set_title(titles[key], fontsize=10, fontweight='bold', color=colors[key])
            ax.grid(True, alpha=0.3)

            # 只在最后一个子图显示x轴标签
            if i == 3:
                ax.set_xlabel('Decision Step', fontsize=9)

            # 添加统计信息
            mean_val = np.mean(data)
            ax.axhline(y=mean_val, color='black', linestyle='--',
                       alpha=0.5, linewidth=1)
            ax.text(0.02, 0.95, f'Mean: {mean_val:.1f}', transform=ax.transAxes,
                    fontsize=8, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))

    def _plot_lorry_cargo(self, ax):
        """绘制卡车载货量（从原_plot_lorry_status重命名）"""
        lorries = list(self.history['lorry_status'].keys())
        colors = plt.cm.tab10(np.linspace(0, 1, len(lorries)))

        for i, l_name in enumerate(lorries):
            status_history = self.history['lorry_status'][l_name]
            steps = range(len(status_history))

            cargo = [s['cargo'] for s in status_history]

            ax.plot(steps, cargo, label=f'{l_name}', color=colors[i], linewidth=2, drawstyle='steps-post')
            ax.scatter(steps[::10], cargo[::10], color=colors[i], s=10, alpha=0.5)  # 每10步标记一个点

        ax.set_xlabel('Decision Step')
        ax.set_ylabel('Cargo Amount')
        ax.set_title('Lorry Cargo Load Over Time', fontsize=12, fontweight='bold')
        ax.legend(loc='best', fontsize=8)
        ax.grid(True, alpha=0.3)

    def _plot_lorry_progress(self, ax):
        """绘制卡车运输进度（0=起点, 1=终点）"""
        lorries = list(self.history['lorry_status'].keys())
        colors = plt.cm.tab10(np.linspace(0, 1, len(lorries)))

        for i, l_name in enumerate(lorries):
            status_history = self.history['lorry_status'][l_name]
            steps = range(len(status_history))

            progress = [s['progress'] for s in status_history]
            in_transport = [s['in_transport'] for s in status_history]

            # 绘制进度线
            ax.plot(steps, progress, label=f'{l_name}', color=colors[i],
                    linewidth=2, drawstyle='steps-post', alpha=0.7)

            # 标记运输中的点（progress在0-1之间且in_transport）
            transport_mask = [t and 0 < p < 1 for t, p in zip(in_transport, progress)]
            transport_steps = [j for j, m in enumerate(transport_mask) if m]
            transport_progress = [progress[j] for j in transport_steps]

            if transport_steps:
                ax.scatter(transport_steps, transport_progress, color=colors[i],
                           s=15, alpha=0.6, zorder=5)

        ax.axhline(y=0, color='gray', linestyle='--', alpha=0.3, label='Start')
        ax.axhline(y=1, color='green', linestyle='--', alpha=0.3, label='End')
        ax.set_xlabel('Decision Step')
        ax.set_ylabel('Transport Progress')
        ax.set_title('Lorry Transport Progress\n(0=Start, 1=End, Dots=In Transit)',
                     fontsize=12, fontweight='bold')
        ax.legend(loc='best', fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(-0.1, 1.1)

    def _plot_lorry_state_timeline(self, ax):
        """绘制卡车运输状态时间线（改进版，更清晰）"""
        lorries = list(self.history['lorry_status'].keys())
        colors = plt.cm.Set2(np.linspace(0, 1, len(lorries)))

        for i, l_name in enumerate(lorries):
            status_history = self.history['lorry_status'][l_name]
            steps = range(len(status_history))

            # 状态编码：0=空闲(等待装货), 1=运输中, 2=等待卸货(已到终点)
            states = []
            for s in status_history:
                if not s['in_transport'] and s['cargo'] == 0:
                    states.append(0)  # 空闲，在起点等待
                elif s['in_transport'] and s['progress'] < 1:
                    states.append(1)  # 运输中
                elif s['in_transport'] and s['progress'] >= 1:
                    states.append(2)  # 已到终点，等待卸货
                else:
                    states.append(0)  # 其他情况视为空闲

            # 绘制状态带
            for state_val, color, label in [(0, 'lightgray', 'Idle'),
                                            (1, colors[i], 'Transporting'),
                                            (2, 'red', 'Waiting Unload')]:
                mask = [s == state_val for s in states]
                if any(mask):
                    ax.fill_between(steps, i - 0.3, i + 0.3,
                                    where=mask, color=color, alpha=0.8,
                                    label=f'{l_name}: {label}' if state_val == 1 else "")

        ax.set_yticks(range(len(lorries)))
        ax.set_yticklabels(lorries)
        ax.set_xlabel('Decision Step')
        ax.set_title('Lorry State Timeline\n(Gray=Idle, Colored=Transporting, Red=Waiting to Unload)',
                     fontsize=12, fontweight='bold')
        ax.set_ylim(-0.5, len(lorries) - 0.5)
        ax.grid(True, alpha=0.3, axis='x')
    def _plot_dashboard(self, ax):
        """绘制系统总览仪表盘"""
        ax.axis('off')

        # 计算统计信息
        total_steps = len(self.history['steps'])
        total_transport_events = sum(len(v) for v in self.history['lorry_transport_start'].values())
        avg_action = np.mean([np.mean(v) for v in self.history['machine_actions'].values()])

        # 检测瓶颈
        full_events = sum(sum(v) for v in self.history['warehouse_full'].values())

        # 计算各奖励总和
        total_revenue = sum(self.history['rewards']['revenue'])
        total_sc = sum(self.history['rewards']['storage_cost'])
        total_ec = sum(self.history['rewards']['energy_cost'])
        total_reward = sum(self.history['rewards']['total'])

        dashboard_text = f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    MULTI-FACTORY PRODUCTION DASHBOARD                        ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  EPISODE STATISTICS                                                            ║
║  ─────────────────                                                             ║
║  Total Steps: {total_steps:<4}                    Total Transport Events: {total_transport_events:<4}        ║
║  Avg Machine Action Level: {avg_action:.2f}           Warehouse Full Events: {full_events:<4}         ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  REWARD SUMMARY                                                                ║
║  ──────────────                                                                ║
║  Total Revenue:      {total_revenue:>10.2f}                                     ║
║  Total Storage Cost: {total_sc:>10.2f}                                     ║
║  Total Energy Cost:  {total_ec:>10.2f}                                     ║
║  ─────────────────                                                             ║
║  NET REWARD:         {total_reward:>10.2f}                                     ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  SYSTEM CONFIG: {len(self.history['machine_actions']):>2} Machines | {len(self.history['warehouse_storage']):>2} Monitored WH | {len(self.history['lorry_status']):>2} Lorries     ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  TOP BOTTLENECKS (Most Full Events):                                           ║
"""

        # 找出最频繁的满仓库
        full_counts = {k: sum(v) for k, v in self.history['warehouse_full'].items()}
        top_bottlenecks = sorted(full_counts.items(), key=lambda x: x[1], reverse=True)[:3]

        for wh, count in top_bottlenecks:
            dashboard_text += f"║    • {wh:<25}: {count:>3} times                              ║\n"

        # 补充空行保持对齐
        for _ in range(3 - len(top_bottlenecks)):
            dashboard_text += "║                                                                                ║\n"

        dashboard_text += "╚══════════════════════════════════════════════════════════════════════════════╝"

        ax.text(0.5, 0.5, dashboard_text, transform=ax.transAxes, fontsize=9,
                verticalalignment='center', horizontalalignment='center',
                fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))

    def _plot_breakdowns(self, ax):
        """可视化机器随机停摆的热力图"""
        machine_names = list(self.history['machine_breakdowns'].keys())
        if not machine_names: return
        
        # 确保数据长度一致
        data = np.array([self.history['machine_breakdowns'][m][:500] for m in machine_names])
        im = ax.imshow(data, aspect='auto', cmap='Reds', interpolation='nearest', vmin=0, vmax=1)
        
        ax.set_title("Machine Random Breakdowns (Red = Broken)", fontsize=10)
        ax.set_yticks(range(len(machine_names)))
        ax.set_yticklabels(machine_names, fontsize=7)
        ax.set_xlabel("Steps")
        ax.set_xlim(0, 500)

    def clear(self):
        """清空历史记录"""
        self.history = {
            'steps': [],
            'machine_actions': defaultdict(list),
            'warehouse_storage': defaultdict(list),
            'warehouse_full': defaultdict(list),
            'lorry_transport_start': defaultdict(list),
            'lorry_status': defaultdict(list),
            'ec_weight': [],
            'machine_breakdowns': defaultdict(list),
            'rewards': {'revenue': [], 'storage_cost': [], 'energy_cost': [], 'total': []}
        }
        self.current_step = 0