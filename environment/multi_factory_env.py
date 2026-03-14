import sys

sys.path.append("..")
import simpy
import gym
from ..model.transport_old import Logistic_center, Lorry
from .single_factory_env import SingleFactoryEnv
from ..config import Config
import numpy as np
from .monitor import EnvironmentMonitor

class Meter:
    def __init__(self):
        self.data = []

    def reset(self):
        self.data.clear()

    def add(self, v):
        self.data.append(v)

    def diff(self, pos1, pos2):
        if len(self.data) < 2:
            return 0
        return self.data[pos1] - self.data[pos2]


class MultiFactoryEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.sim_env = simpy.Environment()
        self.simulate_step_time = Config.DECISION_INTERVAL
        self.simulate_until = 0
        self.env_step_cont = 0
        self.sim_time_counter = 0
        self.n_steps = Config.N_STEPS

        self.factory_1 = SingleFactoryEnv(self.sim_env, "factory_1", Config.FACTORY_1)
        self.factory_2 = SingleFactoryEnv(self.sim_env, "factory_2", Config.FACTORY_2)
        self.factory_3 = SingleFactoryEnv(self.sim_env, "factory_3", Config.FACTORY_3)
        self.factory_4 = SingleFactoryEnv(self.sim_env, "factory_4", Config.FACTORY_4)
        self.factories = {"factory_1": self.factory_1, "factory_2": self.factory_2, "factory_3": self.factory_3,
                          "factory_4": self.factory_4}

        self.lorries = {name: Lorry(self.sim_env, name, **kwargs) for name, kwargs in Config.LORRIES.items()}
        self.logistic_center = Logistic_center(self.sim_env, "logistic_center", self.factories, self.lorries)

        self.n_agents = sum([self.factories[name].n_agents for name in self.factories])
        self.observation_space = self.get_observation_space()
        self.action_space = self.get_action_space()

        self.reward_meters = {tar_wh: Meter() for tar_wh in Config.REWARD_INFO["target_warehouses"]}

        self.container_level_history = []
        self.energy_cost_history = []
        self.monitor = None

    def reset(self):
        for name in self.factories:
            self.factories[name].reset()
        for name in self.lorries:
            self.lorries[name].reset()
        for name in self.reward_meters:
            self.reward_meters[name].reset()

        self.env_step_cont = 0
        self.container_level_history = []
        self.energy_cost_history = []
        self.record_container_level()

        obs = self.get_obs()
        self.monitor = EnvironmentMonitor()
        return obs

    def step(self, actions, rew_detail, t_env=0):
        idx = 0
        for f_name in self.factories:
            minibatch_actions = actions[idx:idx + self.factories[f_name].n_agents]
            self.factories[f_name].take_actions(minibatch_actions, self.env_step_cont)
            idx += self.factories[f_name].n_agents

        self.simulate_until += self.simulate_step_time
        while self.sim_env.peek() < self.simulate_until:
            self.sim_env.step()
            if self.sim_env.peek() > self.sim_time_counter:
                self.record_container_level()
                self.sim_time_counter += 1
        self.env_step_cont += 1
        done = [(self.env_step_cont >= self.n_steps)] * self.n_agents

        obs = self.get_obs()
        if not rew_detail:
            rew = self.get_reward(rew_detail,t_env=t_env)
            return obs, rew, done, [self.energy_cost_history[-1], self.container_level_history[-1]]
        else:
            rew, rev, sc, ec = self.get_reward(rew_detail,t_env=t_env)
            if rew_detail:
                for f_name in ["factory_1", "factory_2", "factory_3", "factory_4"]:
                    factory_obj = getattr(self, f_name)
                    for m_name, machine in factory_obj.machines.items():
                        key = f"{m_name}"
                        # 记录 1 表示停摆，0 表示正常
                        status = 1 if machine.last_step_broken else 0
                        self.monitor.history['machine_breakdowns'][key].append(status)
                # 记录当前状态
                self.monitor.record_step(
                    step=self.env_step_cont,
                    actions=actions,
                    factories=self.factories,
                    lorries=self.lorries,
                    reward_info={'rev': rev, 'sc': sc, 'ec': ec, 'total': rew[0]},
                    t_env=t_env
                )
            return obs, rew, done, [self.energy_cost_history[-1], self.container_level_history[-1]], rev, sc, ec

    def get_obs(self):
        obs = []
        storage_status = self.gather_storage_status()
        for m_name in Config.OBSERVATION_WAREHOUSE:
            obs.append(np.concatenate(
                (self.get_machine_storage_obs(m_name, storage_status), self.get_lorry_status_obs(m_name))))
        return obs

    def get_reward(self, detailed=False,t_env=0):
        rev = self.get_revenue()
        sc = self.get_storage_cost()
        ec = self.get_energy_cost()
        ec_weight = self._compute_ec_weight(t_env)
        rew = rev - Config.sc_factor * sc - ec_weight * ec
        if detailed:
            return [rew * 0.01] * self.n_agents, rev, sc, ec
        return [rew * 0.01] * self.n_agents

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
    def get_revenue(self):
        revenue = 0.0
        for i, tar_wh in enumerate(Config.REWARD_INFO["target_warehouses"]):
            self.reward_meters[tar_wh].add(self.container_level_history[-1][Config.WAREHOUSES_LIST.index(tar_wh)])
            revenue += self.reward_meters[tar_wh].diff(-1, -2) * Config.REWARD_INFO["prices"][i]
        for f_name in self.factories:
            for m_name in self.factories[f_name].machines:
                revenue -= self.factories[f_name].machines[m_name].get_material_total_price()
        # print(revenue)
        return revenue


    def get_storage_cost(self):
        return np.sum(np.array(self.container_level_history[-Config.DECISION_INTERVAL:]) * np.array(Config.VOLUME_COEFF))


    # def get_storage_cost(self):
    #     storage_cost = 0.0
    #     for f_name in self.factories:
    #         for w_name in self.factories[f_name].warehouses:
    #             if self.factories[f_name].warehouses[w_name].storage_capacity <= Config.STORAGE_CAPACITY:
    #                 if self.factories[f_name].warehouses[w_name].storage.level < Config.STORAGE_COST["threshold"][0]:
    #                     storage_cost += Config.STORAGE_COST["cost"] * (Config.STORAGE_COST["threshold"][0] - self.factories[f_name].warehouses[w_name].storage.level)
    #                 elif self.factories[f_name].warehouses[w_name].storage.level > Config.STORAGE_COST["threshold"][1]:
    #                     storage_cost += Config.STORAGE_COST["cost"] * (self.factories[f_name].warehouses[w_name].storage.level - Config.STORAGE_COST["threshold"][1])
    #     return storage_cost

    # def get_energy_cost(self):
    #     energy_cost = 0.0
    #     for f_name in self.factories:
    #         for m_name in self.factories[f_name].machines:
    #             energy_cost += self.factories[f_name].machines[m_name].get_energy_cost() * Config.ENERGY_COST_COEFF[m_name]
    #     return energy_cost

    def get_energy_cost(self):
        energy_cost_per_machine = []
        for f_name in self.factories:
            for m_name in self.factories[f_name].machines:
                energy_cost_per_machine.append(self.factories[f_name].machines[m_name].get_energy_cost())
        energy_cost = np.dot(energy_cost_per_machine, list(Config.ENERGY_COST_COEFF.values()))
        self.energy_cost_history.append(energy_cost_per_machine)
        return energy_cost


    # def get_detailed_energy_cost(self):
    #     energy_cost_list = []
    #     for f_name in self.factories:
    #         for m_name in self.factories[f_name].machines:
    #             energy_cost_list.append(self.factories[f_name].machines[m_name].get_energy_cost())


    def record_container_level(self):
        container_level = []
        for f_name in self.factories:
            for w_name in Config.WAREHOUSES_UNDER_MONITOR[f_name]:
                container_level.append(self.factories[f_name].warehouses[w_name].storage.level)
        self.container_level_history.append(container_level)


    def gather_storage_status(self):
        storage_status = []
        for f_name in self.factories:
            for w_name in Config.WAREHOUSES_UNDER_MONITOR[f_name]:
                storage_status.append(self.factories[f_name].warehouses[w_name].get_storage_status())
        return storage_status


    def get_machine_storage_obs(self, m_name, storage_status):
        obs = []
        for w_name in Config.OBSERVATION_WAREHOUSE[m_name]:
            obs += storage_status[Config.WAREHOUSES_LIST.index(w_name)]
        return np.array(obs, np.float32) / Config.STORAGE_CAPACITY


    def get_lorry_status_obs(self, m_name):
        obs = []
        for l_name in Config.OBSERVATION_LORRY[m_name]:
            obs += self.lorries[l_name].get_operation_status()
        return np.array(obs, np.float32)


    def get_observation_space(self):
        obs_space = []
        for name in self.factories:
            obs_space += self.factories[name].observation_space
        return obs_space


    def get_action_space(self):
        act_space = []
        for name in self.factories:
            act_space += self.factories[name].action_space
        return act_space
