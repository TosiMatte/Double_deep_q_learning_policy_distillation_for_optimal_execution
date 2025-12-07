import warnings
warnings.filterwarnings(
    "ignore",
    message="Gym has been unmaintained since 2022 and does not support NumPy 2.0 amongst other critical functionality.",
)
import gym
import numpy as np
import pandas as pd
import time
import sys
sys.path.append("..")
from util import merge_dicts, nan_weighted_avg
import reward
import observation
import action

ZERO = 1e-7

class StockEnv(gym.Env):
    def __init__(self, config):
        self.max_step_num=config["max_step_num"]
        self.limit=config["limit"]
        self.time_interval=config["time_interval"]
        self.interval_num=config["interval_num"]
        self.offset=config.get("offset", 0)
        self.last_reward=config.get("last_reward", None)
        self.log=config.get("log", True)
        obs_conf=config["obs"]["config"]
        obs_conf["features"]=config["features"]
        obs_conf["time_interval"]=self.time_interval
        obs_conf["max_step_num"]=self.max_step_num
        self.obs=getattr(observation, config["obs"]["name"])(obs_conf)
        self.action_func=getattr(action, config["action"]["name"])(config["action"]["config"])
        self.reward_func_list=[]
        self.reward_log_dict={}
        self.reward_coef=[]
        for name, conf in config["reward"].items():
            coef=conf.get("coefficient", 1.0)
            self.reward_coef.append(coef)
            self.reward_func_list.append(getattr(reward, name)(conf))
            self.reward_log_dict[name]=0.0
        self.observation_space=self.obs.get_space()
        self.action_space=self.action_func.get_space()
    def toggle_log(self, log):
        self.log=log
    def reset(self, sample=None, **kwargs):
        if sample is None:
            s = getattr(self, "sampler", None)
            if s is None:
                raise RuntimeError("No sampler attached.")
            if callable(s):
                sample = s()
            elif hasattr(s, "sample"):
                sample = s.sample()
            elif hasattr(s, "__next__"):
                sample = next(s)
            else:
                raise TypeError(f"Bad sampler type {type(s)}")

        (
            self.ins,
            self.date,
            self.raw_df_values,
            self.raw_df_columns,
            self.raw_df_index,
            self.feature_dfs,
            self.target,
            self.is_buy,
        ) = sample

        # Build DF
        self.raw_df = pd.DataFrame(
            index=self.raw_df_index,
            data=self.raw_df_values,
            columns=self.raw_df_columns,
        )
        del self.raw_df_values, self.raw_df_columns, self.raw_df_index

        total_bars = len(self.raw_df)
        max_possible = total_bars - self.offset
        if max_possible <= 0:
            raise RuntimeError("Offset too large.")

        if not hasattr(self, "_base_max_step_num"):
            self._base_max_step_num = self.max_step_num
        self.max_step_num = min(self._base_max_step_num, max_possible)

        # VWAP of the day
        self.day_vwap = nan_weighted_avg(
            self.raw_df["$vwap0"].values[self.offset:self.offset + self.max_step_num],
            self.raw_df["$volume0"].values[self.offset:self.offset + self.max_step_num],
        )
        self.day_twap = np.nanmean(self.raw_df["$vwap0"].values[self.offset:self.offset + self.max_step_num])

        self.t = -1 + self.offset
        self.interval = 0
        self.position = float(self.target)
        self.eps_start = time.time()

        # obs
        self.state = self.obs(
            self.raw_df,
            self.feature_dfs,
            self.t,
            self.interval,
            self.position,
            self.target,
            self.is_buy,
            self.max_step_num,
            self.interval_num,
        )

        # Logging
        if self.log:
            index_array = [
                np.array([self.ins] * self.max_step_num),
                self.raw_df.index.to_numpy()[self.offset:self.offset + self.max_step_num],
                np.array([self.date] * self.max_step_num),
            ]
            self.traded_log = pd.DataFrame(
                data={
                    "$v_t": np.nan,
                    "$max_vol_t": (self.raw_df["$volume0"] * self.limit).values[self.offset:self.offset + self.max_step_num],
                    "$traded_t": np.nan,
                    "$vwap_t": self.raw_df["$vwap0"].values[self.offset:self.offset + self.max_step_num],
                    "action": np.nan,
                },
                index=index_array,
            )

        self.done = False

        # Valid volume
        if self.limit > 1:
            # cannot exceed total daily volume * limit
            self.this_valid = np.nansum(self.raw_df["$volume0"].values) * self.limit
        else:
            self.this_valid = np.nansum(self.raw_df["$volume0"].values) * self.limit

        self.this_cash = 0.0
        self.action_log = [np.nan] * self.interval_num
        self.step_time = []

        self.total_reward = 0.0
        self.total_instant_rew = 0.0
        self.last_rew = 0.0

        obs = self.state
        info = {}
        return obs, info

    def step(self, action):
        start_time = time.time()
        self.action_log[self.interval] = action

        volume_t = self.action_func(
            action,
            self.target,
            self.position,
            max_step_num=self.max_step_num,
            t=self.t - self.offset,
            interval=self.interval,
            interval_num=self.interval_num,
        )
        self.interval += 1
        reward = 0.0

        time_left = self.max_step_num - self.t - 1 + self.offset
        for i in range(self.time_interval):
            if time_left <= 0:
                break
            v_t = volume_t / min(self.time_interval, time_left)
            self.t += 1

            # max volume per bar
            vwap_t, vol_t = self.raw_df.iloc[self.t][["$vwap0", "$volume0"]]
            max_vol_t = self.limit * vol_t
            v_t = min(v_t, max_vol_t)

            # final flush
            if self.t == self.max_step_num - 1 + self.offset:
                v_t = self.position

            # update cash/pos
            self.position -= v_t
            self.this_cash += vwap_t * v_t

            # logging
            if self.log:
                idx = self.t - self.offset
                self.traded_log.iat[idx, 0] = v_t
                self.traded_log.iat[idx, 4] = action
                self.traded_log.iat[idx, 2] = v_t

            # reward metrics
            if self.is_buy:
                performance_raise = (1 - vwap_t / self.day_vwap) * 10000
                PA_t = (1 - vwap_t / self.day_twap) * 10000
            else:
                performance_raise = (vwap_t / self.day_vwap - 1) * 10000
                PA_t = (vwap_t / self.day_twap - 1) * 10000

            # apply instant rewards
            for j, reward_func in enumerate(self.reward_func_list):
                if reward_func.isinstant():
                    tmp_r = reward_func(
                        performance_raise=performance_raise,
                        v_t=v_t,
                        target=self.target,
                        PA_t=PA_t,
                        ffr=None,
                    )
                    reward += tmp_r * self.reward_coef[j]
                    self.reward_log_dict[type(reward_func).__name__] += tmp_r

            if self.t == self.max_step_num - 1 + self.offset:
                break
            time_left -= 1

        # natural termination
        if self.interval == self.interval_num:
            self.done = True

        # convert negative to zero
        if self.position < ZERO:
            self.position = 0.0

        self.step_time.append(time.time() - start_time)

        if self.done:
            # terminal metrics
            this_traded = self.target - self.position
            if this_traded > ZERO:
                this_vwap = self.this_cash / this_traded
            else:
                this_vwap = self.day_vwap

            valid = min(self.target, self.this_valid)
            if valid > ZERO:
                this_ffr = this_traded / valid
            else:
                this_ffr = 1.0
            this_ffr = min(max(this_ffr, 0.0), 1.0) * 100.0

            vwap = self.raw_df["$vwap0"].values[self.offset:self.offset + self.max_step_num]
            this_tt_ratio = this_vwap / np.nanmean(vwap)

            if self.is_buy:
                performance_raise = (1 - this_vwap / self.day_vwap) * 10000
                PA = (1 - this_tt_ratio) * 10000
            else:
                performance_raise = (this_vwap / self.day_vwap - 1) * 10000
                PA = (this_tt_ratio - 1) * 10000

            # Terminal reward
            for j, reward_func in enumerate(self.reward_func_list):
                if not reward_func.isinstant():
                    tmp_r = reward_func(
                        performance_raise=performance_raise,
                        v_t=None,
                        target=self.target,
                        PA_t=PA,
                        ffr=this_ffr,
                    )
                    reward += tmp_r * self.reward_coef[j]
                    self.reward_log_dict[type(reward_func).__name__] += tmp_r

            # obs update
            self.state = self.obs(
                self.raw_df,
                self.feature_dfs,
                self.t,
                self.interval,
                self.position,
                self.target,
                self.is_buy,
                self.max_step_num,
                self.interval_num,
                action,
            )

            # info dict
            money = self.target * self.day_vwap
            base_info = {
                "money": money,
                "action": self.action_log,
                "ffr": this_ffr,
                "obs0_PR": performance_raise,
                "PA": PA,
                "vwap": this_vwap,
            }
            info = merge_dicts(base_info, self.reward_log_dict)

            if self.log:
                info["df"] = self.traded_log
                info["res"] = pd.DataFrame(
                    {
                        "target": self.target,
                        "sell": not self.is_buy,
                        "vwap": this_vwap,
                        "this_ffr": this_ffr,
                    },
                    index=[[self.ins], [self.date]],
                )

            del self.feature_dfs
            terminated = True
            truncated = False
            return self.state, reward, terminated, truncated, info

        else:
            # continue episode
            self.state = self.obs(
                self.raw_df,
                self.feature_dfs,
                self.t,
                self.interval,
                self.position,
                self.target,
                self.is_buy,
                self.max_step_num,
                self.interval_num,
                action,
            )
            terminated = False
            truncated = False
            return self.state, reward, terminated, truncated, {}


class StockEnv_Acc(StockEnv):
    """Vectorized faster environment."""

    def step(self, action):
        start_time = time.time()
        self.action_log[self.interval] = action

        volume_t = self.action_func(
            action,
            self.target,
            self.position,
            max_step_num=self.max_step_num,
            t=self.t - self.offset,
            interval=self.interval,
            interval_num=self.interval_num,
        )
        self.interval += 1
        reward = 0.0

        # time covering
        time_left = self.max_step_num - self.t - 1 + self.offset
        time_left = min(self.time_interval, time_left)

        if time_left <= 0:
            self.done = True
            time_left = 0

        minutes = np.arange(self.t + 1, self.t + time_left + 1)
        vwap_t = self.raw_df.iloc[minutes]["$vwap0"].values
        vol_t = self.raw_df.iloc[minutes]["$volume0"].values

        # split volume
        v_t = np.repeat(volume_t / max(time_left, 1), max(time_left, 1))
        max_vol_t = self.limit * vol_t
        v_t = np.minimum(v_t, max_vol_t)

        # final flush at end
        if self.t + time_left == self.max_step_num - 1 + self.offset:
            left = self.position - v_t.sum()
            if left > 0:
                v_t[-1] += left
                v_t = np.minimum(v_t, max_vol_t)

        # update pos
        this_money = (v_t * vwap_t).sum()
        this_vol = v_t.sum()
        if this_vol > ZERO:
            this_vwap = this_money / this_vol
        else:
            this_vwap = self.day_vwap

        self.t += time_left
        self.position -= this_vol
        self.this_cash += this_money

        if self.position < ZERO:
            self.position = 0.0

        # logging
        if self.log:
            log_idx = minutes - self.offset
            self.traded_log.iloc[log_idx, 0] = v_t
            self.traded_log.iloc[log_idx, 4] = action
            self.traded_log.iloc[log_idx, 2] = v_t

        # performance
        if self.is_buy:
            performance_raise = (1 - this_vwap / self.day_vwap) * 10000
            PA_t = (1 - this_vwap / self.day_twap) * 10000
        else:
            performance_raise = (this_vwap / self.day_vwap - 1) * 10000
            PA_t = (this_vwap / self.day_twap - 1) * 10000

        # instant reward
        for j, reward_func in enumerate(self.reward_func_list):
            if reward_func.isinstant():
                tmp_r = reward_func(
                    performance_raise=performance_raise,
                    v_t=v_t,
                    target=self.target,
                    PA_t=PA_t,
                    ffr=None,
                )
                reward += tmp_r * self.reward_coef[j]
                self.reward_log_dict[type(reward_func).__name__] += tmp_r

        # termination
        if self.interval == self.interval_num or self.position <= ZERO:
            self.done = True

        if self.done:
            # terminal metrics
            this_traded = self.target - self.position
            if this_traded > ZERO:
                this_vwap = self.this_cash / this_traded
            else:
                this_vwap = self.day_vwap

            valid = min(self.target, self.this_valid)
            if valid > ZERO:
                this_ffr = this_traded / valid
            else:
                this_ffr = 1.0
            this_ffr = min(max(this_ffr, 0.0), 1.0) * 100.0

            vwap = self.raw_df["$vwap0"].values[self.offset:self.offset + self.max_step_num]
            this_tt_ratio = this_vwap / np.nanmean(vwap)

            if self.is_buy:
                performance_raise = (1 - this_vwap / self.day_vwap) * 10000
                PA = (1 - this_tt_ratio) * 10000
            else:
                performance_raise = (this_vwap / self.day_vwap - 1) * 10000
                PA = (this_tt_ratio - 1) * 10000

            for j, reward_func in enumerate(self.reward_func_list):
                if not reward_func.isinstant():
                    tmp_r = reward_func(
                        performance_raise=performance_raise,
                        v_t=None,
                        target=self.target,
                        PA_t=PA,
                        ffr=this_ffr,
                    )
                    reward += tmp_r * self.reward_coef[j]
                    self.reward_log_dict[type(reward_func).__name__] += tmp_r

            self.state = self.obs(
                self.raw_df,
                self.feature_dfs,
                self.t,
                self.interval,
                self.position,
                self.target,
                self.is_buy,
                self.max_step_num,
                self.interval_num,
                action,
            )

            money = self.target * self.day_vwap
            base_info = {
                "money": money,
                "action": self.action_log,
                "ffr": this_ffr,
                "obs0_PR": performance_raise,
                "PA": PA,
                "vwap": this_vwap,
            }
            info = merge_dicts(base_info, self.reward_log_dict)

            if self.log:
                info["df"] = self.traded_log
                info["res"] = pd.DataFrame(
                    {
                        "target": self.target,
                        "sell": not self.is_buy,
                        "vwap": this_vwap,
                        "this_ffr": this_ffr,
                    },
                    index=[[self.ins], [self.date]],
                )
            del self.feature_dfs
            terminated = True
            truncated = False
            return self.state, reward, terminated, truncated, info

        else:
            self.state = self.obs(
                self.raw_df,
                self.feature_dfs,
                self.t,
                self.interval,
                self.position,
                self.target,
                self.is_buy,
                self.max_step_num,
                self.interval_num,
                action,
            )
            terminated = False
            truncated = False
            return self.state, reward, terminated, truncated, {}
