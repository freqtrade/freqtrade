import numpy as np
import pandas as pd
import pytest

from freqtrade.freqai.RL.Base3ActionRLEnv import Actions as Actions3
from freqtrade.freqai.RL.Base3ActionRLEnv import Base3ActionRLEnv
from freqtrade.freqai.RL.Base4ActionRLEnv import Actions as Actions4
from freqtrade.freqai.RL.Base4ActionRLEnv import Base4ActionRLEnv
from freqtrade.freqai.RL.Base5ActionRLEnv import Actions as Actions5
from freqtrade.freqai.RL.Base5ActionRLEnv import Base5ActionRLEnv
from freqtrade.freqai.RL.BaseEnvironment import Positions


class Dummy3ActionRLEnv(Base3ActionRLEnv):
    def calculate_reward(self, action: int) -> float:
        return 0.0


class Dummy4ActionRLEnv(Base4ActionRLEnv):
    def calculate_reward(self, action: int) -> float:
        return 0.0


class Dummy5ActionRLEnv(Base5ActionRLEnv):
    def calculate_reward(self, action: int) -> float:
        return 0.0


def _make_rl_inputs(n_rows: int = 50) -> tuple[pd.DataFrame, pd.DataFrame]:
    prices = pd.DataFrame(
        {
            "open": np.linspace(100.0, 150.0, n_rows),
            "high": np.linspace(101.0, 151.0, n_rows),
            "low": np.linspace(99.0, 149.0, n_rows),
            "close": np.linspace(100.5, 150.5, n_rows),
        }
    )
    features = pd.DataFrame(
        {
            "%f1": np.linspace(0.0, 1.0, n_rows),
            "%f2": np.linspace(1.0, 0.0, n_rows),
        }
    )
    return prices, features


def _make_config(*, fee: float = 0.0, randomize_starting_position: bool = False) -> dict:
    return {
        "stake_amount": 100.0,
        "fee": fee,
        "freqai": {
            "rl_config": {
                "randomize_starting_position": randomize_starting_position,
            }
        },
    }


def test_reset_clears_position_history_after_open_position():
    prices, features = _make_rl_inputs(50)
    env = Dummy5ActionRLEnv(
        df=features,
        prices=prices,
        reward_kwargs={"rr": 1.0, "profit_aim": 0.1},
        window_size=5,
        config=_make_config(),
        df_raw=features,
    )
    env.reset()
    env.step(Actions5.Long_enter.value)
    env.step(Actions5.Neutral.value)
    assert env._position == Positions.Long

    env.reset()
    assert env._position == Positions.Neutral
    assert env._position_history[env._start_tick] == Positions.Neutral

    env_non_edge = Dummy5ActionRLEnv(
        df=features,
        prices=prices,
        reward_kwargs={"rr": 1.0, "profit_aim": 0.1},
        window_size=5,
        starting_point=False,
        config=_make_config(),
        df_raw=features,
    )
    env_non_edge.reset()
    env_non_edge.step(Actions5.Long_enter.value)
    assert env_non_edge._position == Positions.Long
    env_non_edge.reset()
    assert env_non_edge._position == Positions.Neutral
    assert env_non_edge._position_history[env_non_edge.window_size] == Positions.Neutral


def test_reset_randomize_starting_position_short_dataframe():
    prices, features = _make_rl_inputs(20)
    env = Dummy5ActionRLEnv(
        df=features,
        prices=prices,
        reward_kwargs={"rr": 1.0, "profit_aim": 0.1},
        window_size=5,
        config=_make_config(randomize_starting_position=True),
        df_raw=features,
    )
    obs, _ = env.reset()
    assert env._start_tick == env.window_size
    assert env._current_tick == env.window_size
    assert env._position_history[env._start_tick] == Positions.Neutral
    assert obs.shape == (env.window_size, 2)


def test_3action_trade_history_records_exit_profit():
    prices, features = _make_rl_inputs(30)
    env = Dummy3ActionRLEnv(
        df=features,
        prices=prices,
        reward_kwargs={"rr": 1.0, "profit_aim": 0.1},
        window_size=5,
        config=_make_config(fee=0.001),
        can_short=False,
        df_raw=features,
    )
    env.reset()
    env.step(Actions3.Buy.value)
    entry_tick = env._last_trade_tick
    assert entry_tick is not None
    expected_profit = (
        env.add_exit_fee(prices.iloc[entry_tick + 2].open)
        - env.add_entry_fee(prices.iloc[entry_tick].open)
    ) / env.add_entry_fee(prices.iloc[entry_tick].open)

    env.step(Actions3.Neutral.value)
    env.step(Actions3.Sell.value)

    exit_record = env.trade_history[-1]
    assert exit_record["type"] == "exit"
    assert exit_record["profit"] == pytest.approx(expected_profit)

    env_short = Dummy3ActionRLEnv(
        df=features,
        prices=prices,
        reward_kwargs={"rr": 1.0, "profit_aim": 0.1},
        window_size=5,
        config=_make_config(fee=0.001),
        can_short=True,
        df_raw=features,
    )
    env_short.reset()
    env_short.step(Actions3.Buy.value)
    long_entry_tick = env_short._last_trade_tick
    assert long_entry_tick is not None
    expected_flip_profit = (
        env_short.add_exit_fee(prices.iloc[long_entry_tick + 2].open)
        - env_short.add_entry_fee(prices.iloc[long_entry_tick].open)
    ) / env_short.add_entry_fee(prices.iloc[long_entry_tick].open)

    env_short.step(Actions3.Neutral.value)
    env_short.step(Actions3.Sell.value)
    flip_record = env_short.trade_history[-1]
    assert flip_record["type"] == "short"
    assert flip_record["profit"] == pytest.approx(expected_flip_profit)


def test_4action_trade_history_records_exit_profit():
    prices, features = _make_rl_inputs(30)
    env = Dummy4ActionRLEnv(
        df=features,
        prices=prices,
        reward_kwargs={"rr": 1.0, "profit_aim": 0.1},
        window_size=5,
        config=_make_config(fee=0.001),
        can_short=True,
        df_raw=features,
    )
    env.reset()
    env.step(Actions4.Short_enter.value)
    entry_tick = env._last_trade_tick
    assert entry_tick is not None
    expected_profit = (
        env.add_exit_fee(prices.iloc[entry_tick].open)
        - env.add_entry_fee(prices.iloc[entry_tick + 2].open)
    ) / env.add_exit_fee(prices.iloc[entry_tick].open)

    env.step(Actions4.Neutral.value)
    env.step(Actions4.Exit.value)

    exit_record = env.trade_history[-1]
    assert exit_record["type"] == "exit"
    assert exit_record["profit"] == pytest.approx(expected_profit)


def test_5action_trade_history_records_long_and_short_exit_profit():
    prices, features = _make_rl_inputs(30)
    env = Dummy5ActionRLEnv(
        df=features,
        prices=prices,
        reward_kwargs={"rr": 1.0, "profit_aim": 0.1},
        window_size=5,
        config=_make_config(fee=0.001),
        can_short=True,
        df_raw=features,
    )
    env.reset()
    env.step(Actions5.Long_enter.value)
    long_entry_tick = env._last_trade_tick
    assert long_entry_tick is not None
    expected_long_profit = (
        env.add_exit_fee(prices.iloc[long_entry_tick + 2].open)
        - env.add_entry_fee(prices.iloc[long_entry_tick].open)
    ) / env.add_entry_fee(prices.iloc[long_entry_tick].open)

    env.step(Actions5.Neutral.value)
    env.step(Actions5.Long_exit.value)
    long_exit_record = env.trade_history[-1]
    assert long_exit_record["type"] == "exit_long"
    assert long_exit_record["profit"] == pytest.approx(expected_long_profit)

    env.step(Actions5.Short_enter.value)
    short_entry_tick = env._last_trade_tick
    assert short_entry_tick is not None
    expected_short_profit = (
        env.add_exit_fee(prices.iloc[short_entry_tick].open)
        - env.add_entry_fee(prices.iloc[short_entry_tick + 2].open)
    ) / env.add_exit_fee(prices.iloc[short_entry_tick].open)

    env.step(Actions5.Neutral.value)
    env.step(Actions5.Short_exit.value)
    short_exit_record = env.trade_history[-1]
    assert short_exit_record["type"] == "exit_short"
    assert short_exit_record["profit"] == pytest.approx(expected_short_profit)
