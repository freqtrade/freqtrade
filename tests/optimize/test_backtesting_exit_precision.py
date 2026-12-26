from unittest.mock import PropertyMock

import pandas as pd
import pytest

from freqtrade.data.btanalysis.historic_precision import get_tick_size_over_time
from freqtrade.enums import CandleType, ExitType, MarginMode, RunMode, TradingMode
from freqtrade.exchange.exchange_utils import TICK_SIZE
from freqtrade.optimize.backtesting import Backtesting
from freqtrade.persistence import LocalTrade
from tests.conftest import EXMS, patch_exchange


@pytest.mark.parametrize(
    "case,expected_exit,expected_rate,expected_profit",
    [
        ("force", ExitType.FORCE_EXIT.value, 0.02707, -93.82617),
        ("signal", ExitType.EXIT_SIGNAL.value, 0.02707, -93.82617),
        ("short", ExitType.EXIT_SIGNAL.value, 0.02707, 278.4795),
        ("unchanged", ExitType.FORCE_EXIT.value, 0.0271, -93.8196),
        ("coarser", ExitType.EXIT_SIGNAL.value, 0.0271, -93.82179),
        ("unfillable", ExitType.FORCE_EXIT.value, 0.02707, -93.82617),
        ("partial", ExitType.FORCE_EXIT.value, 0.027071, -93.82824),
    ],
)
def test_backtest_exit_uses_candle_price_precision(
    default_conf_usdt, mocker, case, expected_exit, expected_rate, expected_profit
):
    is_short = case == "short"
    trading_mode = TradingMode.FUTURES if is_short else TradingMode.SPOT
    pair = "ETH/USDT:USDT" if is_short else "ETH/USDT"
    default_conf_usdt.update(
        runmode=RunMode.BACKTEST,
        trading_mode=trading_mode,
        margin_mode=MarginMode.ISOLATED if is_short else MarginMode.NONE,
        candle_type_def=CandleType.FUTURES if is_short else CandleType.SPOT,
        minimal_roi={},
        stoploss=-0.99,
        fee=0.0,
        stake_amount=100.0,
    )
    default_conf_usdt["exchange"]["pair_whitelist"] = [pair]
    patch_exchange(mocker)
    mocker.patch(f"{EXMS}.precisionMode", new_callable=PropertyMock, return_value=TICK_SIZE)
    mocker.patch(f"{EXMS}.get_precision_amount", return_value=1.0)
    mocker.patch(
        f"{EXMS}.get_min_pair_stake_amount", return_value=1.0 if case == "partial" else 5.0
    )
    mocker.patch(f"{EXMS}.get_max_pair_stake_amount", return_value=1e9)
    backtesting = Backtesting(default_conf_usdt)
    strategy = backtesting.strategylist[0]
    mocker.patch.object(strategy, "can_short", is_short)
    backtesting._set_strategy(strategy)
    backtesting.required_startup = 0
    if is_short:
        backtesting.funding_fee_timeframe_secs = 8 * 60 * 60
        backtesting.futures_data[pair] = pd.DataFrame()
        mocker.patch.object(backtesting.exchange, "calculate_funding_fees", return_value=0.0)
        mocker.patch.object(backtesting.exchange, "get_liquidation_price", return_value=None)

    candles = pd.DataFrame(
        [
            (0.4499, 0.4670, 0.4494, 0.4555),
            (0.4555, 0.4560, 0.4550, 0.4552),
            (0.02705, 0.02718, 0.02695, 0.02707),
            (0.02707, 0.02709, 0.02701, 0.02704),
        ],
        columns=["open", "high", "low", "close"],
    )
    candles["date"] = pd.date_range("2026-10-31 23:50", periods=4, freq="5min", tz="UTC")
    candles["volume"] = 1000.0
    if case == "partial":
        candles.loc[3, "date"] = pd.Timestamp("2026-12-01", tz="UTC")
        candles.loc[3, ["open", "high", "low", "close"]] = (
            0.027071,
            0.027079,
            0.027061,
            0.027073,
        )
        mocker.patch.object(strategy, "position_adjustment_enable", True)
        mocker.patch.object(
            strategy,
            "adjust_trade_position",
            side_effect=lambda trade, current_time, **kwargs: (
                -trade.stake_amount / 2 if current_time.month == 11 else None
            ),
        )
    if case in ("unchanged", "coarser"):
        candles.loc[2:, ["open", "high", "low", "close"]] = (0.0271, 0.0272, 0.0270, 0.0271)
    if case == "coarser":
        candles.loc[1, "open"] = 0.45551
        mocker.patch.object(strategy, "custom_exit_price", return_value=0.02707)
    elif case == "unfillable":
        mocker.patch.object(strategy, "custom_exit_price", return_value=0.028)
    candles[f"enter_{'short' if is_short else 'long'}"] = [1, 0, 0, 0]
    candles[f"exit_{'short' if is_short else 'long'}"] = [
        0,
        0,
        int(case not in ("force", "unchanged", "partial")),
        0,
    ]
    mocker.patch.object(strategy, "ft_advise_signals", side_effect=lambda frame, _: frame)

    backtesting.price_pair_prec[pair] = get_tick_size_over_time(candles.copy())
    start, end = candles["date"].iloc[[0, -1]].to_list()
    result = backtesting.backtest({pair: candles}, start.to_pydatetime(), end.to_pydatetime())

    assert not LocalTrade.bt_trades_open
    assert len(LocalTrade.bt_trades) == len(result["results"]) == 1
    trade = LocalTrade.bt_trades[0]
    row = result["results"].iloc[0]
    assert row["close_rate"] == pytest.approx(expected_rate)
    assert row["exit_reason"] == expected_exit
    assert row["is_short"] == is_short
    assert trade.price_precision == pytest.approx(1e-5 if case == "coarser" else 1e-4)
    assert trade.precision_mode_price == TICK_SIZE
    assert row["profit_abs"] == pytest.approx(expected_profit)
    assert result["final_balance"] == pytest.approx(1000 + row["profit_abs"])
    if case == "unfillable":
        assert backtesting.canceled_exit_orders == 1
        assert trade.nr_of_successful_exits == 1
    elif case == "partial":
        first_exit, final_exit = trade.select_filled_orders(trade.exit_side)
        assert first_exit.ft_price == pytest.approx(0.02705)
        assert first_exit.filled == 109
        assert final_exit.filled == 110


def test_partial_exit_uses_exchange_fallback_before_first_historical_tick(default_conf, mocker):
    patch_exchange(mocker)
    backtesting = Backtesting(default_conf)
    backtesting._set_strategy(backtesting.strategylist[0])
    pair = "ETH/BTC"
    exit_time = pd.Timestamp("2026-10-01", tz="UTC")
    backtesting.price_pair_prec[pair] = pd.Series(
        [0.00001], index=[pd.Timestamp("2026-11-01", tz="UTC")]
    )
    mocker.patch.object(backtesting.exchange, "get_precision_price", return_value=4)
    trade = LocalTrade(
        id=1,
        pair=pair,
        open_rate=0.4555,
        amount=100,
        amount_precision=0,
        price_precision=0.00001,
        precision_mode_price=TICK_SIZE,
        orders=[],
    )
    row = (exit_time, 0.02707, 0.0272, 0.0270, 0.0271)

    backtesting._exit_trade(trade, row, 0.02707, 25.5, ExitType.PARTIAL_EXIT.value)

    (order,) = trade.orders
    assert order.ft_price == pytest.approx(0.0271)
    assert order.amount == 25
    assert order.order_date == exit_time
    assert trade.price_precision == 0.00001
    assert trade.precision_mode_price == TICK_SIZE
