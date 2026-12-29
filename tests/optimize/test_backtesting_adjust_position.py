# pragma pylint: disable=missing-docstring, W0212, line-too-long, C0103, unused-argument

from copy import deepcopy
from unittest.mock import MagicMock, PropertyMock

import pandas as pd
import pytest
from ccxt import TICK_SIZE

from freqtrade.configuration import TimeRange
from freqtrade.data import history
from freqtrade.data.history import get_timerange
from freqtrade.enums import ExitType
from freqtrade.optimize.backtesting import Backtesting
from freqtrade.util.datetime_helpers import dt_utc
from tests.conftest import EXMS, get_markets, patch_exchange


def test_backtest_position_adjustment(default_conf, fee, mocker, testdatadir) -> None:
    default_conf["use_exit_signal"] = False
    default_conf["max_open_trades"] = 10
    mocker.patch(f"{EXMS}.get_fee", fee)
    mocker.patch(
        "freqtrade.optimize.backtesting.amount_to_contract_precision",
        lambda x, *args, **kwargs: round(x, 8),
    )
    mocker.patch(f"{EXMS}.get_min_pair_stake_amount", return_value=0.00001)
    mocker.patch(f"{EXMS}.get_max_pair_stake_amount", return_value=float("inf"))
    patch_exchange(mocker)
    default_conf.update(
        {"stake_amount": 100.0, "dry_run_wallet": 1000.0, "strategy": "StrategyTestV3"}
    )
    backtesting = Backtesting(default_conf)
    backtesting._set_strategy(backtesting.strategylist[0])
    pair = "UNITTEST/BTC"
    timerange = TimeRange("date", None, 1517227800, 0)
    data = history.load_data(
        datadir=testdatadir, timeframe="5m", pairs=["UNITTEST/BTC"], timerange=timerange
    )
    backtesting.strategy.position_adjustment_enable = True
    processed = backtesting.strategy.advise_all_indicators(data)
    min_date, max_date = get_timerange(processed)
    result = backtesting.backtest(
        processed=deepcopy(processed),
        start_date=min_date,
        end_date=max_date,
    )
    results = result["results"]
    assert not results.empty
    assert len(results) == 2

    expected = pd.DataFrame(
        {
            "pair": [pair, pair],
            "stake_amount": [500.0, 100.0],
            "max_stake_amount": [500.0, 100],
            "amount": [4806.87657523, 970.63960782],
            "open_date": pd.to_datetime(
                [dt_utc(2018, 1, 29, 18, 40, 0), dt_utc(2018, 1, 30, 3, 30, 0)], utc=True
            ),
            "close_date": pd.to_datetime(
                [dt_utc(2018, 1, 29, 22, 00, 0), dt_utc(2018, 1, 30, 4, 10, 0)], utc=True
            ),
            "open_rate": [0.10401764891917063, 0.10302485],
            "close_rate": [0.10453904064307624, 0.10354126528822055],
            "fee_open": [0.0025, 0.0025],
            "fee_close": [0.0025, 0.0025],
            "trade_duration": [200, 40],
            "profit_ratio": [0.0, 0.0],
            "profit_abs": [0.0, 0.0],
            "exit_reason": [ExitType.ROI.value, ExitType.ROI.value],
            "initial_stop_loss_abs": [0.0940005, 0.092722365],
            "initial_stop_loss_ratio": [-0.1, -0.1],
            "stop_loss_abs": [0.0940005, 0.092722365],
            "stop_loss_ratio": [-0.1, -0.1],
            "min_rate": [0.10370188, 0.103000000],
            "max_rate": [0.10481985, 0.103888870],
            "is_open": [False, False],
            "enter_tag": ["", ""],
            "leverage": [1.0, 1.0],
            "is_short": [False, False],
            "open_timestamp": [1517251200000, 1517283000000],
            "close_timestamp": [1517263200000, 1517285400000],
            "funding_fees": [0.0, 0.0],
        }
    )
    # TODO: pandas3 - create correctly above ?!?
    expected["open_date"] = expected["open_date"].astype("datetime64[ms, UTC]")
    expected["close_date"] = expected["close_date"].astype("datetime64[ms, UTC]")
    results_no = results.drop(columns=["orders"])
    pd.testing.assert_frame_equal(results_no, expected, check_exact=True)

    data_pair = processed[pair]
    assert len(results.iloc[0]["orders"]) == 6
    assert len(results.iloc[1]["orders"]) == 2

    for _, t in results.iterrows():
        ln = data_pair.loc[data_pair["date"] == t["open_date"]]
        # Check open trade rate aligns to open rate
        assert ln is not None
        # check close trade rate aligns to close rate or is between high and low
        ln = data_pair.loc[data_pair["date"] == t["close_date"]]
        assert round(ln.iloc[0]["open"], 6) == round(t["close_rate"], 6) or round(
            ln.iloc[0]["low"], 6
        ) < round(t["close_rate"], 6) < round(ln.iloc[0]["high"], 6)


@pytest.mark.parametrize("leverage", [1, 2])
def test_backtest_position_adjustment_detailed(default_conf, fee, mocker, leverage) -> None:
    default_conf["use_exit_signal"] = False
    mocker.patch(f"{EXMS}.get_fee", fee)
    mocker.patch(f"{EXMS}.get_min_pair_stake_amount", return_value=10)
    mocker.patch(f"{EXMS}.get_max_pair_stake_amount", return_value=float("inf"))
    mocker.patch(f"{EXMS}.get_max_leverage", return_value=10)
    mocker.patch(f"{EXMS}.get_maintenance_ratio_and_amt", return_value=(0.1, 0.1))
    mocker.patch("freqtrade.optimize.backtesting.Backtesting._run_funding_fees")

    patch_exchange(mocker)
    default_conf.update(
        {
            "stake_amount": 100.0,
            "dry_run_wallet": 1000.0,
            "strategy": "StrategyTestV3",
            "trading_mode": "futures",
            "margin_mode": "isolated",
        }
    )
    default_conf["pairlists"] = [{"method": "StaticPairList", "allow_inactive": True}]
    backtesting = Backtesting(default_conf)
    backtesting._can_short = True
    backtesting._set_strategy(backtesting.strategylist[0])
    pair = "XRP/USDT:USDT"
    row_enter = [
        pd.Timestamp(year=2020, month=1, day=1, hour=4, minute=0),
        2.1,  # Open
        2.2,  # High
        1.9,  # Low
        2.1,  # Close
        1,  # enter_long
        0,  # exit_long
        0,  # enter_short
        0,  # exit_short
        "",  # enter_tag
        "",  # exit_tag
    ]
    # Exit row - with slightly different values
    row_exit = [
        pd.Timestamp(year=2020, month=1, day=1, hour=5, minute=0),
        2.2,  # Open
        2.3,  # High
        2.0,  # Low
        2.2,  # Close
        1,  # enter_long
        0,  # exit_long
        0,  # enter_short
        0,  # exit_short
        "",  # enter_tag
        "",  # exit_tag
    ]
    backtesting.strategy.leverage = MagicMock(return_value=leverage)
    trade = backtesting._enter_trade(pair, row=row_enter, direction="long")
    current_time = row_enter[0].to_pydatetime()
    assert trade
    assert pytest.approx(trade.stake_amount) == 100.0
    assert pytest.approx(trade.amount) == 47.61904762 * leverage
    assert len(trade.orders) == 1
    backtesting.strategy.adjust_trade_position = MagicMock(return_value=None)
    assert pytest.approx(trade.liquidation_price) == (0.10278333 if leverage == 1 else 1.2122249)

    trade = backtesting._check_adjust_trade_for_candle(trade, row_enter, current_time)
    assert trade
    assert pytest.approx(trade.stake_amount) == 100.0
    assert pytest.approx(trade.amount) == 47.61904762 * leverage
    assert len(trade.orders) == 1
    # Increase position by 100
    backtesting.strategy.adjust_trade_position = MagicMock(return_value=(100, "PartIncrease"))

    trade = backtesting._check_adjust_trade_for_candle(trade, row_enter, current_time)

    liq_price = 0.1038916 if leverage == 1 else 1.2127791
    assert trade
    assert pytest.approx(trade.stake_amount) == 200.0
    assert pytest.approx(trade.amount) == 95.23809524 * leverage
    assert len(trade.orders) == 2
    assert trade.orders[-1].ft_order_tag == "PartIncrease"
    assert pytest.approx(trade.liquidation_price) == liq_price

    # Reduce by more than amount - no change to trade.
    backtesting.strategy.adjust_trade_position = MagicMock(return_value=-500)
    current_time = row_exit[0].to_pydatetime()

    trade = backtesting._check_adjust_trade_for_candle(trade, row_exit, current_time)

    assert trade
    assert pytest.approx(trade.stake_amount) == 200.0
    assert pytest.approx(trade.amount) == 95.23809524 * leverage
    assert len(trade.orders) == 2
    assert trade.nr_of_successful_entries == 2
    assert pytest.approx(trade.liquidation_price) == liq_price

    # Reduce position by 50
    backtesting.strategy.adjust_trade_position = MagicMock(return_value=(-100, "partDecrease"))
    trade = backtesting._check_adjust_trade_for_candle(trade, row_exit, current_time)

    assert trade
    assert pytest.approx(trade.stake_amount) == 100.0
    assert pytest.approx(trade.amount) == 47.61904762 * leverage
    assert len(trade.orders) == 3
    assert trade.orders[-1].ft_order_tag == "partDecrease"
    assert trade.nr_of_successful_entries == 2
    assert trade.nr_of_successful_exits == 1
    assert pytest.approx(trade.liquidation_price) == liq_price

    # Adjust below minimum
    backtesting.strategy.adjust_trade_position = MagicMock(return_value=-99)
    trade = backtesting._check_adjust_trade_for_candle(trade, row_exit, current_time)

    assert trade
    assert pytest.approx(trade.stake_amount) == 100.0
    assert pytest.approx(trade.amount) == 47.61904762 * leverage
    assert len(trade.orders) == 3
    assert trade.nr_of_successful_entries == 2
    assert trade.nr_of_successful_exits == 1
    assert pytest.approx(trade.liquidation_price) == liq_price

    # Adjust to close trade
    backtesting.strategy.adjust_trade_position = MagicMock(return_value=-trade.stake_amount)
    trade = backtesting._check_adjust_trade_for_candle(trade, row_exit, current_time)
    assert trade.is_open is False


@pytest.fixture
def backtesting_min_cost(default_conf_usdt, fee, mocker):
    """Minimum cost of 10 USDT, with an amount precision of 4 XRP."""
    mocker.patch(f"{EXMS}.get_fee", fee)
    mocker.patch(f"{EXMS}.get_max_pair_stake_amount", return_value=float("inf"))
    markets = get_markets()
    markets["XRP/USDT"]["limits"]["cost"]["min"] = 10
    markets["XRP/USDT"]["limits"]["amount"]["min"] = 4
    markets["XRP/USDT"]["precision"] = {"amount": 4, "price": 0.01}
    patch_exchange(mocker, mock_markets=markets)
    mocker.patch(f"{EXMS}.precisionMode", PropertyMock(return_value=TICK_SIZE))
    mocker.patch(f"{EXMS}.precision_mode_price", PropertyMock(return_value=TICK_SIZE))
    default_conf_usdt.update({"stake_amount": 60.0, "strategy": "StrategyTestV3"})
    default_conf_usdt["pairlists"] = [{"method": "StaticPairList", "allow_inactive": True}]
    backtesting = Backtesting(default_conf_usdt)
    backtesting._set_strategy(backtesting.strategylist[0])
    yield backtesting
    Backtesting.cleanup()


def _min_cost_row(hour: int, low: float = 1.9) -> list:
    # date, open, high, low, close, enter_long, exit_long, enter_short, exit_short, tags
    date = pd.Timestamp(year=2020, month=1, day=1, hour=hour, tz="UTC")
    return [date, 2.0, 2.2, low, 2.0, 1, 0, 0, 0, "", ""]


def test_backtest_position_adjustment_min_cost(backtesting_min_cost) -> None:
    backtesting = backtesting_min_cost
    row = _min_cost_row(4)
    current_time = row[0].to_pydatetime()
    trade = backtesting._enter_trade("XRP/USDT", row=row, direction="long")
    # 60 / 2.0 = 30 - truncated to 28
    assert trade.amount == 28

    # The minimum is 10.5 - which would be truncated to 4 XRP (8 USDT)
    adjust_mock = MagicMock(side_effect=lambda min_stake, **kwargs: min_stake)
    backtesting.strategy.adjust_trade_position = adjust_mock
    trade = backtesting._check_adjust_trade_for_candle(trade, row, current_time)
    assert pytest.approx(adjust_mock.call_args.kwargs["min_stake"]) == 16
    assert len(trade.orders) == 2
    assert trade.amount == 36

    # Remaining position is exactly 8 XRP / 16 USDT - which is above the minimum
    adjust_mock = MagicMock(return_value=-28 / 36 * trade.stake_amount - 0.001)
    backtesting.strategy.adjust_trade_position = adjust_mock
    trade = backtesting._check_adjust_trade_for_candle(trade, row, current_time)
    assert len(trade.orders) == 3
    assert trade.amount == 8

    # Remaining position would be 4 XRP / 8 USDT
    adjust_mock = MagicMock(return_value=-4 / 8 * trade.stake_amount - 0.001)
    backtesting.strategy.adjust_trade_position = adjust_mock
    trade = backtesting._check_adjust_trade_for_candle(trade, row, current_time)
    assert len(trade.orders) == 3
    assert trade.amount == 8


@pytest.mark.parametrize("new_rate", [1.6, 1.79, 1.81, 1.95])
def test_backtest_replace_order_min_cost(backtesting_min_cost, new_rate) -> None:
    """Replaced orders keep the amount at the minimum - also if the rate increases."""
    backtesting = backtesting_min_cost
    backtesting.strategy.order_types["entry"] = "limit"
    backtesting.strategy.custom_entry_price = MagicMock(return_value=1.8)
    backtesting.strategy.custom_stake_amount = MagicMock(
        side_effect=lambda min_stake, **kwargs: min_stake
    )
    trade = backtesting._enter_trade("XRP/USDT", row=_min_cost_row(4), direction="long")
    assert trade.has_open_orders
    assert trade.orders[0].amount == 8
    # custom_entry_price isn't used for replaced orders
    backtesting.strategy.custom_entry_price = MagicMock(return_value=2.0)

    backtesting.strategy.adjust_order_price = MagicMock(return_value=new_rate)
    row = _min_cost_row(5, low=1.97)
    assert not backtesting.check_order_replace(trade, trade.orders[0], row[0], row)
    assert len(trade.orders) == 1
    assert trade.orders[0].ft_price == new_rate
    assert trade.orders[0].amount == 8


@pytest.mark.parametrize("is_add", [False, True])
@pytest.mark.parametrize("free_balance,placed", [(16, True), (15, False)])
def test_backtest_replace_order_min_cost_balance(
    backtesting_min_cost, is_add, free_balance, placed
) -> None:
    """Raising the stake of a replaced order must not exceed the available balance."""
    backtesting = backtesting_min_cost
    backtesting.config["tradable_balance_ratio"] = 1.0
    # Filled initial entry of 28 XRP
    position_stake = 56 if is_add else 0
    backtesting.wallets._start_cap["USDT"] = position_stake + free_balance
    backtesting.wallets.update()
    backtesting.strategy.order_types["entry"] = "limit"
    backtesting.config["stake_amount"] = 56 if is_add else 14.5
    row = _min_cost_row(4)
    trade = None
    if is_add:
        trade = backtesting._enter_trade("XRP/USDT", row=row, direction="long")
        assert trade.amount == 28
        backtesting.wallets.update()

    # 8 XRP - 14.4 USDT
    backtesting.strategy.custom_entry_price = MagicMock(return_value=1.8)
    trade = backtesting._enter_trade(
        "XRP/USDT", row=row, direction="long", stake_amount=14.5, trade=trade
    )
    backtesting.wallets.update()
    assert trade.orders[-1].ft_is_open
    assert trade.orders[-1].amount == 8

    # 8 XRP - 15.6 USDT
    backtesting.strategy.adjust_order_price = MagicMock(return_value=1.95)
    row = _min_cost_row(5, low=1.97)
    # Trades without a filled entry are deleted if the order can't be replaced
    assert backtesting.check_order_replace(trade, trade.orders[-1], row[0], row) is (
        not placed and not is_add
    )
    assert trade.has_open_orders is placed
    if placed:
        assert trade.orders[-1].ft_price == 1.95
        assert trade.orders[-1].amount == 8
        used = position_stake if is_add else 15.6
        assert pytest.approx(trade.stake_amount) == used
        if not is_add:
            # The replaced order is part of the total balance
            assert pytest.approx(backtesting.wallets.get_total("USDT")) == free_balance
        available = backtesting.wallets.get_available_stake_amount()
        assert pytest.approx(available) == position_stake + free_balance - used


@pytest.mark.parametrize(
    "is_short,add_rate,high,low,expected_rate",
    [
        (False, 1.9, 2.2, 1.8, 1.9),  # Fills after open
        (False, 2.1, 2.2, 1.8, 2.1),  # Fills at open
        (True, 2.2, 2.3, 1.9, 2.2),  # Fills after open
        (True, 2.1, 2.3, 1.9, 2.1),  # Fills at open
    ],
)
def test_backtest_exit_rate_after_position_adjustment(
    default_conf, fee, mocker, is_short, add_rate, high, low, expected_rate
) -> None:
    mocker.patch(f"{EXMS}.get_fee", fee)
    mocker.patch(f"{EXMS}.get_min_pair_stake_amount", return_value=0.00001)
    mocker.patch(f"{EXMS}.get_max_pair_stake_amount", return_value=float("inf"))
    patch_exchange(mocker)
    default_conf.update(
        {"stake_amount": 100.0, "dry_run_wallet": 1000.0, "strategy": "StrategyTestV3"}
    )
    backtesting = Backtesting(default_conf)
    backtesting._can_short = True
    backtesting._set_strategy(backtesting.strategylist[0])
    strategy = backtesting.strategy
    strategy.position_adjustment_enable = True

    def row(hour):
        date = pd.Timestamp(year=2020, month=1, day=1, hour=hour, tz="UTC")
        return [date, 2.1, high, low, 2.1, 0, 0, 0, 0, "", ""]

    trade = backtesting._enter_trade(
        "UNITTEST/BTC", row=row(4), direction="short" if is_short else "long"
    )
    assert trade.open_rate == 2.1

    strategy.custom_entry_price = MagicMock(return_value=add_rate)
    strategy.adjust_trade_position = MagicMock(return_value=300)
    strategy.custom_exit = MagicMock(return_value="exit")
    backtesting._check_trade_exit(trade, row(5), row(5)[0].to_pydatetime())

    assert trade.nr_of_successful_entries == 2
    # Position adjustment happens at open, the exit after the entry filled
    assert strategy.adjust_trade_position.call_args.kwargs["current_rate"] == 2.1
    assert strategy.custom_exit.call_args.kwargs["current_rate"] == expected_rate
    assert trade.orders[-1].ft_order_side == trade.exit_side
    assert trade.orders[-1].ft_price == expected_rate

    # Next candle uses open again
    assert backtesting._get_current_rate(row(6), trade, row(6)[0].to_pydatetime()) == 2.1


@pytest.mark.parametrize("is_short,entry_rate", [(False, 1.9), (True, 2.2)])
def test_backtest_position_adjustment_rate_after_entry(
    default_conf, fee, mocker, is_short, entry_rate
) -> None:
    mocker.patch(f"{EXMS}.get_fee", fee)
    mocker.patch(f"{EXMS}.get_min_pair_stake_amount", return_value=0.00001)
    mocker.patch(f"{EXMS}.get_max_pair_stake_amount", return_value=float("inf"))
    patch_exchange(mocker)
    default_conf.update(
        {"stake_amount": 100.0, "dry_run_wallet": 1000.0, "strategy": "StrategyTestV3"}
    )
    backtesting = Backtesting(default_conf)
    backtesting._can_short = True
    backtesting._set_strategy(backtesting.strategylist[0])
    strategy = backtesting.strategy
    date = pd.Timestamp(year=2020, month=1, day=1, hour=4, tz="UTC")
    row = [date, 2.1, 2.3, 1.8, 2.1, 0, 0, 0, 0, "", ""]

    # Entry fills after open
    strategy.custom_entry_price = MagicMock(return_value=entry_rate)
    trade = backtesting._enter_trade(
        "UNITTEST/BTC", row=row, direction="short" if is_short else "long"
    )
    assert trade.open_rate == entry_rate

    # Adjustment on the same candle is proposed at the entry price - not at open
    strategy.custom_entry_price = MagicMock(
        side_effect=lambda proposed_rate, **kwargs: proposed_rate
    )
    strategy.adjust_trade_position = MagicMock(return_value=100)
    backtesting._check_adjust_trade_for_candle(trade, row, date.to_pydatetime())

    assert strategy.adjust_trade_position.call_args.kwargs["current_rate"] == entry_rate
    assert trade.nr_of_successful_entries == 2
    assert trade.orders[-1].ft_price == entry_rate
