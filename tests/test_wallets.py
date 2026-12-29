# pragma pylint: disable=missing-docstring
from copy import deepcopy
from unittest.mock import MagicMock

import pytest
from sqlalchemy import select

from freqtrade.constants import UNLIMITED_STAKE_AMOUNT
from freqtrade.exceptions import DependencyException
from freqtrade.exchange.exchange_utils import TICK_SIZE
from freqtrade.persistence import LocalTrade, Order, Trade, WalletHistory
from freqtrade.util import dt_now
from freqtrade.wallets import PositionWallet, Wallet, Wallets
from tests.conftest import (
    EXMS,
    create_mock_trades,
    create_mock_trades_usdt,
    get_patched_freqtradebot,
    log_has_re,
    patch_wallet,
)


def test_sync_wallet_at_boot(mocker, default_conf):
    default_conf["dry_run"] = False
    mocker.patch.multiple(
        EXMS,
        get_balances=MagicMock(
            return_value={
                "BNT": {"free": 1.0, "used": 2.0, "total": 3.0},
                "GAS": {"free": 0.260739, "used": 0.0, "total": 0.260739},
                "USDT": {"free": 20, "used": 20, "total": 40},
            }
        ),
    )

    freqtrade = get_patched_freqtradebot(mocker, default_conf)

    assert len(freqtrade.wallets._wallets) == 3
    assert freqtrade.wallets._wallets["BNT"].free == 1.0
    assert freqtrade.wallets._wallets["BNT"].used == 2.0
    assert freqtrade.wallets._wallets["BNT"].total == 3.0
    assert freqtrade.wallets._wallets["GAS"].free == 0.260739
    assert freqtrade.wallets._wallets["GAS"].used == 0.0
    assert freqtrade.wallets._wallets["GAS"].total == 0.260739
    assert freqtrade.wallets.get_free("BNT") == 1.0
    assert "USDT" in freqtrade.wallets._wallets
    assert freqtrade.wallets._last_wallet_refresh is not None
    mocker.patch.multiple(
        EXMS,
        get_balances=MagicMock(
            return_value={
                "BNT": {"free": 1.2, "used": 1.9, "total": 3.5},
                "GAS": {"free": 0.270739, "used": 0.1, "total": 0.260439},
            }
        ),
    )

    freqtrade.wallets.update()

    # USDT is missing from the 2nd result - so should not be in this either.
    assert len(freqtrade.wallets._wallets) == 2
    assert freqtrade.wallets._wallets["BNT"].free == 1.2
    assert freqtrade.wallets._wallets["BNT"].used == 1.9
    assert freqtrade.wallets._wallets["BNT"].total == 3.5
    assert freqtrade.wallets._wallets["GAS"].free == 0.270739
    assert freqtrade.wallets._wallets["GAS"].used == 0.1
    assert freqtrade.wallets._wallets["GAS"].total == 0.260439
    assert freqtrade.wallets.get_free("GAS") == 0.270739
    assert freqtrade.wallets.get_used("GAS") == 0.1
    assert freqtrade.wallets.get_total("GAS") == 0.260439
    assert freqtrade.wallets.get_owned("GAS/USDT", "GAS") == 0.260439
    update_mock = mocker.patch("freqtrade.wallets.Wallets._update_live")
    freqtrade.wallets.update(False)
    assert update_mock.call_count == 0
    freqtrade.wallets.update()
    assert update_mock.call_count == 1

    assert freqtrade.wallets.get_free("NOCURRENCY") == 0
    assert freqtrade.wallets.get_used("NOCURRENCY") == 0
    assert freqtrade.wallets.get_total("NOCURRENCY") == 0
    assert freqtrade.wallets.get_owned("NOCURRENCY/USDT", "NOCURRENCY") == 0


def test_sync_wallet_missing_data(mocker, default_conf):
    default_conf["dry_run"] = False
    mocker.patch.multiple(
        EXMS,
        get_balances=MagicMock(
            return_value={
                "BNT": {"free": 1.0, "used": 2.0, "total": 3.0},
                "GAS": {"free": 0.260739, "total": 0.260739},
            }
        ),
    )

    freqtrade = get_patched_freqtradebot(mocker, default_conf)

    assert len(freqtrade.wallets._wallets) == 2
    assert freqtrade.wallets._wallets["BNT"].free == 1.0
    assert freqtrade.wallets._wallets["BNT"].used == 2.0
    assert freqtrade.wallets._wallets["BNT"].total == 3.0
    assert freqtrade.wallets._wallets["GAS"].free == 0.260739
    assert freqtrade.wallets._wallets["GAS"].used == 0.0
    assert freqtrade.wallets._wallets["GAS"].total == 0.260739
    assert freqtrade.wallets.get_free("GAS") == 0.260739


def test_get_trade_stake_amount_no_stake_amount(default_conf, mocker) -> None:
    patch_wallet(mocker, free=default_conf["stake_amount"] * 0.5)
    freqtrade = get_patched_freqtradebot(mocker, default_conf)

    with pytest.raises(DependencyException, match=r".*stake amount.*"):
        freqtrade.wallets.get_trade_stake_amount("ETH/BTC", 1)


@pytest.mark.parametrize(
    "balance_ratio,capital,result1,result2",
    [
        (1, None, 50, 66.66666),
        (0.99, None, 49.5, 66.0),
        (0.50, None, 25, 33.3333),
        # Tests with capital ignore balance_ratio
        (1, 100, 50, 0.0),
        (0.99, 200, 50, 66.66666),
        (0.99, 150, 50, 50),
        (0.50, 50, 25, 0.0),
        (0.50, 10, 5, 0.0),
    ],
)
def test_get_trade_stake_amount_unlimited_amount(
    default_conf,
    ticker,
    balance_ratio,
    capital,
    result1,
    result2,
    limit_buy_order_open,
    fee,
    mocker,
) -> None:
    mocker.patch.multiple(
        EXMS,
        fetch_ticker=ticker,
        create_order=MagicMock(return_value=limit_buy_order_open),
        get_fee=fee,
    )

    conf = deepcopy(default_conf)
    conf["stake_amount"] = UNLIMITED_STAKE_AMOUNT
    conf["dry_run_wallet"] = 100
    conf["tradable_balance_ratio"] = balance_ratio
    if capital is not None:
        conf["available_capital"] = capital

    freqtrade = get_patched_freqtradebot(mocker, conf)

    # no open trades, order amount should be 'balance / max_open_trades'
    result = freqtrade.wallets.get_trade_stake_amount("ETH/USDT", 2)
    assert result == result1

    # create one trade, order amount should be 'balance / (max_open_trades - num_open_trades)'
    freqtrade.execute_entry("ETH/USDT", result)

    result = freqtrade.wallets.get_trade_stake_amount("LTC/USDT", 2)
    assert result == result1

    # create 2 trades, order amount should be None
    freqtrade.execute_entry("LTC/BTC", result)

    result = freqtrade.wallets.get_trade_stake_amount("XRP/USDT", 2)
    assert result == 0

    freqtrade.config["dry_run_wallet"] = 200
    freqtrade.wallets._start_cap["BTC"] = 200
    result = freqtrade.wallets.get_trade_stake_amount("XRP/USDT", 3)
    assert round(result, 4) == round(result2, 4)

    # set max_open_trades = None, so do not trade
    result = freqtrade.wallets.get_trade_stake_amount("NEO/USDT", 0)
    assert result == 0


@pytest.mark.parametrize(
    "stake_amount,min_stake,stake_available,max_stake,trade_amount,expected",
    [
        (22, 11, 50, 10000, None, 22),
        (100, 11, 500, 10000, None, 100),
        (1000, 11, 500, 10000, None, 500),  # Above stake_available
        (700, 11, 1000, 400, None, 400),  # Above max_stake, below stake available
        (20, 15, 10, 10000, None, 0),  # Minimum stake > stake_available
        (9, 11, 100, 10000, None, 11),  # Below min stake
        (1, 15, 10, 10000, None, 0),  # Below min stake and min_stake > stake_available
        (20, 50, 100, 10000, None, 0),  # Below min stake and stake * 1.3 > min_stake
        (1000, None, 1000, 10000, None, 1000),  # No min-stake-amount could be determined
        # Rebuy - resulting in too high stake amount. Adjusting.
        (2000, 15, 2000, 3000, 1500, 1500),
        ("undefined", 15, 100, 10000, None, 0),  # string stake amount
        ("22.2", 15, 100, 10000, None, 0),  # string stake amount but as float
    ],
)
def test_validate_stake_amount(
    mocker,
    default_conf,
    stake_amount,
    min_stake,
    stake_available,
    max_stake,
    trade_amount,
    expected,
):
    freqtrade = get_patched_freqtradebot(mocker, default_conf)

    mocker.patch(
        "freqtrade.wallets.Wallets.get_available_stake_amount", return_value=stake_available
    )
    res = freqtrade.wallets.validate_stake_amount(
        "XRP/USDT", stake_amount, min_stake, max_stake, trade_amount
    )
    assert res == expected


@pytest.mark.parametrize(
    "available_capital,closed_profit,open_stakes,free,expected",
    [
        (None, 10, 100, 910, 1000),
        (None, 0, 0, 2500, 2500),
        (None, 500, 0, 2500, 2000),
        (None, -70, 0, 1930, 2000),
        # Only available balance matters when it's set.
        (100, 0, 0, 0, 100),
        (1000, 0, 2, 5, 1000),
        (1235, 2250, 2, 5, 1235),
        (1235, -2250, 2, 5, 1235),
    ],
)
def test_get_starting_balance(
    mocker, default_conf, available_capital, closed_profit, open_stakes, free, expected
):
    if available_capital:
        default_conf["available_capital"] = available_capital
    mocker.patch(
        "freqtrade.persistence.models.Trade.get_total_closed_profit", return_value=closed_profit
    )
    mocker.patch(
        "freqtrade.persistence.models.Trade.total_open_trades_stakes", return_value=open_stakes
    )
    mocker.patch("freqtrade.wallets.Wallets.get_free", return_value=free)

    freqtrade = get_patched_freqtradebot(mocker, default_conf)

    assert freqtrade.wallets.get_starting_balance() == expected * (1 if available_capital else 0.99)


def test_sync_wallet_futures_live(mocker, default_conf):
    default_conf["dry_run"] = False
    default_conf["trading_mode"] = "futures"
    default_conf["margin_mode"] = "isolated"
    mock_result = [
        {
            "symbol": "ETH/USDT:USDT",
            "timestamp": None,
            "datetime": None,
            "initialMargin": 0.0,
            "initialMarginPercentage": None,
            "maintenanceMargin": 0.0,
            "maintenanceMarginPercentage": 0.005,
            "entryPrice": 0.0,
            "notional": 100.0,
            "leverage": 5.0,
            "unrealizedPnl": 0.0,
            "contracts": 100.0,
            "contractSize": 1,
            "marginRatio": None,
            "liquidationPrice": 0.0,
            "markPrice": 2896.41,
            "collateral": 20,
            "marginType": "isolated",
            "side": "short",
            "percentage": None,
        },
        {
            "symbol": "ADA/USDT:USDT",
            "timestamp": None,
            "datetime": None,
            "initialMargin": 0.0,
            "initialMarginPercentage": None,
            "maintenanceMargin": 0.0,
            "maintenanceMarginPercentage": 0.005,
            "entryPrice": 0.0,
            "notional": 100.0,
            "leverage": 5.0,
            "unrealizedPnl": 0.0,
            "contracts": 100.0,
            "contractSize": 1,
            "marginRatio": None,
            "liquidationPrice": 0.0,
            "markPrice": 0.91,
            "collateral": 20,
            "marginType": "isolated",
            "side": "short",
            "percentage": None,
        },
        {
            # Closed position
            "symbol": "SOL/BUSD:BUSD",
            "timestamp": None,
            "datetime": None,
            "initialMargin": 0.0,
            "initialMarginPercentage": None,
            "maintenanceMargin": 0.0,
            "maintenanceMarginPercentage": 0.005,
            "entryPrice": 0.0,
            "notional": 0.0,
            "leverage": 5.0,
            "unrealizedPnl": 0.0,
            "contracts": 0.0,
            "contractSize": 1,
            "marginRatio": None,
            "liquidationPrice": 0.0,
            "markPrice": 15.41,
            "collateral": 0.0,
            "marginType": "isolated",
            "side": "short",
            "percentage": None,
        },
        {
            # Cross position without liquidation price - binance reports collateral 0
            "id": None,
            "symbol": "WLD/USDT:USDT",
            "contracts": 5.0,
            "contractSize": 1.0,
            "unrealizedPnl": 0.2365,
            "leverage": 5.0,
            "liquidationPrice": None,
            "collateral": 0.0,
            "notional": 11.978,
            "markPrice": 2.3956,
            "entryPrice": 2.3483,
            "timestamp": 1722062678998,
            "initialMargin": 2.3956,
            "initialMarginPercentage": 0.2,
            "maintenanceMargin": None,
            "maintenanceMarginPercentage": None,
            "marginRatio": None,
            "datetime": "2024-07-27T06:44:38.998Z",
            "marginMode": "cross",
            "marginType": "cross",
            "side": "long",
            "hedged": False,
            "percentage": 9.87,
            "stopLossPrice": None,
            "takeProfitPrice": None,
        },
    ]
    mocker.patch.multiple(
        EXMS,
        get_balances=MagicMock(
            return_value={
                "USDT": {"free": 900, "used": 100, "total": 1000},
            }
        ),
        fetch_positions=MagicMock(return_value=mock_result),
    )

    freqtrade = get_patched_freqtradebot(mocker, default_conf)

    assert len(freqtrade.wallets._wallets) == 1
    assert len(freqtrade.wallets._positions) == 3

    assert "USDT" in freqtrade.wallets._wallets
    assert "ETH/USDT:USDT" in freqtrade.wallets._positions
    assert freqtrade.wallets._last_wallet_refresh is not None
    assert freqtrade.wallets.get_owned("ETH/USDT:USDT", "ETH") == 1000
    assert freqtrade.wallets.get_owned("SOL/USDT:USDT", "SOL") == 0
    assert freqtrade.wallets.get_owned("WLD/USDT:USDT", "WLD") == 5.0
    assert freqtrade.wallets._positions["WLD/USDT:USDT"].collateral == 2.3956

    # Remove ETH/USDT:USDT position
    del mock_result[0]
    freqtrade.wallets.update()
    assert len(freqtrade.wallets._positions) == 2
    assert "ETH/USDT:USDT" not in freqtrade.wallets._positions


@pytest.mark.parametrize("includes_upnl", [True, False])
def test_sync_wallet_futures_live_unrealized_pnl(mocker, default_conf_usdt, includes_upnl):

    # Wallet.total for the stake currency must never contain the unrealized PnL of open
    # positions - exchanges reporting account equity get normalized back to wallet balance.
    default_conf_usdt["dry_run"] = False
    default_conf_usdt["trading_mode"] = "futures"
    default_conf_usdt["margin_mode"] = "isolated"
    mock_result = [
        {
            "symbol": "ETH/USDT:USDT",
            "initialMargin": 100.0,
            "leverage": 5.0,
            "unrealizedPnl": 30.0,
            "contracts": 100.0,
            "contractSize": 1,
            "collateral": 130.0,
            "side": "long",
        },
        {
            "symbol": "ADA/USDT:USDT",
            "initialMargin": 50.0,
            "leverage": 5.0,
            "unrealizedPnl": -12.5,
            "contracts": 100.0,
            "contractSize": 1,
            "collateral": 37.5,
            "side": "short",
        },
    ]
    mocker.patch.multiple(
        EXMS,
        get_balances=MagicMock(return_value={"USDT": {"free": 850, "used": 150, "total": 1017.5}}),
        fetch_positions=MagicMock(return_value=mock_result),
        balance_includes_unrealized_pnl=MagicMock(return_value=includes_upnl),
    )
    freqtrade = get_patched_freqtradebot(mocker, default_conf_usdt)
    wallets = freqtrade.wallets

    # Position uPnL is taken from the exchange, never from initialMargin/collateral.
    assert wallets._positions["ETH/USDT:USDT"].unrealized_pnl == 30.0
    assert wallets._positions["ADA/USDT:USDT"].unrealized_pnl == -12.5
    assert wallets._positions["ETH/USDT:USDT"].collateral == 100.0

    # 1017.5 is equity (wallet balance 1000 + 17.5 uPnL) - strip it only where it's there.
    assert wallets.get_total("USDT") == (1000.0 if includes_upnl else 1017.5)
    # free/used are untouched either way.
    assert wallets.get_free("USDT") == 850
    assert wallets.get_used("USDT") == 150


def test_sync_wallet_futures_live_no_positions_unchanged(mocker, default_conf_usdt):
    """Without open positions there is no uPnL to strip, whatever the exchange reports."""
    default_conf_usdt["dry_run"] = False
    default_conf_usdt["trading_mode"] = "futures"
    default_conf_usdt["margin_mode"] = "isolated"
    mocker.patch.multiple(
        EXMS,
        get_balances=MagicMock(return_value={"USDT": {"free": 1000, "used": 0, "total": 1000}}),
        fetch_positions=MagicMock(return_value=[]),
        balance_includes_unrealized_pnl=MagicMock(return_value=True),
    )
    freqtrade = get_patched_freqtradebot(mocker, default_conf_usdt)
    assert freqtrade.wallets.get_total("USDT") == 1000


def test_sync_wallet_dry_zero_realized_profit(mocker, default_conf_usdt):
    default_conf_usdt["dry_run_wallet"] = 1000
    trade = LocalTrade(
        pair="ETH/USDT",
        stake_amount=300,
        open_rate=100,
        amount=3,
        is_open=True,
        open_date=dt_now(),
        fee_open=0,
        fee_close=0,
        leverage=1,
        price_precision=0.01,
        precision_mode_price=TICK_SIZE,
    )
    mocker.patch("freqtrade.wallets.Trade.get_trades_proxy", return_value=[trade])
    mocker.patch("freqtrade.wallets.Trade.get_total_closed_profit", return_value=0)
    exchange = MagicMock()
    exchange.get_proxy_coin.return_value = "USDT"
    exchange.get_pair_base_currency.return_value = "ETH"
    wallets = Wallets(default_conf_usdt, exchange)

    for idx, (side, amount, price, free) in enumerate(
        [("buy", 3, 100, 700), ("sell", 1, 110, 810), ("sell", 1, 90, 900)]
    ):
        trade.orders.append(
            Order(
                ft_order_side=side,
                ft_pair=trade.pair,
                order_id=f"order_{idx}",
                ft_is_open=False,
                ft_amount=amount,
                ft_price=price,
                status="closed",
                symbol=trade.pair,
                order_type="market",
                side=side,
                price=price,
                average=price,
                filled=amount,
                remaining=0,
                cost=amount * price,
                order_date=trade.open_date,
                order_filled_date=trade.open_date,
            )
        )
        trade.recalc_trade_from_orders()
        wallets.update()
        assert wallets.get_free("USDT") == free

    assert trade.realized_profit == 0
    assert wallets.get_free("ETH") == 1


def test_sync_wallet_dry(mocker, default_conf_usdt, fee):
    default_conf_usdt["dry_run"] = True
    freqtrade = get_patched_freqtradebot(mocker, default_conf_usdt)
    assert len(freqtrade.wallets._wallets) == 1
    assert len(freqtrade.wallets._positions) == 0
    assert freqtrade.wallets.get_total("USDT") == 1000

    create_mock_trades_usdt(fee, is_short=None)

    freqtrade.wallets.update()

    assert len(freqtrade.wallets._wallets) == 5
    assert len(freqtrade.wallets._positions) == 0
    bal = freqtrade.wallets.get_all_balances()
    # NEO trade is not filled yet.
    assert bal["NEO"].total == 0
    assert bal["XRP"].total == 10
    assert bal["LTC"].total == 2
    usdt_bal = bal["USDT"]
    assert usdt_bal.free == 922.74
    assert usdt_bal.total == 942.74
    assert usdt_bal.used == 20.0
    # sum of used and free should be total.
    assert usdt_bal.total == usdt_bal.free + usdt_bal.used

    assert (
        freqtrade.wallets.get_starting_balance()
        == default_conf_usdt["dry_run_wallet"] * default_conf_usdt["tradable_balance_ratio"]
    )
    total = freqtrade.wallets.get_total("LTC")
    free = freqtrade.wallets.get_free("LTC")
    used = freqtrade.wallets.get_used("LTC")
    assert used != 0
    assert free + used == total


def test_sync_wallet_dry_pending_position_adjustment(mocker, default_conf_usdt):
    default_conf_usdt["dry_run_wallet"] = 71
    trade = LocalTrade(
        pair="XRP/USDT",
        stake_amount=56,
        open_rate=2.0,
        amount=0,
        is_open=True,
        open_date=dt_now(),
        fee_open=0,
        fee_close=0,
        leverage=1,
        price_precision=0.01,
        precision_mode_price=TICK_SIZE,
    )
    mocker.patch("freqtrade.wallets.Trade.get_trades_proxy", return_value=[trade])
    mocker.patch("freqtrade.wallets.Trade.get_total_closed_profit", return_value=0)
    exchange = MagicMock()
    exchange.get_proxy_coin.return_value = "USDT"
    exchange.get_pair_base_currency.return_value = "XRP"
    wallets = Wallets(default_conf_usdt, exchange)

    def add_entry(amount, price):
        order = Order(
            ft_order_side="buy",
            ft_pair=trade.pair,
            order_id=f"order_{price}",
            ft_is_open=True,
            ft_amount=amount,
            ft_price=price,
            status="open",
            symbol=trade.pair,
            order_type="limit",
            side="buy",
            price=price,
            amount=amount,
            filled=0,
            remaining=amount,
            order_date=trade.open_date,
        )
        order._trade_bt = trade
        trade.orders.append(order)
        return order

    def assert_usdt(free, used, total):
        wallets.update()
        assert pytest.approx(wallets.get_free("USDT")) == free
        assert pytest.approx(wallets.get_used("USDT")) == used
        assert pytest.approx(wallets.get_total("USDT")) == total

    # First entry - trade.stake_amount contains the unfilled order
    order = add_entry(28, 2.0)
    assert_usdt(free=15, used=56, total=71)
    order.close_bt_order(dt_now(), trade)
    assert_usdt(free=15, used=0, total=15)

    # Additional entry - only part of trade.stake_amount once it filled
    order = add_entry(8, 1.8)
    assert_usdt(free=0.6, used=14.4, total=15)
    order.close_bt_order(dt_now(), trade)
    assert_usdt(free=0.6, used=0, total=0.6)
    assert wallets.get_total("XRP") == 36


def test_sync_wallet_futures_dry(mocker, default_conf, fee):
    default_conf["dry_run"] = True
    default_conf["trading_mode"] = "futures"
    default_conf["margin_mode"] = "isolated"
    freqtrade = get_patched_freqtradebot(mocker, default_conf)
    assert len(freqtrade.wallets._wallets) == 1
    assert len(freqtrade.wallets._positions) == 0

    create_mock_trades(fee, is_short=None)

    freqtrade.wallets.update()

    assert len(freqtrade.wallets._wallets) == 1
    assert len(freqtrade.wallets._positions) == 4
    positions = freqtrade.wallets.get_all_positions()
    assert positions["ETH/BTC"].side == "short"
    assert positions["ETC/BTC"].side == "long"
    assert positions["XRP/BTC"].side == "long"
    assert positions["LTC/BTC"].side == "short"

    assert (
        freqtrade.wallets.get_starting_balance()
        == default_conf["dry_run_wallet"] * default_conf["tradable_balance_ratio"]
    )
    total = freqtrade.wallets.get_total("BTC")
    free = freqtrade.wallets.get_free("BTC")
    used = freqtrade.wallets.get_used("BTC")
    assert free + used == total


def test_check_exit_amount(mocker, default_conf, fee):
    freqtrade = get_patched_freqtradebot(mocker, default_conf)
    update_mock = mocker.patch("freqtrade.wallets.Wallets.update")
    total_mock = mocker.patch("freqtrade.wallets.Wallets.get_total", return_value=50.0)

    create_mock_trades(fee, is_short=None)
    trade = Trade.session.scalars(select(Trade)).first()
    assert trade.amount == 50.0

    assert freqtrade.wallets.check_exit_amount(trade) is True
    assert update_mock.call_count == 0
    assert total_mock.call_count == 1

    update_mock.reset_mock()
    # Reduce returned amount to below the trade amount - which should
    # trigger a wallet update and return False, triggering "order refinding"
    total_mock = mocker.patch("freqtrade.wallets.Wallets.get_total", return_value=40)
    assert freqtrade.wallets.check_exit_amount(trade) is False
    assert update_mock.call_count == 1
    assert total_mock.call_count == 2


def test_check_exit_amount_futures(mocker, default_conf, fee):
    default_conf["trading_mode"] = "futures"
    default_conf["margin_mode"] = "isolated"
    freqtrade = get_patched_freqtradebot(mocker, default_conf)
    total_mock = mocker.patch("freqtrade.wallets.Wallets.get_total", return_value=50)

    create_mock_trades(fee, is_short=None)
    trade = Trade.session.scalars(select(Trade)).first()
    trade.trading_mode = "futures"
    assert trade.amount == 50

    assert freqtrade.wallets.check_exit_amount(trade) is True
    assert total_mock.call_count == 0

    update_mock = mocker.patch("freqtrade.wallets.Wallets.update")
    trade.amount = 150
    # Reduce returned amount to below the trade amount - which should
    # trigger a wallet update and return False, triggering "order refinding"
    assert freqtrade.wallets.check_exit_amount(trade) is False
    assert total_mock.call_count == 0
    assert update_mock.call_count == 1


@pytest.mark.parametrize(
    "config,wallets",
    [
        (
            {"stake_currency": "USDT", "dry_run_wallet": 1000.0},
            {"USDT": {"currency": "USDT", "free": 1000.0, "used": 0.0, "total": 1000.0}},
        ),
        (
            {"stake_currency": "USDT", "dry_run_wallet": {"USDT": 1000.0, "BTC": 0.1, "ETH": 2.0}},
            {
                "USDT": {"currency": "USDT", "free": 1000.0, "used": 0.0, "total": 1000.0},
                "BTC": {"currency": "BTC", "free": 0.1, "used": 0.0, "total": 0.1},
                "ETH": {"currency": "ETH", "free": 2.0, "used": 0.0, "total": 2.0},
            },
        ),
        (
            {
                "stake_currency": "USDT",
                "margin_mode": "cross",
                "dry_run_wallet": {"USDC": 1000.0, "BTC": 0.1, "ETH": 2.0},
            },
            {
                # USDT wallet should be created with 0 balance, but Free balance, since
                # it's converted from the other currencies
                "USDT": {"currency": "USDT", "free": 4200.0, "used": 0.0, "total": 0.0},
                "USDC": {"currency": "USDC", "free": 1000.0, "used": 0.0, "total": 1000.0},
                "BTC": {"currency": "BTC", "free": 0.1, "used": 0.0, "total": 0.1},
                "ETH": {"currency": "ETH", "free": 2.0, "used": 0.0, "total": 2.0},
            },
        ),
        (
            {
                "stake_currency": "USDT",
                "margin_mode": "cross",
                "dry_run_wallet": {"USDT": 500, "USDC": 1000.0, "BTC": 0.1, "ETH": 2.0},
            },
            {
                # USDT wallet should be created with 500 balance, but Free balance, since
                # it's converted from the other currencies
                "USDT": {"currency": "USDT", "free": 4700.0, "used": 0.0, "total": 500.0},
                "USDC": {"currency": "USDC", "free": 1000.0, "used": 0.0, "total": 1000.0},
                "BTC": {"currency": "BTC", "free": 0.1, "used": 0.0, "total": 0.1},
                "ETH": {"currency": "ETH", "free": 2.0, "used": 0.0, "total": 2.0},
            },
        ),
        (
            # Same as above, but without cross
            {
                "stake_currency": "USDT",
                "dry_run_wallet": {"USDT": 500, "USDC": 1000.0, "BTC": 0.1, "ETH": 2.0},
            },
            {
                # No "free" transfer for USDT wallet
                "USDT": {"currency": "USDT", "free": 500.0, "used": 0.0, "total": 500.0},
                "USDC": {"currency": "USDC", "free": 1000.0, "used": 0.0, "total": 1000.0},
                "BTC": {"currency": "BTC", "free": 0.1, "used": 0.0, "total": 0.1},
                "ETH": {"currency": "ETH", "free": 2.0, "used": 0.0, "total": 2.0},
            },
        ),
        (
            # Same as above, but with futures and cross
            {
                "stake_currency": "USDT",
                "margin_mode": "cross",
                "trading_mode": "futures",
                "dry_run_wallet": {"USDT": 500, "USDC": 1000.0, "BTC": 0.1, "ETH": 2.0},
            },
            {
                # USDT wallet should be created with 500 balance, but Free balance, since
                # it's converted from the other currencies
                "USDT": {"currency": "USDT", "free": 4700.0, "used": 0.0, "total": 500.0},
                "USDC": {"currency": "USDC", "free": 1000.0, "used": 0.0, "total": 1000.0},
                "BTC": {"currency": "BTC", "free": 0.1, "used": 0.0, "total": 0.1},
                "ETH": {"currency": "ETH", "free": 2.0, "used": 0.0, "total": 2.0},
            },
        ),
    ],
)
def test_dry_run_wallet_initialization(mocker, default_conf_usdt, config, wallets):
    default_conf_usdt.update(config)
    mocker.patch(
        f"{EXMS}.get_tickers",
        return_value={
            "USDC/USDT": {"last": 1.0},
            "BTC/USDT": {"last": 20_000.0},
            "ETH/USDT": {"last": 1100.0},
        },
    )
    freqtrade = get_patched_freqtradebot(mocker, default_conf_usdt)
    stake_currency = config["stake_currency"]
    # Verify each wallet matches the expected values
    for currency, expected_wallet in wallets.items():
        wallet = freqtrade.wallets._wallets[currency]
        assert wallet.currency == expected_wallet["currency"]
        assert wallet.free == expected_wallet["free"]
        assert wallet.used == expected_wallet["used"]
        assert wallet.total == expected_wallet["total"]

    # Verify no extra wallets were created
    assert len(freqtrade.wallets._wallets) == len(wallets)

    # Create a trade and verify the new currency is added to the wallets
    mocker.patch(f"{EXMS}.get_min_pair_stake_amount", return_value=0.0)
    mocker.patch(f"{EXMS}.get_rate", return_value=2.22)
    mocker.patch(
        f"{EXMS}.fetch_ticker",
        return_value={
            "bid": 0.20,
            "ask": 0.22,
            "last": 0.22,
        },
    )
    # Without position, collateral will be the same as free
    assert freqtrade.wallets.get_collateral() == freqtrade.wallets.get_free(stake_currency)
    freqtrade.execute_entry("NEO/USDT", 100.0)

    # Update wallets and verify NEO is now included
    freqtrade.wallets.update()
    if default_conf_usdt["trading_mode"] != "futures":
        assert "NEO" in freqtrade.wallets._wallets

        assert freqtrade.wallets._wallets["NEO"].total == 45.04504504  # 100 USDT / 0.22
        assert freqtrade.wallets._wallets["NEO"].used == 0.0
        assert freqtrade.wallets._wallets["NEO"].free == 45.04504504
        assert freqtrade.wallets.get_collateral() == freqtrade.wallets.get_free(stake_currency)
        # Verify USDT wallet was reduced by trade amount
        assert (
            pytest.approx(freqtrade.wallets._wallets[stake_currency].total)
            == wallets[stake_currency]["total"] - 100.0
        )
        assert len(freqtrade.wallets._wallets) == len(wallets) + 1  # Original wallets + NEO
    else:
        # Futures mode
        assert "NEO" not in freqtrade.wallets._wallets
        assert freqtrade.wallets._positions["NEO/USDT"].position == 45.04504504
        assert pytest.approx(freqtrade.wallets._positions["NEO/USDT"].collateral) == 100

        # Verify USDT wallet's free was reduced by trade amount
        assert (
            pytest.approx(freqtrade.wallets.get_collateral())
            == freqtrade.wallets.get_free(stake_currency) + 100
        )
        assert (
            pytest.approx(freqtrade.wallets._wallets[stake_currency].free)
            == wallets[stake_currency]["free"] - 100.0
        )


@pytest.mark.usefixtures("init_persistence")
def test_record_wallet_state_stores_wallet_history(mocker, default_conf_usdt):
    freqtrade = get_patched_freqtradebot(mocker, default_conf_usdt)
    stake_currency = default_conf_usdt["stake_currency"]
    freqtrade.wallets._wallets = {
        stake_currency: Wallet(stake_currency, free=100.0, used=50, total=150),
        "BTC": Wallet("BTC", free=2.0, used=1.0, total=3.0),
    }
    freqtrade.wallets._positions = {
        "ETH/USDT:USDT": PositionWallet(
            symbol="ETH/USDT:USDT",
            position=0.8,
            collateral=1.0,
            leverage=3.0,
            side="long",
        )
    }

    conversion_rates = {stake_currency: 1.0, "BTC": 70000, "ETH": 2500.1}
    mocker.patch.object(
        freqtrade.exchange,
        "get_conversion_rate",
        side_effect=lambda currency, *args, **kwargs: conversion_rates.get(currency, 1.0),
    )
    mocker.patch(
        "freqtrade.persistence.trade_model.Trade.get_open_trades",
        return_value=[
            MagicMock(pair="ETH/USDT:USDT", safe_base_currency="ETH"),
        ],
    )

    freqtrade.wallets.record_wallet_state()

    wallet_entries = WalletHistory.session.query(WalletHistory).all()
    assert len(wallet_entries) == 3
    assert "total_quote" in repr(wallet_entries[0])
    assert "WalletHistory(" in repr(wallet_entries[0])

    records_by_currency = {entry.currency: entry for entry in wallet_entries}
    assert records_by_currency[stake_currency].balance == 149
    assert records_by_currency[stake_currency].rate == 1.0
    assert records_by_currency["BTC"].rate == 70000
    assert records_by_currency["BTC"].balance == 3
    assert not records_by_currency["BTC"].bot_managed
    assert records_by_currency["ETH/USDT:USDT"].balance == 0.8
    assert records_by_currency["ETH/USDT:USDT"].rate == 2500.1
    assert records_by_currency["ETH/USDT:USDT"].bot_managed is True


@pytest.mark.usefixtures("init_persistence")
@pytest.mark.parametrize("leverage", [1.0, 3.0])
@pytest.mark.parametrize("side", ["long", "short"])
def test_record_wallet_state_unfilled_position(mocker, default_conf_usdt, leverage, side):
    freqtrade = get_patched_freqtradebot(mocker, default_conf_usdt)
    stake_currency = default_conf_usdt["stake_currency"]
    freqtrade.wallets._wallets = {
        stake_currency: Wallet(stake_currency, free=130.0, used=20.0, total=150.0),
    }
    freqtrade.wallets._positions = {
        "ETH/USDT:USDT": PositionWallet(
            symbol="ETH/USDT:USDT",
            position=0.0,
            collateral=20.0,
            leverage=leverage,
            side=side,
        )
    }
    mocker.patch.object(
        freqtrade.exchange,
        "get_conversion_rate",
        side_effect=lambda currency, *args, **kwargs: 2500.1 if currency == "ETH" else 1.0,
    )
    mocker.patch(
        "freqtrade.persistence.trade_model.Trade.get_open_trades",
        return_value=[MagicMock(pair="ETH/USDT:USDT", safe_base_currency="ETH")],
    )

    freqtrade.wallets.record_wallet_state()

    records = {e.currency: e for e in WalletHistory.session.query(WalletHistory).all()}
    assert records[stake_currency].total_quote == 130.0
    assert records["ETH/USDT:USDT"].total_quote == 20.0
    assert sum(r.total_quote for r in records.values()) == 150.0


@pytest.mark.usefixtures("init_persistence")
def test_record_wallet_state_stores_wallet_history_error(mocker, default_conf, caplog):
    freqtrade = get_patched_freqtradebot(mocker, default_conf)
    stake_currency = default_conf["stake_currency"]
    freqtrade.wallets._wallets = {
        stake_currency: Wallet(stake_currency, free=1.0, used=0.5, total=1.5),
        "ETH": Wallet("ETH", free=2.0, used=1.0, total=3.0),
    }
    freqtrade.wallets._positions = {
        "ETH/BTC": PositionWallet(
            symbol="ETH/BTC",
            position=0.8,
            collateral=1.0,
            leverage=3.0,
            side="long",
        )
    }

    # Mock bulk_save_objects to raise an exception
    mocker.patch.object(
        WalletHistory.session, "bulk_save_objects", side_effect=Exception("DB Error")
    )
    freqtrade.wallets.record_wallet_state()

    assert log_has_re(r"Error saving wallet balance records: .*", caplog)
    wallet_entries = WalletHistory.session.query(WalletHistory).all()
    assert len(wallet_entries) == 0
