from datetime import timedelta

import pandas as pd
import pytest

from freqtrade.enums import CandleType
from freqtrade.exceptions import OperationalException
from freqtrade.plugins.pairlistmanager import PairListManager
from freqtrade.util import dt_utc
from tests.conftest import EXMS, get_markets, get_patched_exchange, log_has_re


NOW, FR = dt_utc(2026, 1, 10, 12, 0), CandleType.FUNDING_RATE
PAIRS = [P0, P1, P2, P3] = ["ETH/USDT:USDT", "ADA/USDT:USDT", "BTC/USDT:USDT", "XRP/USDT:USDT"]


@pytest.fixture
def make_pm(mocker, default_conf_usdt, time_machine):
    time_machine.move_to(NOW, tick=False)
    default_conf_usdt["exchange"]["pair_whitelist"] = PAIRS
    markets = get_markets()
    markets |= {p: {**markets[P0], "symbol": p, "base": p[:3]} for p in PAIRS[2:]}

    def _df(rows: list[tuple[int, float]]) -> pd.DataFrame:
        dates = pd.to_datetime([NOW - timedelta(hours=h) for h, _ in rows], utc=True)
        return pd.DataFrame({"date": dates, "funding_rate": [r for _, r in rows]})

    def _build(cfg, *, has_funding=True, tf="1h", limit=1000, rows=None, **over):
        conf = {**default_conf_usdt, "trading_mode": "futures", "margin_mode": "isolated", **over}
        conf["pairlists"] = [{"method": "StaticPairList"}, {"method": "FundingRateFilter", **cfg}]
        mocker.patch(f"{EXMS}.exchange_has", return_value=has_funding)
        ex = get_patched_exchange(mocker, conf, mock_markets=markets)
        ex._ft_has.update({"funding_fee_timeframe": tf, "funding_fee_candle_limit": limit})
        if rows is not None:
            data = {(p, tf, FR): _df(r) for p, r in rows.items()}
            mocker.patch.object(ex, "refresh_ohlcv_with_cache", return_value=data)
        return PairListManager(ex, conf)

    return _build


@pytest.mark.parametrize(
    "cfg,extra,match",
    [
        ({"min_funding_rate": 0.0}, {"trading_mode": "spot", "margin_mode": ""}, "futures"),
        ({"min_funding_rate": 0.0}, {"has_funding": False}, "does not support fetching"),
        ({"sort_direction": "invalid"}, {}, "sort_direction must be"),
        ({}, {}, "min/max_funding_rate"),
        ({"sort_direction": ""}, {}, "min/max_funding_rate"),
        ({"min_funding_rate": 0.002, "max_funding_rate": 0.001}, {}, "min_funding_rate > max"),
        ({"min_funding_rate": 0.0, "lookback_hours": 0}, {}, "lookback_hours to be >= 1"),
        ({"min_funding_rate": 0.0, "lookback_hours": 81}, {"tf": "8h", "limit": 10}, r"80h"),
        ({"min_funding_rate": 0.0}, {"runmode": "backtest"}, "do not support backtesting"),
    ],
)
def test_init_errors(make_pm, cfg, extra, match):
    with pytest.raises(OperationalException, match=match):
        make_pm(cfg, **extra)


def test_metadata_and_gen_pairlist(make_pm):
    for cfg, expected in [
        ({"min_funding_rate": 0.0}, "below 0.0000% over the last 24h."),
        ({"max_funding_rate": 0.0005}, "above 0.0500% over the last 24h."),
        ({"min_funding_rate": 0, "max_funding_rate": 0.01}, "below 0.0000% or above 1.0000%"),
        ({"sort_direction": "desc"}, "Sorting pairs (desc) by cumulative funding rate"),
    ]:
        h = make_pm(cfg)._pairlist_handlers[1]
        assert expected in h.short_desc()
    assert h.description() == "Filter pairs by their recent cumulative funding rate."
    p = {k: v["default"] for k, v in h.available_parameters().items()}
    assert p["lookback_hours"] == 24 and p["refresh_period"] == 3600 and len(p) == 5
    assert {p["min_funding_rate"], p["max_funding_rate"], p["sort_direction"]} == {None}
    assert not h.is_pairlist_generator and not h.needstickers
    with pytest.raises(OperationalException, match="should not be used at the first position"):
        h.gen_pairlist({})


@pytest.mark.parametrize(
    "cfg,exp,pat",
    [
        ({"min_funding_rate": 0.0}, [P0, P1, P3], "below 0.0000%"),
        ({"max_funding_rate": 0.0}, [P1, P2], "above 0.0000%"),
        ({"min_funding_rate": -0.0001, "max_funding_rate": 0.0003}, [P1, P3], "above"),
        ({"sort_direction": "asc"}, [P2, P1, P3, P0], None),
        ({"sort_direction": "desc"}, [P0, P3, P1, P2], None),
        ({"min_funding_rate": 0.0, "sort_direction": "desc"}, [P0, P3, P1], None),
    ],
)
def test_filter_and_sort(make_pm, caplog, cfg, exp, pat):
    rows = {P0: [(16, 1e-4), (8, 5e-4)], P1: [(16, 0.0), (8, float("nan"))]}
    rows |= {P2: [(16, -2e-4), (8, -1e-4)], P3: [(24, 0.99), (8, 2e-4)]}  # P3: 24h == cutoff
    pm = make_pm(cfg, rows=rows)
    pm.refresh_pairlist()
    assert pm.whitelist == exp and (not pat or log_has_re(f"Removed .*{pat}", caplog))


@pytest.mark.parametrize("tf,hrs,n", [("1h", 24, 24), ("4h", 24, 6), ("8h", 25, 4)])
def test_timeframes_and_invalid(make_pm, caplog, tf, hrs, n):
    rows = {P0: [(8, 1e-4), (4, 2e-4)], P1: [], P2: [(hrs, 1e-4)], P3: [(4, float("nan"))]}
    pm = make_pm({"min_funding_rate": -1, "lookback_hours": hrs}, tf=tf, rows=rows)
    assert pm._pairlist_handlers[1].filter_pairlist([*PAIRS, "SOL/USDT:USDT"], {}) == [P0]
    args, kw = pm._exchange.refresh_ohlcv_with_cache.call_args
    assert kw["lookback_period"] == n and all(p[1:] == (tf, FR) for p in args[0])
    assert log_has_re(r"Removed .* no funding rate data found\.", caplog)


def test_cache_and_expiry(make_pm, time_machine):
    rows = {P0: [(1, 2e-4)], P1: [(1, 0.0)], P2: [(1, 3e-4)]}
    pm = make_pm({"min_funding_rate": 0.0, "refresh_period": 3600}, rows=rows)
    h, mock_ref = pm._pairlist_handlers[1], pm._exchange.refresh_ohlcv_with_cache
    for secs, calls in [(0, 1), (1800, 1), (3601, 2)]:
        time_machine.move_to(NOW + timedelta(seconds=secs), tick=False)
        assert h.filter_pairlist(PAIRS[:2], {}) == PAIRS[:2] and mock_ref.call_count == calls
    data = mock_ref.return_value
    mock_ref.side_effect = lambda n, **_: h._pair_cache.clear() or {p: data[p] for p in n}
    assert h.filter_pairlist(PAIRS[:3], {}) == PAIRS[:3]
    assert [p[0] for p in mock_ref.call_args.args[0]] == [P2]
