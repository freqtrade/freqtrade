"""Funding rate pairlist filter"""

import logging
import math
from datetime import datetime, timedelta

from pandas import DataFrame

from freqtrade.constants import ListPairsWithTimeframes
from freqtrade.enums import CandleType, TradingMode
from freqtrade.exceptions import OperationalException
from freqtrade.exchange.exchange_types import Tickers
from freqtrade.exchange.exchange_utils_timeframe import timeframe_to_seconds
from freqtrade.plugins.pairlist.IPairList import IPairList, PairlistParameter, SupportsBacktesting
from freqtrade.util import FtTTLCache, dt_now


logger = logging.getLogger(__name__)


class FundingRateFilter(IPairList):
    supports_backtesting = SupportsBacktesting.NO

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self._exchange.trading_mode != TradingMode.FUTURES:
            raise OperationalException(f"{self.name} can only be used in futures trading mode.")
        self._exchange.verify_candle_type_support(CandleType.FUNDING_RATE)
        cfg = self._pairlistconfig
        min_r: float | None = cfg.get("min_funding_rate")
        max_r: float | None = cfg.get("max_funding_rate")
        sort_dir: str | None = cfg.get("sort_direction") or None
        if sort_dir not in (None, "asc", "desc"):
            raise OperationalException(f"{self.name}: sort_direction must be 'asc' or 'desc'.")
        if min_r is max_r is sort_dir is None:
            raise OperationalException(f"{self.name}: set min/max_funding_rate or sort_direction.")
        if min_r is not None and max_r is not None and min_r > max_r:
            raise OperationalException(f"{self.name}: min_funding_rate > max_funding_rate.")
        self._min_funding_rate, self._max_funding_rate = min_r, max_r
        self._sort_direction = sort_dir
        self._lookback_hours: int = cfg.get("lookback_hours", 24)
        self._refresh_period: int = cfg.get("refresh_period", 3600)
        if self._lookback_hours < 1:
            raise OperationalException(f"{self.name} requires lookback_hours to be >= 1.")
        self._timeframe: str = self._exchange.get_option("funding_fee_timeframe")
        tf_seconds = timeframe_to_seconds(self._timeframe)
        self._lookback_candles = math.ceil(self._lookback_hours * 3600 / tf_seconds)
        candle_limit = self._exchange.ohlcv_candle_limit(self._timeframe, CandleType.FUNDING_RATE)
        if self._lookback_candles > candle_limit:
            max_h = candle_limit * tf_seconds // 3600
            raise OperationalException(f"{self.name}: lookback_hours exceeds limit ({max_h}h).")
        self._pair_cache: FtTTLCache = FtTTLCache(maxsize=1000, ttl=self._refresh_period)

    def short_desc(self) -> str:
        """Short whitelist method description - used for startup-messages"""
        bounds: list[str] = []
        if self._min_funding_rate is not None:
            bounds.append(f"below {self._min_funding_rate:.4%}")
        if self._max_funding_rate is not None:
            bounds.append(f"above {self._max_funding_rate:.4%}")
        if bounds:
            action = f"Filtering pairs with cumulative funding rate {' or '.join(bounds)}"
        else:
            action = f"Sorting pairs ({self._sort_direction}) by cumulative funding rate"
        return f"{self.name} - {action} over the last {self._lookback_hours}h."

    @staticmethod
    def description() -> str:
        return "Filter pairs by their recent cumulative funding rate."

    @staticmethod
    def available_parameters() -> dict[str, PairlistParameter]:
        return {
            "min_funding_rate": {
                "type": "number",
                "default": None,
                "description": "Minimum Funding Rate",
                "help": "Minimum cumulative funding rate over the lookback window.",
            },
            "max_funding_rate": {
                "type": "number",
                "default": None,
                "description": "Maximum Funding Rate",
                "help": "Maximum cumulative funding rate over the lookback window.",
            },
            "lookback_hours": {
                "type": "number",
                "default": 24,
                "description": "Lookback Hours",
                "help": "Number of hours to accumulate funding rates over.",
            },
            "sort_direction": {
                "type": "option",
                "default": None,
                "options": ["", "asc", "desc"],
                "description": "Sort pairlist",
                "help": "Sort pairlist ascending or descending by cumulative funding rate.",
            },
            "refresh_period": {
                "type": "number",
                "default": 3600,
                "description": "Refresh period",
                "help": "Refresh period in seconds",
            },
        }

    def filter_pairlist(self, pairlist: list[str], tickers: Tickers) -> list[str]:
        # Read the cache once - entries may expire while funding rates are downloaded.
        cached = {p: v for p in pairlist if (v := self._pair_cache.get(p)) is not None}
        needed: ListPairsWithTimeframes = [
            (p, self._timeframe, CandleType.FUNDING_RATE) for p in pairlist if p not in cached
        ]
        candles = (
            self._exchange.refresh_ohlcv_with_cache(needed, lookback_period=self._lookback_candles)
            if needed
            else {}
        )
        cutoff = dt_now() - timedelta(hours=self._lookback_hours)
        result: list[str] = []
        rates: dict[str, float] = {}
        for p in pairlist:
            if (rate := cached.get(p)) is None:
                df = candles.get((p, self._timeframe, CandleType.FUNDING_RATE))
                rate = self._calculate_funding_rate(p, df, cutoff)
            if rate is None:
                self.log_once(
                    f"Removed {p} from whitelist, no funding rate data found.", logger.info
                )
            elif self._validate_pair_loc(p, rate):
                result.append(p)
                rates[p] = rate
        if self._sort_direction:
            result.sort(key=lambda p: rates[p], reverse=self._sort_direction == "desc")
        return result

    def _calculate_funding_rate(
        self, pair: str, pair_candles: DataFrame | None, cutoff: datetime
    ) -> float | None:
        if pair_candles is None or pair_candles.empty:
            return None
        rates = pair_candles.loc[pair_candles["date"] > cutoff, "funding_rate"].dropna()
        if rates.empty:
            return None
        self._pair_cache[pair] = (funding_rate := float(rates.sum()))
        return funding_rate

    def _validate_pair_loc(self, pair: str, funding_rate: float) -> bool:
        if self._min_funding_rate is not None and funding_rate < self._min_funding_rate:
            reason = f"below {self._min_funding_rate:.4%}"
        elif self._max_funding_rate is not None and funding_rate > self._max_funding_rate:
            reason = f"above {self._max_funding_rate:.4%}"
        else:
            return True
        self.log_once(
            f"Removed {pair} from whitelist, because cumulative funding rate over "
            f"{self._lookback_hours}h is {funding_rate:.4%}, which is {reason}.",
            logger.info,
        )
        return False
