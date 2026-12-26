from typing import Any, Literal, TypedDict

# Re-export for easier use
from ccxt.base.types import FundingRate  # noqa: F401

from freqtrade.enums import CandleType


class FtWsEnabled(TypedDict):
    ohlcv: bool
    orderbook: bool


class FtHas(TypedDict, total=False):
    order_time_in_force: list[str]
    exchange_has_overrides: dict[str, bool]
    marketOrderRequiresPrice: bool

    # Stoploss on exchange
    stoploss_on_exchange: bool
    stop_price_param: str
    stop_price_prop: Literal["stopPrice", "stopLossPrice"]
    stop_price_type_field: str
    stop_price_type_value_mapping: dict
    stoploss_order_types: dict[str, str]
    stoploss_blocks_assets: bool
    stoploss_query_requires_stop_flag: bool
    stoploss_algo_order_info_id: str
    # ohlcv
    ohlcv_params: dict
    ohlcv_candle_limit: int
    ohlcv_has_history: bool
    ohlcv_partial_candle: bool
    ohlcv_require_since: bool
    # Seconds after the candle close time to assume a candle is actually closed
    ohlcv_late_candle_grace_secs: int
    # Maximum seconds a pair with missing candles may go unqueried
    ohlcv_max_poll_interval_secs: int
    ohlcv_volume_currency: str
    ohlcv_volume_in_contracts: bool
    ohlcv_candle_limit_per_timeframe: dict[str, int]
    always_require_api_keys: bool
    # allow disabling of parallel download-data for specific exchanges
    download_data_parallel_quick: bool
    # Tickers
    tickers_have_quoteVolume: bool
    tickers_have_percentage: bool
    tickers_have_bid_ask: bool
    tickers_have_price: bool
    # Trades
    trades_limit: int
    trades_pagination: str
    trades_pagination_arg: str
    trades_has_history: bool
    trades_pagination_overlap: bool
    # Orderbook
    l2_limit_range: list[int] | None
    l2_limit_range_required: bool
    l2_limit_upper: int | None
    # Max age (seconds) of a websocket-cached orderbook before it's considered stale
    orderbook_max_age: int
    # Depth the websocket orderbook is subscribed at, which is also the highest "limit"
    # it may answer.
    ws_orderbook_depth: int | None
    # fetch_orders
    fetch_orders_limit_minutes: int | None
    # Futures
    ccxt_futures_name: str  # usually swap
    mark_ohlcv_price: str
    mark_ohlcv_timeframe: str
    funding_fee_timeframe: str
    funding_fee_candle_limit: int
    funding_history_limit: int | None
    open_interest_candle_limit: int
    floor_leverage: bool
    uses_leverage_tiers: bool
    needs_trading_fees: bool
    # True if the balance "total" reported for the stake currency is account equity
    # (wallet balance + unrealized PnL of open positions) instead of plain wallet balance.
    # See Exchange.balance_includes_unrealized_pnl() for more details.
    balance_includes_unrealized_pnl: bool
    order_props_in_contracts: list[Literal["amount", "cost", "filled", "remaining"]]

    proxy_coin_mapping: dict[str, str]

    # Websocket control
    ws_enabled: FtWsEnabled

    # Delisting check
    has_delisting: bool
    # Demo mode - this is not sandbox but an exchange-provided demo mode.
    supports_demo_trading: bool


class Ticker(TypedDict):
    symbol: str
    ask: float | None
    askVolume: float | None
    bid: float | None
    bidVolume: float | None
    last: float | None
    quoteVolume: float | None
    baseVolume: float | None
    percentage: float | None
    # Several more - only listing required.


Tickers = dict[str, Ticker]


class OrderBook(TypedDict):
    symbol: str
    bids: list[tuple[float, float]]
    asks: list[tuple[float, float]]
    timestamp: int | None
    datetime: str | None
    nonce: int | None


class CcxtBalance(TypedDict):
    free: float
    used: float
    total: float


CcxtBalances = dict[str, CcxtBalance]


class CcxtPosition(TypedDict):
    symbol: str
    side: str
    contracts: float
    leverage: float
    entryPrice: float | None
    collateral: float | None
    initialMargin: float | None
    liquidationPrice: float | None


CcxtOrder = dict[str, Any]


class LeverageTier(TypedDict):
    """
    Represents a single leverage tier returned by the exchange.

    Attributes:
        minNotional: Minimum notional value (quote currency) for which this tier applies.
        maxNotional: Maximum notional value (quote currency) for which this tier applies.
            When ``maxNotional`` is ``None``, the tier is unbounded on the upper side,
            i.e. there is no maximum notional limit for this tier
        maintenanceMarginRate: Maintenance margin rate for this tier (fraction, e.g. 0.005 for 0.5%)
        maxLeverage: Maximum leverage allowed for this tier
        maintAmt: Optional fixed maintenance margin amount, if provided by the exchange
    """

    minNotional: float
    maxNotional: float | None
    maintenanceMarginRate: float
    maxLeverage: float
    maintAmt: float | None


# pair, timeframe, candleType, OHLCV, drop last?,
OHLCVResponse = tuple[str, str, CandleType, list, bool]
