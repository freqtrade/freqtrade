"""Exchange support utils"""

import inspect
from datetime import UTC, datetime, timedelta
from math import isnan
from typing import Any

import ccxt
from ccxt import (
    DECIMAL_PLACES,
    ROUND,
    ROUND_DOWN,
    ROUND_UP,
    SIGNIFICANT_DIGITS,
    TICK_SIZE,
    TRUNCATE,
    decimal_to_precision,
)

from freqtrade.exchange.common import (
    BAD_EXCHANGES,
    EXCHANGE_HAS_OPTIONAL,
    EXCHANGE_HAS_OPTIONAL_FUTURES,
    EXCHANGE_HAS_REQUIRED,
    MAP_EXCHANGE_CHILDCLASS,
    SUPPORTED_EXCHANGES,
)
from freqtrade.exchange.exchange_types import FtWsEnabled
from freqtrade.exchange.exchange_utils_timeframe import timeframe_to_minutes, timeframe_to_prev_date
from freqtrade.ft_types import TradeModeType, ValidExchangesType
from freqtrade.util import FtPrecise


CcxtModuleType = Any


def is_exchange_known_ccxt(exchange_name: str, ccxt_module: CcxtModuleType | None = None) -> bool:
    return exchange_name in ccxt_exchanges(ccxt_module)


def ccxt_exchanges(ccxt_module: CcxtModuleType | None = None) -> list[str]:
    """Return the list of all exchanges known to ccxt"""
    return ccxt_module.exchanges if ccxt_module is not None else ccxt.exchanges


def available_exchanges(ccxt_module: CcxtModuleType | None = None) -> list[str]:
    """Return exchanges available to the bot, i.e. non-bad exchanges in the ccxt list"""
    exchanges = ccxt_exchanges(ccxt_module)
    return [x for x in exchanges if validate_exchange(x)[0]]


def _exchange_has_helper(ex_mod: ccxt.Exchange, required: dict[str, list[str]]) -> list[str]:
    """
    Checks availability of methods (or their replacement)s in ex_mod.has
    :param ex_mod: ccxt Exchange module
    :param required: dict of required methods, with possible replacement methods as list
    :return: list of missing required methods
    """
    return [
        k
        for k, v in required.items()
        if ex_mod.has.get(k) is not True
        and (len(v) == 0 or not (all(ex_mod.has.get(x) for x in v)))
    ]


def validate_exchange(exchange: str) -> tuple[bool, str, str, ccxt.Exchange | None]:
    """
    returns: can_use, reason, exchange_object
        with Reason including both missing and missing_opt
    """
    try:
        ex_mod = getattr(ccxt.pro, exchange.lower())()
    except AttributeError:
        ex_mod = getattr(ccxt.async_support, exchange.lower())()

    if not ex_mod or not ex_mod.has:
        return False, "", "", None

    result = True
    reasons = []
    reasons_fut = ""
    missing = _exchange_has_helper(ex_mod, EXCHANGE_HAS_REQUIRED)
    if missing:
        result = False
        reasons.append(f"missing: {', '.join(missing)}")

    missing_opt = _exchange_has_helper(ex_mod, EXCHANGE_HAS_OPTIONAL)

    missing_futures = _exchange_has_helper(ex_mod, EXCHANGE_HAS_OPTIONAL_FUTURES)

    if exchange.lower() in BAD_EXCHANGES:
        result = False
        reasons.append(BAD_EXCHANGES.get(exchange.lower(), ""))

    if missing_opt:
        reasons.append(f"missing opt: {', '.join(missing_opt)}")

    if missing_futures:
        reasons_fut = f"missing futures opt: {', '.join(missing_futures)}"

    return result, "; ".join(reasons), reasons_fut, ex_mod


def _build_exchange_list_entry(
    exchange_name: str, exchangeClasses: dict[str, Any]
) -> ValidExchangesType:
    exchange_name = exchange_name.lower()
    valid, comment, comment_fut, ex_mod = validate_exchange(exchange_name)
    mapped_exchange_name = MAP_EXCHANGE_CHILDCLASS.get(exchange_name, exchange_name).lower()
    is_alias = getattr(ex_mod, "alias", False)
    result: ValidExchangesType = {
        "name": getattr(ex_mod, "name", exchange_name),
        "classname": exchange_name,
        "valid": valid,
        "supported": mapped_exchange_name in SUPPORTED_EXCHANGES and not is_alias,
        "comment": comment,
        "comment_futures": comment_fut,
        "dex": getattr(ex_mod, "dex", False),
        "is_alias": is_alias,
        "alias_for": inspect.getmro(ex_mod.__class__)[1]().id
        if getattr(ex_mod, "alias", False)
        else None,
        "trade_modes": [{"trading_mode": "spot", "margin_mode": ""}],
    }
    if resolved := exchangeClasses.get(mapped_exchange_name):
        supported_modes: list[TradeModeType] = [
            {"trading_mode": tm.value, "margin_mode": mm.value}
            for tm, mm in resolved["class"]._supported_trading_mode_margin_pairs
        ]
        result.update(
            {
                "trade_modes": supported_modes,
            }
        )

    return result


def list_available_exchanges(all_exchanges: bool) -> list[ValidExchangesType]:
    """:return: List of tuples with exchangename, valid, reason."""
    exchanges = ccxt_exchanges() if all_exchanges else available_exchanges()
    from freqtrade.resolvers.exchange_resolver import ExchangeResolver

    subclassed = {e["name"].lower(): e for e in ExchangeResolver.search_all_objects({}, False)}

    exchanges_valid: list[ValidExchangesType] = [
        _build_exchange_list_entry(e, subclassed) for e in exchanges
    ]

    return exchanges_valid


def resolve_ws_enabled(enable_ws: bool | FtWsEnabled | dict[str, bool]) -> FtWsEnabled:
    """
    Normalize the config's `enable_ws` setting into a per-stream FtWsEnabled dict.
    Supports both a plain boolean (historic behavior - enables/disables all streams)
    and a dict for per-stream control (e.g. `{"ohlcv": true, "orderbook": false}`).
    Streams omitted from the dict default to enabled (True).
    :param enable_ws: The raw `exchange.enable_ws` config value.
    :return: FtWsEnabled dict with explicit `ohlcv` and `orderbook` keys.
    """
    if isinstance(enable_ws, bool):
        return {"ohlcv": enable_ws, "orderbook": enable_ws}
    return {
        "ohlcv": enable_ws.get("ohlcv", True),
        "orderbook": enable_ws.get("orderbook", True),
    }


def date_minus_candles(timeframe: str, candle_count: int, date: datetime | None = None) -> datetime:
    """
    subtract X candles from a date.
    :param timeframe: timeframe in string format (e.g. "5m")
    :param candle_count: Amount of candles to subtract.
    :param date: date to use. Defaults to now(utc)

    """
    if not date:
        date = datetime.now(UTC)

    prev_date = timeframe_to_prev_date(timeframe, date)
    if timeframe[-1] in ("M", "y"):
        # Monthly/yearly candles don't have a fixed length in minutes
        # (ccxt reports 30/365 days), so subtract calendar months instead
        # to stay aligned with candle start dates.
        months = int(timeframe[:-1]) * candle_count * (12 if timeframe[-1] == "y" else 1)
        month_index = prev_date.year * 12 + (prev_date.month - 1) - months
        year, month = divmod(month_index, 12)
        return prev_date.replace(year=year, month=month + 1)
    tf_min = timeframe_to_minutes(timeframe)
    return prev_date - timedelta(minutes=tf_min * candle_count)


def market_is_active(market: dict) -> bool:
    """Return True if the market is active."""
    # "It's active, if the active flag isn't explicitly set to false. If it's missing or
    # true then it's true. If it's undefined, then it's most likely true, but not 100% )"
    # See https://github.com/ccxt/ccxt/issues/4874,
    # https://github.com/ccxt/ccxt/issues/4075#issuecomment-434760520
    return market.get("active", True) is not False


def amount_to_contracts(amount: float, contract_size: float | None) -> float:
    """
    Convert amount to contracts.
    :param amount: amount to convert
    :param contract_size: contract size - taken from exchange.get_contract_size(pair)
    :return: num-contracts
    """
    if contract_size and contract_size != 1:
        return float(FtPrecise(amount) / FtPrecise(contract_size))
    else:
        return amount


def contracts_to_amount(num_contracts: float, contract_size: float | None) -> float:
    """
    Takes num-contracts and converts it to contract size
    :param num_contracts: number of contracts
    :param contract_size: contract size - taken from exchange.get_contract_size(pair)
    :return: Amount
    """

    if contract_size and contract_size != 1:
        return float(FtPrecise(num_contracts) * FtPrecise(contract_size))
    else:
        return num_contracts


def amount_to_precision(
    amount: float, amount_precision: float | None, precisionMode: int | None
) -> float:
    """
    Returns the amount to buy or sell to a precision the Exchange accepts
    Re-implementation of ccxt internal methods - ensuring we can test the result is correct
    based on our definitions.
    :param amount: amount to truncate
    :param amount_precision: amount precision to use.
                             should be retrieved from markets[pair]['precision']['amount']
    :param precisionMode: precision mode to use. Should be used from precisionMode
                          one of ccxt's DECIMAL_PLACES, SIGNIFICANT_DIGITS, or TICK_SIZE
    :return: truncated amount
    """
    if amount_precision is not None and precisionMode is not None:
        precision = int(amount_precision) if precisionMode != TICK_SIZE else amount_precision
        # precision must be an int for non-ticksize inputs.
        amount = float(
            decimal_to_precision(
                amount,
                TRUNCATE,  # rounding_mode
                precision,  # numPrecisionDigits
                precisionMode,  # counting_mode
            )
        )

    return amount


def amount_to_contract_precision(
    amount,
    amount_precision: float | None,
    precisionMode: int | None,
    contract_size: float | None,
) -> float:
    """
    Returns the amount to buy or sell to a precision the Exchange accepts
    including calculation to and from contracts.
    Re-implementation of ccxt internal methods - ensuring we can test the result is correct
    based on our definitions.
    :param amount: amount to truncate
    :param amount_precision: amount precision to use.
                             should be retrieved from markets[pair]['precision']['amount']
    :param precisionMode: precision mode to use. Should be used from precisionMode
                          one of ccxt's DECIMAL_PLACES, SIGNIFICANT_DIGITS, or TICK_SIZE
    :param contract_size: contract size - taken from exchange.get_contract_size(pair)
    :return: truncated amount
    """
    if amount_precision is not None and precisionMode is not None:
        contracts = amount_to_contracts(amount, contract_size)
        amount_p = amount_to_precision(contracts, amount_precision, precisionMode)
        return contracts_to_amount(amount_p, contract_size)
    return amount


def __round_to_tick(price: float, tick: FtPrecise, rounding_mode: int) -> float:
    """
    Round price up or down to a multiple of tick, using string math.
    Prices already on the tick are returned unchanged.
    """
    price_p = FtPrecise(price)
    # Python modulo is non-negative for a positive tick - so this works for negative prices, too.
    missing = price_p % tick
    if missing == FtPrecise("0"):
        return price
    res = price_p - missing
    if rounding_mode == ROUND_UP:
        res = res + tick
    return float(str(res))


def price_to_precision(
    price: float,
    price_precision: float | None,
    precisionMode: int | None,
    *,
    rounding_mode: int = ROUND,
) -> float:
    """
    Returns the price rounded to the precision the Exchange accepts.
    Partial Re-implementation of ccxt internal method decimal_to_precision(),
    which does not support rounding up.
    For stoploss calculations, must use ROUND_UP for longs, and ROUND_DOWN for shorts.

    TODO: If ccxt supports ROUND_UP for decimal_to_precision(), we could remove this and
    align with amount_to_precision().
    :param price: price to convert
    :param price_precision: price precision to use. Used from markets[pair]['precision']['price']
    :param precisionMode: precision mode to use. Should be used from precisionMode
                          one of ccxt's DECIMAL_PLACES, SIGNIFICANT_DIGITS, or TICK_SIZE
    :param rounding_mode: rounding mode to use. Defaults to ROUND
    :return: price rounded up to the precision the Exchange accepts
    """
    if price_precision is not None and precisionMode is not None and not isnan(price):
        if rounding_mode not in (ROUND_UP, ROUND_DOWN):
            # Use CCXT code where possible.
            return float(
                decimal_to_precision(
                    price,
                    rounding_mode,  # rounding mode
                    int(price_precision)
                    if precisionMode != TICK_SIZE
                    else price_precision,  # numPrecisionDigits
                    precisionMode,  # counting_mode
                )
            )

        if precisionMode == TICK_SIZE:
            return __round_to_tick(price, FtPrecise(price_precision), rounding_mode)
        elif precisionMode == DECIMAL_PLACES:
            return __round_to_tick(price, FtPrecise(f"1e{-round(price_precision)}"), rounding_mode)
        elif precisionMode == SIGNIFICANT_DIGITS:
            price_p = FtPrecise(price)
            if price_p.integer == 0:
                return price
            # Exponent of the most significant digit
            exponent = len(str(abs(price_p.integer))) - 1 - price_p.decimals
            tick = FtPrecise(f"1e{exponent - round(price_precision) + 1}")
            return __round_to_tick(price, tick, rounding_mode)

        raise ValueError(f"Unknown precisionMode {precisionMode}")
    return price
