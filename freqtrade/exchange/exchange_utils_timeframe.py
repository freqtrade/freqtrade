from datetime import UTC, datetime

import ccxt
from ccxt import ROUND_DOWN, ROUND_UP

from freqtrade.exceptions import ConfigurationError
from freqtrade.util.datetime_helpers import dt_from_ts, dt_ts


def timeframe_to_seconds(timeframe: str) -> int:
    """
    Translates the timeframe interval value written in the human readable
    form ('1m', '5m', '1h', '1d', '1w', etc.) to the number
    of seconds for one timeframe interval.
    """
    return ccxt.Exchange.parse_timeframe(timeframe)


def timeframe_to_minutes(timeframe: str) -> int:
    """Same as timeframe_to_seconds, but returns minutes."""
    return ccxt.Exchange.parse_timeframe(timeframe) // 60


def timeframe_to_msecs(timeframe: str) -> int:
    """Same as timeframe_to_seconds, but returns milliseconds."""
    return ccxt.Exchange.parse_timeframe(timeframe) * 1000


def timeframe_to_floor_freq(timeframe: str) -> str:
    """
    Translates the timeframe interval value written in the human readable
    form ('1m', '5m', '1h', '1d', '1w', etc.) to the desired floor frequency used by pandas
        ("1m", "5m", "1h", "1d", "1w", etc.).
        Will use minute for most higher timeframes.
    """
    timeframe_seconds = timeframe_to_seconds(timeframe)
    timeframe_minutes = timeframe_seconds // 60
    if timeframe_minutes <= 1:
        return "1s"
    else:
        return "1min"


def timeframe_to_resample_freq(timeframe: str) -> str:
    """
    Translates the timeframe interval value written in the human readable
    form ('1m', '5m', '1h', '1d', '1w', etc.) to the resample frequency
    used by pandas ('1T', '5T', '1H', '1D', '1W', etc.)
    :raises ConfigurationError: for multi-period timeframes whose candle start cannot
        be pinned to a fixed calendar date (e.g. '2w', '15d', '30d', '2y').
        Pandas anchors such frequencies to the first row of the data, so the
        resampled candles would depend on where the data starts and could
        disagree with timeframe_to_prev_date().
    """
    timeframe_seconds = timeframe_to_seconds(timeframe)
    if timeframe == "1y":
        # Yearly candles need special treatment to stick to Jan 1st
        return "1YS"
    if timeframe.endswith("M") and 1 <= int(timeframe[:-1]) <= 12:
        # Monthly candles need special treatment to stick to the 1st of the month
        return f"{timeframe[:-1]}MS"
    if timeframe_seconds == 604800:
        # Weekly candles (1w, 7d) need special treatment to stick to Monday
        return "1W-MON"
    if timeframe_seconds > 604800:
        raise ConfigurationError(
            f"Resampling to timeframe {timeframe} is not supported, as its candle "
            "start cannot be pinned to a fixed calendar date."
        )
    return f"{timeframe_seconds}s"


def timeframe_to_prev_date(timeframe: str, date: datetime | None = None) -> datetime:
    """
    Use Timeframe and determine the candle start date for this date.
    Does not round when given a candle start date.
    :param timeframe: timeframe in string format (e.g. "5m")
    :param date: date to use. Defaults to now(utc)
    :returns: date of previous candle (with utc timezone)
    """
    if not date:
        date = datetime.now(UTC)

    new_timestamp = ccxt.Exchange.round_timeframe(timeframe, dt_ts(date), ROUND_DOWN) // 1000
    return dt_from_ts(new_timestamp)


def timeframe_to_next_date(timeframe: str, date: datetime | None = None) -> datetime:
    """
    Use Timeframe and determine next candle.
    :param timeframe: timeframe in string format (e.g. "5m")
    :param date: date to use. Defaults to now(utc)
    :returns: date of next candle (with utc timezone)
    """
    if not date:
        date = datetime.now(UTC)
    new_timestamp = ccxt.Exchange.round_timeframe(timeframe, dt_ts(date), ROUND_UP) // 1000
    return dt_from_ts(new_timestamp)
