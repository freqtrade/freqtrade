from freqtrade.constants import Config
from freqtrade.enums import CandleType


def get_informative_candle_type_def(config: Config, exchange_name: str) -> CandleType:
    """
    Default candle type of an informative exchange.
    Based on `informative_exchanges.<exchange_name>.trading_mode`,
    defaulting to the trading exchange's trading mode.
    """
    settings = config.get("informative_exchanges", {}).get(exchange_name, {})
    return CandleType.get_default(
        settings.get("trading_mode") or config.get("trading_mode") or "spot"
    )
