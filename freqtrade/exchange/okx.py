import logging
from datetime import datetime, timedelta
from typing import Any

import ccxt

from freqtrade.constants import BuySell, Config, ExchangeConfig
from freqtrade.enums import OPTIMIZE_MODES, CandleType, MarginMode, PriceType, TradingMode
from freqtrade.exceptions import (
    ConfigurationError,
    DDosProtection,
    OperationalException,
    RetryableOrderError,
    TemporaryError,
)
from freqtrade.exchange import Exchange
from freqtrade.exchange.common import API_RETRY_COUNT, retrier
from freqtrade.exchange.exchange_types import CcxtOrder, FtHas
from freqtrade.util import dt_from_ts, dt_now, dt_ts


logger = logging.getLogger(__name__)


class Okx(Exchange):
    """Okx exchange class.

    Contains adjustments needed for Freqtrade to work with this exchange.
    """

    _ft_has: FtHas = {
        "ohlcv_candle_limit": 100,  # Warning, special case with data prior to X months
        "l2_limit_upper": 5000,
        "stoploss_order_types": {"limit": "limit", "market": "market"},
        "stoploss_on_exchange": True,
        "stoploss_query_requires_stop_flag": True,
        "trades_has_history": False,  # Endpoint doesn't have a "since" parameter
        "ws_orderbook_depth": 400,
        "ws_enabled": {"ohlcv": True, "orderbook": True},
    }
    _ft_has_futures: FtHas = {
        "tickers_have_quoteVolume": False,
        "funding_history_limit": 100,
        "stop_price_type_field": "slTriggerPxType",
        "stop_price_type_value_mapping": {
            PriceType.LAST: "last",
            PriceType.MARK: "mark",
            PriceType.INDEX: "index",
        },
        "stoploss_blocks_assets": False,
        "ws_enabled": {"ohlcv": True, "orderbook": True},
        # ccxt maps "total" to the currency's "eq" (equity), which includes unrealized PnL
        "balance_includes_unrealized_pnl": True,
    }

    _supported_trading_mode_margin_pairs: list[tuple[TradingMode, MarginMode]] = [
        (TradingMode.SPOT, MarginMode.NONE),
        # (TradingMode.MARGIN, MarginMode.CROSS),
        # (TradingMode.FUTURES, MarginMode.CROSS),
        (TradingMode.FUTURES, MarginMode.ISOLATED),
    ]

    net_only = True

    _ccxt_params: dict = {"options": {"brokerId": "ffb5405ad327SUDE"}}

    def ohlcv_candle_limit(
        self, timeframe: str, candle_type: CandleType, since_ms: int | None = None
    ) -> int:
        """
        Exchange ohlcv candle limit
        OKX has the following behaviour:
        * spot and futures:
            * 300 candles for regular candles
        * mark and premium-index:
            * 300 candles for up-to-date data
            * 100 candles for historic data
        * additional data:
            * 100 candles for additional candles
        :param timeframe: Timeframe to check
        :param candle_type: Candle type to use (spot, futures, funding_rate, ...)
        :param since_ms: Starting timestamp
        :return: Candle limit as integer
        """
        if candle_type in (CandleType.FUTURES, CandleType.SPOT):
            return 300

        return super().ohlcv_candle_limit(timeframe, candle_type, since_ms)

    @retrier
    def additional_exchange_init(self) -> None:
        """
        Additional exchange initialization logic.
        .api will be available at this point.
        Must be overridden in child methods if required.
        """
        try:
            if self.trading_mode == TradingMode.FUTURES and not self._config["dry_run"]:
                accounts = self._api.fetch_accounts()
                self._log_exchange_response("fetch_accounts", accounts)
                if len(accounts) > 0:
                    self._check_account_config(accounts[0].get("info", {}))
        except ccxt.DDoSProtection as e:
            raise DDosProtection(e) from e
        except (ccxt.OperationFailed, ccxt.ExchangeError) as e:
            raise TemporaryError(
                f"Error in additional_exchange_init due to {e.__class__.__name__}. Message: {e}"
            ) from e
        except ccxt.BaseError as e:
            raise OperationalException(e) from e

    def _check_account_config(self, account_config: dict) -> None:
        """
        Apply / validate the account configuration (GET /api/v5/account/config).
        :param account_config: Raw account configuration
        """
        self.net_only = account_config.get("posMode") == "net_mode"

    def _get_posSide(self, side: BuySell, reduceOnly: bool):
        if self.net_only:
            return "net"
        if not reduceOnly:
            # Enter
            return "long" if side == "buy" else "short"
        else:
            # Exit
            return "long" if side == "sell" else "short"

    def _get_params(
        self,
        side: BuySell,
        ordertype: str,
        leverage: float,
        reduceOnly: bool,
        time_in_force: str = "GTC",
    ) -> dict:
        params = super()._get_params(
            side=side,
            ordertype=ordertype,
            leverage=leverage,
            reduceOnly=reduceOnly,
            time_in_force=time_in_force,
        )
        if self.trading_mode == TradingMode.FUTURES and self.margin_mode:
            params["tdMode"] = self.margin_mode.value
            params["posSide"] = self._get_posSide(side, reduceOnly)
        return params

    def __fetch_leverage_already_set(self, pair: str, leverage: float, side: BuySell) -> bool:
        try:
            pos_side = self._get_posSide(side, False)
            res_lev = self._api.fetch_leverage(
                symbol=pair,
                params={
                    "mgnMode": self.margin_mode.value,
                    "posSide": pos_side,
                },
            )
            self._log_exchange_response("get_leverage", res_lev)
            info = res_lev.get("info")
            if not isinstance(info, list):
                return False
            levers = [
                float(x["lever"])
                for x in info
                if isinstance(x, dict)
                and x.get("lever") not in (None, "")
                and (self.net_only or x.get("posSide") == pos_side)
            ]
            return bool(levers) and all(lev == leverage for lev in levers)

        except ccxt.BaseError:
            # Assume all errors as "not set yet"
            return False

    @retrier
    def _lev_prep(self, pair: str, leverage: float, side: BuySell, accept_fail: bool = False):
        if self.trading_mode != TradingMode.SPOT and self.margin_mode is not None:
            try:
                res = self._api.set_leverage(
                    leverage=leverage,
                    symbol=pair,
                    params={
                        "mgnMode": self.margin_mode.value,
                        "posSide": self._get_posSide(side, False),
                    },
                )
                self._log_exchange_response("set_leverage", res)

            except ccxt.DDoSProtection as e:
                raise DDosProtection(e) from e
            except (ccxt.OperationFailed, ccxt.ExchangeError) as e:
                already_set = self.__fetch_leverage_already_set(pair, leverage, side)
                if not already_set:
                    raise TemporaryError(
                        f"Could not set leverage due to {e.__class__.__name__}. Message: {e}"
                    ) from e
            except ccxt.BaseError as e:
                raise OperationalException(e) from e

    def fill_leverage_tiers(self) -> None:
        """
        Okx tiers are in contracts (minSz / maxSz), not in quote currency.
        Convert them to quote notional using contractSize and the current price.
        Pairs without price or contractSize get no tiers.
        Current price is taken from the last ticker price for the pair.
        This also works for backtesting because also leverage-tiers are not historic.
        """
        leverage_tiers = self.load_leverage_tiers()
        tickers = self.get_tickers(market_type=TradingMode.FUTURES)
        for pair, tiers in leverage_tiers.items():
            price = tickers[pair]["last"] if pair in tickers else None
            contract_size = self.markets.get(pair, {}).get("contractSize")
            if not price or not contract_size:
                logger.warning(f"Could not convert leverage tiers for {pair}, skipping.")
                continue
            pair_tiers = []
            for tier in tiers:
                parsed = self.parse_leverage_tier(tier)
                # Use Info field for now.
                # Can be removed once https://github.com/ccxt/ccxt/issues/30864 is resolved.
                parsed["minNotional"] = float(tier["info"]["minSz"]) * contract_size * price
                parsed["maxNotional"] = float(tier["info"]["maxSz"]) * contract_size * price
                pair_tiers.append(parsed)
            self._leverage_tiers[pair] = pair_tiers

    def get_max_pair_stake_amount(self, pair: str, price: float, leverage: float = 1.0) -> float:
        if self.trading_mode == TradingMode.SPOT:
            return float("inf")  # Not actually inf, but this probably won't matter for SPOT

        if pair not in self._leverage_tiers:
            return float("inf")

        pair_tiers = self._leverage_tiers[pair]
        last_max_notional = pair_tiers[-1]["maxNotional"]
        if last_max_notional is None:
            return float("inf")
        return last_max_notional / leverage

    def _get_stop_params(self, side: BuySell, ordertype: str, stop_price: float) -> dict:
        params = super()._get_stop_params(side, ordertype, stop_price)
        if self.trading_mode == TradingMode.SPOT:
            params["tdMode"] = "cash"
        elif self.trading_mode == TradingMode.FUTURES and self.margin_mode:
            params["tdMode"] = self.margin_mode.value
            params["posSide"] = self._get_posSide(side, True)
        return params

    def _convert_stop_order(self, pair: str, order_id: str, order: CcxtOrder) -> CcxtOrder:
        if (
            order.get("status", "open") == "closed"
            and (real_order_id := order.get("info", {}).get("ordId")) is not None
        ):
            # Once an order triggered, we fetch the regular followup order.
            order_reg = self.fetch_order(real_order_id, pair)
            self._log_exchange_response("fetch_stoploss_order1", order_reg)
            order_reg["id_stop"] = order_reg["id"]
            order_reg["id"] = order_id
            order_reg["type"] = "stoploss"
            order_reg["status_stop"] = "triggered"
            return order_reg
        order = self._order_contracts_to_amount(order)
        order["type"] = "stoploss"
        return order

    @retrier(retries=API_RETRY_COUNT)
    def fetch_stoploss_order(
        self, order_id: str, pair: str, params: dict | None = None
    ) -> CcxtOrder:
        if self._config["dry_run"]:
            return self.fetch_dry_run_order(order_id)

        try:
            params1 = {"stop": True}
            order_reg = self._api.fetch_order(order_id, pair, params=params1)
            self._log_exchange_response("fetch_stoploss_order", order_reg)
            return self._convert_stop_order(pair, order_id, order_reg)
        except (ccxt.OrderNotFound, ccxt.InvalidOrder):
            pass
        except ccxt.DDoSProtection as e:
            raise DDosProtection(e) from e
        except (ccxt.OperationFailed, ccxt.ExchangeError) as e:
            raise TemporaryError(
                f"Could not get order due to {e.__class__.__name__}. Message: {e}"
            ) from e
        except ccxt.BaseError as e:
            raise OperationalException(e) from e

        return self._fetch_stop_order_fallback(order_id, pair)

    def _fetch_stop_order_fallback(self, order_id: str, pair: str) -> CcxtOrder:
        params2 = {"stop": True, "ordType": "conditional"}
        for method in (
            self._api.fetch_open_orders,
            self._api.fetch_closed_orders,
            self._api.fetch_canceled_orders,
        ):
            try:
                orders = method(pair, params=params2)
                orders_f = [order for order in orders if order["id"] == order_id]
                if orders_f:
                    order = orders_f[0]
                    return self._convert_stop_order(pair, order_id, order)
            except (ccxt.OrderNotFound, ccxt.InvalidOrder):
                pass
            except ccxt.DDoSProtection as e:
                raise DDosProtection(e) from e
            except (ccxt.OperationFailed, ccxt.ExchangeError) as e:
                raise TemporaryError(
                    f"Could not get order due to {e.__class__.__name__}. Message: {e}"
                ) from e
            except ccxt.BaseError as e:
                raise OperationalException(e) from e
        raise RetryableOrderError(f"StoplossOrder not found (pair: {pair} id: {order_id}).")

    def _fetch_orders_emulate(self, pair: str, since_ms: int) -> list[CcxtOrder]:
        orders = []

        orders = self._api.fetch_closed_orders(pair, since=since_ms)
        if since_ms < dt_ts(dt_now() - timedelta(days=6, hours=23)):
            # Regular fetch_closed_orders only returns 7 days of data.
            # Force usage of "archive" endpoint, which returns 3 months of data.
            params = {"method": "privateGetTradeOrdersHistoryArchive"}
            orders_hist = self._api.fetch_closed_orders(pair, since=since_ms, params=params)
            orders.extend(orders_hist)

        orders_open = self._api.fetch_open_orders(pair, since=since_ms)
        orders.extend(orders_open)
        return orders


class Myokx(Okx):
    """MyOkx exchange class.
    EU (EEA) subsidiary of Okx.
    Futures are only available as "X-Perps" - linear futures with a 5 year expiry, which pay
    funding like perpetuals. They settle in "USD", which the account holds in its
    "USD-M settlement currency" (e.g. USDC) - used as proxy coin.
    """

    _ft_has_futures: FtHas = {
        **Okx._ft_has_futures,
        "ccxt_futures_name": "future",
        "has_delisting": True,
    }

    _ccxt_params: dict = {
        "options": {
            **Okx._ccxt_params["options"],
            # X-Perps are "FUTURES" instruments. Regular swaps are not available in the EEA.
            "fetchMarkets": {"types": ["spot", "future"]},
        }
    }

    _supported_trading_mode_margin_pairs: list[tuple[TradingMode, MarginMode]] = [
        (TradingMode.SPOT, MarginMode.NONE),
        (TradingMode.FUTURES, MarginMode.ISOLATED),
    ]

    def build_ft_has(self, exchange_conf: ExchangeConfig) -> None:
        super().build_ft_has(exchange_conf)
        if self.trading_mode == TradingMode.FUTURES:
            # Replaced by the account's USD-M settlement currency in live mode.
            self._ft_has["proxy_coin_mapping"] = {"USD": self._config.get("proxy_coin", "USDC")}

    def get_proxy_coin(self) -> str:
        if self.trading_mode == TradingMode.FUTURES:
            return self._ft_has["proxy_coin_mapping"]["USD"]
        return super().get_proxy_coin()

    def market_is_future(self, market: dict[str, Any]) -> bool:
        return (
            super().market_is_future(market) and market.get("info", {}).get("ruleType") == "xperp"
        )

    def check_delisting_time(self, pair: str) -> datetime | None:
        """
        X-Perps are cash-settled at expiry - report the expiry as delisting time
        once it's less than 14 days away.
        :param pair: Market symbol
        :return: Expiry datetime if the pair expires within 14 days, None otherwise
        """
        if self._config["runmode"] in OPTIMIZE_MODES:
            # Would be compared against the current time - not the backtest time.
            return None
        expiry = self.markets.get(pair, {}).get("expiry")
        if expiry and expiry < dt_ts(dt_now() + timedelta(days=14)):
            return dt_from_ts(expiry)
        return None

    def validate_config(self, config: Config) -> None:
        super().validate_config(config)
        if self.trading_mode == TradingMode.FUTURES and config["stake_currency"] != "USD":
            raise ConfigurationError(
                f"{self.name} futures (X-Perps) settle in USD. Please use `USD` as stake_currency."
            )

    def _check_account_config(self, account_config: dict) -> None:
        super()._check_account_config(account_config)
        if account_config.get("acctLv") != "2":
            raise OperationalException(
                f"{self.name} futures require the account mode 'Futures mode' (acctLv 2), "
                f"but the account is set to acctLv {account_config.get('acctLv')}. "
                "Please change the account mode on the exchange."
            )
        if settle_ccy := account_config.get("settleCcy"):
            # Set proxy coin to the account's settlement currency if not explicitly configured.
            proxy_coin = self._config.get("proxy_coin")
            if proxy_coin and proxy_coin != settle_ccy:
                raise OperationalException(
                    f"proxy_coin {proxy_coin} does not match the account's "
                    f"USD-M settlement currency {settle_ccy}."
                )
            self._ft_has["proxy_coin_mapping"] = {"USD": settle_ccy}


class Okxus(Okx):
    """Okxus exchange class.
    Minimal adjustment to disable futures trading for the US subsidiary of Okx
    """

    _supported_trading_mode_margin_pairs: list[tuple[TradingMode, MarginMode]] = [
        (TradingMode.SPOT, MarginMode.NONE),
    ]
