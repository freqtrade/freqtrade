"""
Pydantic models describing the freqtrade configuration.

The models are used to validate the configuration (and fill in defaults),
and to generate the json schema published at https://schema.freqtrade.io/schema.json.
All models allow unknown keys - strategies and extensions may add arbitrary settings.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Annotated, Any, Literal, Self, TypeVar, Union, get_args

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    GetCoreSchemaHandler,
    ValidationInfo,
    model_validator,
)
from pydantic.fields import FieldInfo
from pydantic.json_schema import GenerateJsonSchema, JsonSchemaMode, JsonSchemaValue
from pydantic_core import PydanticCustomError, core_schema

from freqtrade.constants import (
    AVAILABLE_DATAHANDLERS,
    AVAILABLE_PAIRLISTS,
    BACKTEST_BREAKDOWNS,
    BACKTEST_CACHE_AGE,
    DRY_RUN_WALLET,
    EXPORT_OPTIONS,
    FULL_DATAFRAME_THRESHOLD,
    HYPEROPT_LOSS_BUILTIN,
    MARGIN_MODES,
    ORDERTIF_POSSIBILITIES,
    ORDERTYPE_POSSIBILITIES,
    PRICING_SIDES,
    STOPLOSS_PRICE_TYPES,
    SUPPORTED_FIAT,
    TELEGRAM_SETTING_OPTIONS,
    TIMEOUT_UNITS,
    TRADING_MODES,
    UNLIMITED_STAKE_AMOUNT,
    WEBHOOK_FORMAT_OPTIONS,
)
from freqtrade.enums import RunMode


_IN_STRATEGY = "\nUsually specified in the strategy and missing in the configuration."

_VIA_ENV = "Recommended to be set via environment variable"


@dataclass(frozen=True)
class Choices:
    """
    Restrict a string field to a fixed set of values.
    Used as `Annotated[str, Choices(VALUES)]`, so type checkers see a plain `str`.
    """

    values: Sequence[Any]

    def __get_pydantic_core_schema__(
        self, source: Any, handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        return core_schema.literal_schema(
            [v.value if isinstance(v, Enum) else v for v in self.values]
        )


def _unique_items(value: list[Any]) -> list[Any]:
    try:
        if len(set(value)) == len(value):
            return value
    except TypeError:
        # Unhashable items - fall through to the pairwise check
        pass
    for idx, item in enumerate(value):
        if item in value[idx + 1 :]:
            raise ValueError(f"{item!r} is not unique - items must be unique.")
    return value


T = TypeVar("T")

UniqueList = Annotated[
    list[T], AfterValidator(_unique_items), Field(json_schema_extra={"uniqueItems": True})
]


@dataclass(frozen=True)
class _NoDefault:
    """
    Marks a setting that is not added to the configuration when it's missing.
    :param nullable: Allow an explicit null in the configuration.
    """

    nullable: bool = False

    def __get_pydantic_core_schema__(
        self, source: Any, handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        if self.nullable:
            return handler(source)
        # None only represents the missing setting - it's not a valid value.
        return handler(Union[tuple(a for a in get_args(source) if a is not type(None))])  # noqa: UP007


# Setting without default. The attribute is None if the setting is missing,
# but the configuration can't contain an explicit null.
OptionalSetting = Annotated[T | None, _NoDefault()]
# Same as OptionalSetting - but the configuration may contain an explicit null.
NullableSetting = Annotated[T | None, _NoDefault(nullable=True)]


def has_default(field: FieldInfo) -> bool:
    """True if the setting has a default that's added to the configuration if it's missing."""
    return not field.is_required() and not any(isinstance(m, _NoDefault) for m in field.metadata)


class _ConfigModel(BaseModel):
    # Strict - so values are validated as they are, without coercion (e.g. "5" for an int).
    model_config = ConfigDict(extra="allow", strict=True)


class UnfilledTimeoutConfig(_ConfigModel):
    """Timeout configuration for unfilled orders."""

    entry: OptionalSetting[float] = Field(
        default=None, ge=1, description="Timeout for entry orders in unit."
    )
    exit: OptionalSetting[float] = Field(
        default=None, ge=1, description="Timeout for exit orders in unit."
    )
    exit_timeout_count: float = Field(
        default=0, ge=0, description="Number of times to retry exit orders before giving up."
    )
    unit: Annotated[str, Choices(TIMEOUT_UNITS)] = Field(
        default="minutes", description="Unit of time for the timeout (e.g., seconds, minutes)."
    )


class DepthOfMarketConfig(_ConfigModel):
    """Configuration for checking the depth of the market."""

    enabled: OptionalSetting[bool] = Field(
        default=None, description="Enable or disable depth of market check."
    )
    bids_to_ask_delta: OptionalSetting[float] = Field(
        default=None, ge=0, description="Delta between bids and asks to consider."
    )


class EntryPricingConfig(_ConfigModel):
    """Configuration for entry pricing."""

    price_last_balance: OptionalSetting[float] = Field(
        default=None, ge=0, le=1, description="Balance ratio for the last price."
    )
    price_side: Annotated[str, Choices(PRICING_SIDES)] = Field(
        default="same", description="Side of the price to use (e.g., bid, ask, same)."
    )
    use_order_book: OptionalSetting[bool] = Field(
        default=None, description="Whether to use the order book for pricing."
    )
    order_book_top: OptionalSetting[int] = Field(
        default=None, ge=1, le=50, description="Top N levels of the order book to consider."
    )
    check_depth_of_market: OptionalSetting[DepthOfMarketConfig] = Field(
        default=None, description="Configuration for checking the depth of the market."
    )


class ExitPricingConfig(_ConfigModel):
    """Configuration for exit pricing."""

    price_side: Annotated[str, Choices(PRICING_SIDES)] = Field(
        default="same", description="Side of the price to use (e.g., bid, ask, same)."
    )
    price_last_balance: OptionalSetting[float] = Field(
        default=None, ge=0, le=1, description="Balance ratio for the last price."
    )
    use_order_book: OptionalSetting[bool] = Field(
        default=None, description="Whether to use the order book for pricing."
    )
    order_book_top: OptionalSetting[int] = Field(
        default=None, ge=1, le=50, description="Top N levels of the order book to consider."
    )


class OrderTypesConfig(_ConfigModel):
    """Configuration of order types."""

    entry: Annotated[str, Choices(ORDERTYPE_POSSIBILITIES)] = Field(
        description="Order type for entry (e.g., limit, market)."
    )
    exit: Annotated[str, Choices(ORDERTYPE_POSSIBILITIES)] = Field(
        description="Order type for exit (e.g., limit, market)."
    )
    force_exit: OptionalSetting[Annotated[str, Choices(ORDERTYPE_POSSIBILITIES)]] = Field(
        default=None, description="Order type for forced exit (e.g., limit, market)."
    )
    force_entry: OptionalSetting[Annotated[str, Choices(ORDERTYPE_POSSIBILITIES)]] = Field(
        default=None, description="Order type for forced entry (e.g., limit, market)."
    )
    emergency_exit: Annotated[str, Choices(ORDERTYPE_POSSIBILITIES)] = Field(
        default="market", description="Order type for emergency exit (e.g., limit, market)."
    )
    stoploss: Annotated[str, Choices(ORDERTYPE_POSSIBILITIES)] = Field(
        description="Order type for stop loss (e.g., limit, market)."
    )
    stoploss_on_exchange: bool = Field(description="Whether to place stop loss on the exchange.")
    stoploss_price_type: OptionalSetting[Annotated[str, Choices(STOPLOSS_PRICE_TYPES)]] = Field(
        default=None, description="Price type for stop loss (e.g., last, mark, index)."
    )
    stoploss_on_exchange_interval: OptionalSetting[float] = Field(
        default=None, description="Interval for stop loss on exchange in seconds."
    )
    stoploss_on_exchange_limit_ratio: OptionalSetting[float] = Field(
        default=None, ge=0.0, le=1.0, description="Limit ratio for stop loss on exchange."
    )


class OrderTimeInForceConfig(_ConfigModel):
    """Time in force configuration for orders."""

    entry: Annotated[str, Choices(ORDERTIF_POSSIBILITIES)] = Field(
        description="Time in force for entry orders."
    )
    exit: Annotated[str, Choices(ORDERTIF_POSSIBILITIES)] = Field(
        description="Time in force for exit orders."
    )


class CoingeckoConfig(_ConfigModel):
    """Configuration for CoinGecko API."""

    is_demo: bool = Field(default=True, description="Whether to use CoinGecko in demo mode.")
    api_key: str = Field(description="API key for accessing CoinGecko.")


class ExchangeWsConfig(_ConfigModel):
    model_config = ConfigDict(extra="forbid")

    ohlcv: OptionalSetting[bool] = Field(default=None)
    orderbook: OptionalSetting[bool] = Field(default=None)


class ExchangeConfig(_ConfigModel):
    """Exchange configuration settings."""

    name: str = Field(description="Name of the exchange.")
    api_key: NullableSetting[str] = Field(
        default=None,
        description=f"API key for the exchange. {_VIA_ENV} FREQTRADE__EXCHANGE__API_KEY",
    )
    key: NullableSetting[str] = Field(
        default=None,
        description=(
            f"API key for the exchange. {_VIA_ENV} FREQTRADE__EXCHANGE__KEY "
            "Deprecated, use api_key instead."
        ),
    )
    secret: str | None = Field(
        default=None,
        description=f"API secret for the exchange. {_VIA_ENV} FREQTRADE__EXCHANGE__SECRET",
    )
    password: str | None = Field(
        default=None,
        description=(
            f"Password for the exchange, if required. {_VIA_ENV} FREQTRADE__EXCHANGE__PASSWORD"
        ),
    )
    uid: NullableSetting[str] = Field(
        default=None,
        description=f"User ID for the exchange, if required. {_VIA_ENV} FREQTRADE__EXCHANGE__UID",
    )
    account_id: NullableSetting[str] = Field(
        default=None,
        description=(
            f"Account ID for the exchange, if required. {_VIA_ENV} FREQTRADE__EXCHANGE__ACCOUNT_ID"
        ),
    )
    wallet_address: NullableSetting[str] = Field(
        default=None,
        description=(
            "Wallet address for the exchange, if required. Usually used by DEX "
            f"exchanges. {_VIA_ENV} FREQTRADE__EXCHANGE__WALLET_ADDRESS"
        ),
    )
    private_key: NullableSetting[str] = Field(
        default=None,
        description=(
            "Private key for the exchange, if required. Usually used by DEX "
            f"exchanges. {_VIA_ENV} FREQTRADE__EXCHANGE__PRIVATE_KEY"
        ),
    )
    pair_whitelist: OptionalSetting[UniqueList[str]] = Field(
        default=None, description="List of whitelisted trading pairs."
    )
    pair_blacklist: OptionalSetting[UniqueList[str]] = Field(
        default=None, description="List of blacklisted trading pairs."
    )
    log_responses: bool = Field(
        default=False,
        description=(
            "Log responses from the exchange. Useful/required to debug issues with "
            "order processing."
        ),
    )
    enable_ws: bool | ExchangeWsConfig = Field(
        default=True,
        description=(
            "Enable WebSocket connections to the exchange. Either a boolean to "
            "enable/disable all streams, or an object for per-stream control (e.g. "
            '{"ohlcv": true, "orderbook": false}).'
        ),
    )
    unknown_fee_rate: OptionalSetting[float] = Field(
        default=None, description="Fee rate for unknown markets."
    )
    outdated_offset: OptionalSetting[int] = Field(
        default=None, ge=1, description="Offset for outdated data in minutes."
    )
    markets_refresh_interval: int = Field(
        default=60, description="Interval for refreshing market data in minutes."
    )
    skip_open_order_update: bool = Field(
        default=False,
        description=(
            "Skip open order updates on startup should the exchange cause problems. "
            "Only relevant in live conditions."
        ),
    )
    use_public_trades: bool = Field(
        default=False,
        description=(
            "Download public trades from the exchange to build orderflow data. "
            "Requires the `orderflow` configuration section."
        ),
    )
    ccxt_config: OptionalSetting[dict[str, Any]] = Field(
        default=None,
        description=(
            "CCXT configuration settings - applicable to both synchronous and asynchronous usage."
        ),
    )
    ccxt_async_config: OptionalSetting[dict[str, Any]] = Field(
        default=None,
        description=(
            "CCXT asynchronous configuration settings. Usually ccxt_config should be used instead."
        ),
    )
    ccxt_sync_config: OptionalSetting[dict[str, Any]] = Field(
        default=None,
        description=(
            "CCXT synchronous configuration settings. Usually ccxt_config should be used instead."
        ),
    )


class InformativeExchangeConfig(_ConfigModel):
    """Settings for an informative exchange. Read-only - credentials are not allowed."""

    model_config = ConfigDict(extra="forbid")

    trading_mode: OptionalSetting[Annotated[str, Choices(TRADING_MODES)]] = Field(
        default=None,
        description="Trading mode for this exchange. Defaults to the bot's trading mode.",
    )
    ccxt_config: OptionalSetting[dict[str, Any]] = Field(
        default=None, description=ExchangeConfig.model_fields["ccxt_config"].description
    )
    ccxt_async_config: OptionalSetting[dict[str, Any]] = Field(
        default=None, description=ExchangeConfig.model_fields["ccxt_async_config"].description
    )
    ccxt_sync_config: OptionalSetting[dict[str, Any]] = Field(
        default=None, description=ExchangeConfig.model_fields["ccxt_sync_config"].description
    )
    enable_ws: OptionalSetting[bool | ExchangeWsConfig] = Field(
        default=None, description=ExchangeConfig.model_fields["enable_ws"].description
    )
    markets_refresh_interval: OptionalSetting[int] = Field(
        default=None,
        description=ExchangeConfig.model_fields["markets_refresh_interval"].description,
    )


class LogConfig(_ConfigModel):
    """Logging configuration, following the `logging.config.dictConfig` format."""

    version: Literal[1]
    formatters: dict[str, Any]
    handlers: dict[str, Any]
    root: dict[str, Any]


class FreqaiSvmParams(_ConfigModel):
    """All parameters available in Sklearn's `SGDOneClassSVM()`."""

    shuffle: bool = Field(default=False, description="Whether to shuffle data before applying SVM.")
    nu: float = Field(default=0.1)


class FreqaiFeatureParameters(_ConfigModel):
    """The parameters used to engineer the feature set"""

    include_corr_pairlist: list[Any] = Field(
        description="List of correlated pairs to include in the features."
    )
    include_timeframes: list[Any] = Field(
        description=(
            "A list of timeframes that all indicators in "
            "`feature_engineering_expand_*()` will be created for."
        )
    )
    label_period_candles: OptionalSetting[int] = Field(
        default=None,
        description=(
            "Number of candles into the future to use for labeling the period. This "
            "can be used in `set_freqai_targets()`."
        ),
    )
    include_shifted_candles: int = Field(
        default=0,
        description=(
            "Add features from previous candles to subsequent candles with the "
            "intent of adding historical information."
        ),
    )
    DI_threshold: float = Field(
        default=0,
        description=(
            "Activates the use of the Dissimilarity Index for outlier detection when set to > 0."
        ),
    )
    weight_factor: float = Field(
        default=0, description="Weight training data points according to their recency."
    )
    principal_component_analysis: bool = Field(
        default=False,
        description=(
            "Automatically reduce the dimensionality of the data set using Principal"
            " Component Analysis"
        ),
    )
    indicator_periods_candles: OptionalSetting[list[Annotated[float, Field(ge=1)]]] = Field(
        default=None,
        description=(
            "Time periods to calculate indicators for. The indicators are added to "
            "the base indicator dataset."
        ),
    )
    use_SVM_to_remove_outliers: bool = Field(
        default=False, description="Use SVM to remove outliers from the features."
    )
    plot_feature_importances: int = Field(
        default=0, description="Create feature importance plots for each model."
    )
    svm_params: OptionalSetting[FreqaiSvmParams] = Field(
        default=None, description="All parameters available in Sklearn's `SGDOneClassSVM()`."
    )
    shuffle_after_split: bool = Field(
        default=False,
        description=(
            "Split the data into train and test sets, and then shuffle both sets individually."
        ),
    )
    buffer_train_data_candles: int = Field(
        default=0,
        description=(
            "Cut `buffer_train_data_candles` off the beginning and end of the "
            "training data *after* the indicators were populated."
        ),
    )


class FreqaiDataSplitParameters(_ConfigModel):
    test_size: OptionalSetting[float] = Field(default=None)
    random_state: OptionalSetting[int] = Field(default=None)
    shuffle: bool = Field(default=False)


class FreqaiRewardParameters(_ConfigModel):
    """Parameters for configuring the reward model."""

    rr: float = Field(default=1, description="Reward ratio parameter.")
    profit_aim: float = Field(default=0.025, description="Profit aim parameter.")


class FreqaiRLConfig(_ConfigModel):
    drop_ohlc_from_features: bool = Field(
        default=False, description="Do not include the normalized ohlc data in the feature set."
    )
    train_cycles: OptionalSetting[int] = Field(
        default=None, description="Number of training cycles to perform."
    )
    max_trade_duration_candles: OptionalSetting[int] = Field(
        default=None,
        description="Guides the agent training to keep trades below desired length.",
    )
    add_state_info: bool = Field(
        default=False,
        description="Include state information in the feature set for training and inference.",
    )
    max_training_drawdown_pct: float = Field(
        default=0.02, description="Maximum allowed drawdown percentage during training."
    )
    cpu_count: int = Field(default=1, description="Number of threads/CPU's to use for training.")
    model_type: str = Field(
        default="PPO", description="Model string from stable_baselines3 or SBcontrib."
    )
    policy_type: str = Field(
        default="MlpPolicy",
        description="One of the available policy types from stable_baselines3.",
    )
    net_arch: list[Any] = Field(
        default=[128, 128], description="Architecture of the neural network."
    )
    randomize_starting_position: bool = Field(
        default=False,
        description="Randomize the starting point of each episode to avoid overfitting.",
    )
    progress_bar: bool = Field(
        default=True, description="Display a progress bar with the current progress."
    )
    model_reward_parameters: OptionalSetting[FreqaiRewardParameters] = Field(
        default=None, description="Parameters for configuring the reward model."
    )


class FreqaiConfig(_ConfigModel):
    enabled: bool = Field(default=False, description="Whether freqAI is enabled.")
    identifier: str = Field(
        description="A unique ID for the current model. Must be changed when modifying features.",
    )
    write_metrics_to_disk: bool = Field(default=False, description="Write metrics to disk?")
    purge_old_models: bool | float = Field(
        default=2, description="Number of models to keep on disk."
    )
    conv_width: int = Field(default=1, description="The width of a neural network input tensor.")
    train_period_days: int = Field(
        default=0,
        description="Number of days to use for the training data (width of the sliding window)",
    )
    backtest_period_days: float = Field(
        default=7,
        description=(
            "Number of days to inference from the trained model before sliding the "
            "`train_period_days` window "
        ),
    )
    live_retrain_hours: float = Field(
        default=0, description="Frequency of retraining during dry/live runs."
    )
    expiration_hours: float = Field(
        default=0,
        description=(
            "Avoid making predictions if a model is more than `expiration_hours` "
            "old. Defaults to 0 (no expiration)."
        ),
    )
    save_backtest_models: bool = Field(
        default=False, description="Save models to disk when running backtesting."
    )
    fit_live_predictions_candles: OptionalSetting[int] = Field(
        default=None,
        description=(
            "Number of historical candles to use for computing target (label) "
            "statistics from prediction data, instead of from the training dataset."
        ),
    )
    data_kitchen_thread_count: OptionalSetting[int] = Field(
        default=None,
        description=(
            "Designate the number of threads you want to use for data processing "
            "(outlier methods, normalization, etc.)."
        ),
    )
    activate_tensorboard: bool = Field(
        default=True, description="Indicate whether or not to activate tensorboard"
    )
    wait_for_training_iteration_on_reload: bool = Field(
        default=True,
        description="Wait for the next training iteration to complete after /reload or ctrl+c.",
    )
    continual_learning: bool = Field(
        default=False,
        description=(
            "Use the final state of the most recently trained model as starting "
            "point for the new model, allowing for incremental learning."
        ),
    )
    keras: bool = Field(default=False, description="Use Keras for model training.")
    override_exchange_check: bool = Field(
        default=False,
        description=(
            "Override the exchange check to force FreqAI to use exchanges that may "
            "not have enough historic data. Turn this to True if you know your "
            "FreqAI model and strategy do not require historical data."
        ),
    )
    feature_parameters: FreqaiFeatureParameters = Field(
        description="The parameters used to engineer the feature set"
    )
    data_split_parameters: FreqaiDataSplitParameters = Field(
        description="Additional parameters for scikit-learn's test_train_split() function."
    )
    model_training_parameters: OptionalSetting[dict[str, Any]] = Field(
        default=None,
        description=(
            "Flexible dictionary that includes all parameters available by the "
            "selected model library. "
        ),
    )
    rl_config: OptionalSetting[FreqaiRLConfig] = Field(default=None)


class ProducerConfig(_ConfigModel):
    name: str = Field(description="Name of the producer.")
    host: str = Field(description="Host of the producer.")
    port: int = Field(default=8080, ge=0, le=65535, description="Port of the producer.")
    secure: bool = Field(
        default=False, description="Whether to use SSL to connect to the producer."
    )
    ws_token: str = Field(description="WebSocket token for the producer.")
    request_full_dataframe: bool = Field(
        default=False,
        description=(
            "Receive the full analyzed dataframe from this producer on every update "
            "instead of only the latest candle."
        ),
    )


class ExternalMessageConsumerConfig(_ConfigModel):
    """Configuration for external message consumer."""

    enabled: bool = Field(
        default=False, description="Whether the external message consumer is enabled."
    )
    producers: list[ProducerConfig] = Field(
        description="List of producers for the external message consumer."
    )
    wait_timeout: OptionalSetting[int] = Field(
        default=None, ge=0, description="Wait timeout in seconds."
    )
    sleep_time: OptionalSetting[int] = Field(
        default=None, ge=0, description="Sleep time in seconds before retrying to connect."
    )
    ping_timeout: OptionalSetting[int] = Field(
        default=None, ge=0, description="Ping timeout in seconds."
    )
    remove_entry_exit_signals: bool = Field(
        default=False, description="Remove signal columns from the dataframe (set them to 0)"
    )
    initial_candle_limit: int = Field(
        default=1500, ge=FULL_DATAFRAME_THRESHOLD, le=1500, description="Initial candle limit."
    )
    message_size_limit: int = Field(
        default=8, ge=1, le=20, description="Message size limit in megabytes."
    )


class ExperimentalConfig(_ConfigModel):
    """Experimental configuration."""

    block_bad_exchanges: OptionalSetting[bool] = Field(default=None)


class PairlistConfig(_ConfigModel):
    method: Annotated[str, Choices(AVAILABLE_PAIRLISTS)] = Field(
        description="Method used for generating the pairlist."
    )


class TelegramNotificationSettings(_ConfigModel):
    """Settings for different types of notifications."""

    status: OptionalSetting[Annotated[str, Choices(TELEGRAM_SETTING_OPTIONS)]] = Field(
        default=None, description="Telegram setting for status updates."
    )
    warning: OptionalSetting[Annotated[str, Choices(TELEGRAM_SETTING_OPTIONS)]] = Field(
        default=None, description="Telegram setting for warnings."
    )
    startup: OptionalSetting[Annotated[str, Choices(TELEGRAM_SETTING_OPTIONS)]] = Field(
        default=None, description="Telegram setting for startup messages."
    )
    entry: OptionalSetting[Annotated[str, Choices(TELEGRAM_SETTING_OPTIONS)]] = Field(
        default=None, description="Telegram setting for entry signals."
    )
    entry_fill: Annotated[str, Choices(TELEGRAM_SETTING_OPTIONS)] = Field(
        default="off", description="Telegram setting for entry fill signals."
    )
    entry_cancel: OptionalSetting[Annotated[str, Choices(TELEGRAM_SETTING_OPTIONS)]] = Field(
        default=None, description="Telegram setting for entry cancel signals."
    )
    exit: OptionalSetting[str | dict[str, Annotated[str, Choices(TELEGRAM_SETTING_OPTIONS)]]] = (
        Field(default=None, description="Telegram setting for exit signals.")
    )
    exit_fill: str | dict[str, Annotated[str, Choices(TELEGRAM_SETTING_OPTIONS)]] = Field(
        default="on", description="Telegram setting for exit fill signals."
    )
    exit_cancel: OptionalSetting[Annotated[str, Choices(TELEGRAM_SETTING_OPTIONS)]] = Field(
        default=None, description="Telegram setting for exit cancel signals."
    )
    protection_trigger: Annotated[str, Choices(TELEGRAM_SETTING_OPTIONS)] = Field(
        default="on", description="Telegram setting for protection triggers."
    )
    protection_trigger_global: Annotated[str, Choices(TELEGRAM_SETTING_OPTIONS)] = Field(
        default="on", description="Telegram setting for global protection triggers."
    )
    liquidation_warning: Annotated[str, Choices(TELEGRAM_SETTING_OPTIONS)] = Field(
        default="on", description="Telegram setting for liquidation warnings."
    )


class TelegramConfig(_ConfigModel):
    """Telegram settings."""

    enabled: bool = Field(description="Enable Telegram notifications.")
    token: str = Field(description="Telegram bot token.")
    chat_id: str = Field(
        description=f"Telegram chat or group ID. {_VIA_ENV} FREQTRADE__TELEGRAM__CHAT_ID"
    )
    topic_id: OptionalSetting[str] = Field(
        default=None,
        description=(
            f"Telegram topic ID - only applicable for group chats. {_VIA_ENV} "
            "FREQTRADE__TELEGRAM__TOPIC_ID"
        ),
    )
    authorized_users: OptionalSetting[UniqueList[str]] = Field(
        default=None, description="Authorized users for the bot."
    )
    allow_custom_messages: bool = Field(
        default=True, description="Allow sending custom messages from the Strategy."
    )
    balance_dust_level: OptionalSetting[float] = Field(
        default=None, ge=0.0, description="Minimum balance level to consider as dust."
    )
    notification_settings: TelegramNotificationSettings = Field(
        default={},
        validate_default=True,
        description="Settings for different types of notifications.",
    )
    reload: OptionalSetting[bool] = Field(
        default=None, description="Add Reload button to certain messages."
    )


class WebhookConfig(_ConfigModel):
    """Webhook settings."""

    enabled: OptionalSetting[bool] = Field(
        default=None, description="Enable webhook notifications."
    )
    url: OptionalSetting[str] = Field(
        default=None, description=f"Webhook URL. {_VIA_ENV} FREQTRADE__WEBHOOK__URL"
    )
    format: Annotated[str, Choices(WEBHOOK_FORMAT_OPTIONS)] = Field(default="form")
    retries: OptionalSetting[int] = Field(default=None, ge=0)
    retry_delay: OptionalSetting[float] = Field(default=None, ge=0)
    status: OptionalSetting[dict[str, Any]] = Field(default=None)
    warning: OptionalSetting[dict[str, Any]] = Field(default=None)
    exception: OptionalSetting[dict[str, Any]] = Field(default=None)
    startup: OptionalSetting[dict[str, Any]] = Field(default=None)
    entry: OptionalSetting[dict[str, Any]] = Field(default=None)
    entry_fill: OptionalSetting[dict[str, Any]] = Field(default=None)
    entry_cancel: OptionalSetting[dict[str, Any]] = Field(default=None)
    exit: OptionalSetting[dict[str, Any]] = Field(default=None)
    exit_fill: OptionalSetting[dict[str, Any]] = Field(default=None)
    exit_cancel: OptionalSetting[dict[str, Any]] = Field(default=None)
    protection_trigger: OptionalSetting[dict[str, Any]] = Field(default=None)
    protection_trigger_global: OptionalSetting[dict[str, Any]] = Field(default=None)
    liquidation_warning: OptionalSetting[dict[str, Any]] = Field(default=None)
    strategy_msg: OptionalSetting[dict[str, Any]] = Field(default=None)
    whitelist: OptionalSetting[dict[str, Any]] = Field(default=None)
    analyzed_df: OptionalSetting[dict[str, Any]] = Field(default=None)
    full_analyzed_df: OptionalSetting[dict[str, Any]] = Field(default=None)
    new_candle: OptionalSetting[dict[str, Any]] = Field(default=None)


class DiscordConfig(_ConfigModel):
    """Discord settings."""

    enabled: OptionalSetting[bool] = Field(default=None)
    webhook_url: OptionalSetting[str] = Field(
        default=None,
        description=f"Discord webhook URL. {_VIA_ENV} FREQTRADE__DISCORD__WEBHOOK_URL",
    )
    exit_fill: list[dict[str, Any]] = Field(
        default=[
            {"Trade ID": "{trade_id}"},
            {"Exchange": "{exchange}"},
            {"Pair": "{pair}"},
            {"Direction": "{direction}"},
            {"Open rate": "{open_rate}"},
            {"Close rate": "{close_rate}"},
            {"Amount": "{amount}"},
            {"Open date": "{open_date:%Y-%m-%d %H:%M:%S}"},
            {"Close date": "{close_date:%Y-%m-%d %H:%M:%S}"},
            {"Profit": "{profit_amount} {stake_currency}"},
            {"Profitability": "{profit_ratio:z.2%}"},
            {"Enter tag": "{enter_tag}"},
            {"Exit Reason": "{exit_reason}"},
            {"Strategy": "{strategy}"},
            {"Timeframe": "{timeframe}"},
        ]
    )
    entry_fill: list[dict[str, Any]] = Field(
        default=[
            {"Trade ID": "{trade_id}"},
            {"Exchange": "{exchange}"},
            {"Pair": "{pair}"},
            {"Direction": "{direction}"},
            {"Open rate": "{open_rate}"},
            {"Amount": "{amount}"},
            {"Open date": "{open_date:%Y-%m-%d %H:%M:%S}"},
            {"Enter tag": "{enter_tag}"},
            {"Strategy": "{strategy} {timeframe}"},
        ]
    )


class ApiServerConfig(_ConfigModel):
    """API server settings."""

    enabled: bool = Field(description="Whether the API server is enabled.")
    listen_ip_address: str = Field(
        description="IP address the API server listens on.", json_schema_extra={"format": "ipv4"}
    )
    listen_port: int = Field(ge=1024, le=65535, description="Port the API server listens on.")
    username: str = Field(description="Username for API server authentication.")
    password: str = Field(description="Password for API server authentication.")
    ws_token: OptionalSetting[str | list[str]] = Field(
        default=None, description="WebSocket token for API server."
    )
    jwt_secret_key: str = Field(
        min_length=32,
        description="Secret key for JWT authentication.",
    )
    CORS_origins: OptionalSetting[list[str]] = Field(
        default=None, description="List of allowed CORS origins."
    )
    verbosity: OptionalSetting[Annotated[str, Choices(["error", "info"])]] = Field(
        default=None, description="Logging verbosity level."
    )


class InternalsConfig(_ConfigModel):
    """Internal settings."""

    process_throttle_secs: OptionalSetting[int] = Field(
        default=None, description="Minimum loop duration for one bot iteration in seconds."
    )
    interval: OptionalSetting[int] = Field(default=None, description="Interval time in seconds.")
    sd_notify: OptionalSetting[bool] = Field(default=None, description="Enable systemd notify.")


class OrderflowConfig(_ConfigModel):
    """Settings related to order flow."""

    cache_size: float = Field(
        default=1500, ge=1, description="Size of the cache for order flow data."
    )
    max_candles: float = Field(
        default=1500, ge=1, description="Maximum number of candles to consider."
    )
    scale: float = Field(ge=0.0, description="Scale factor for order flow data.")
    stacked_imbalance_range: float = Field(ge=0, description="Range for stacked imbalance.")
    imbalance_volume: float = Field(ge=0, description="Volume threshold for imbalance.")
    imbalance_ratio: float = Field(ge=0.0, description="Ratio threshold for imbalance.")


class FtConfig(_ConfigModel):
    """The freqtrade configuration."""

    max_open_trades: OptionalSetting[float] = Field(
        default=None, ge=-1, description="Maximum number of open trades. -1 for unlimited."
    )
    timeframe: OptionalSetting[str] = Field(
        default=None,
        description=(
            f"The timeframe to use (e.g `1m`, `5m`, `15m`, `30m`, `1h` ...). {_IN_STRATEGY}"
        ),
    )
    proxy_coin: OptionalSetting[str] = Field(
        default=None,
        description="Proxy coin - must be used for specific futures modes (e.g. BNFCR)",
    )
    stake_currency: OptionalSetting[str] = Field(
        default=None, description="Currency used for staking."
    )
    stake_amount: OptionalSetting[
        Annotated[float, Field(ge=0.0001)] | Annotated[str, Choices([UNLIMITED_STAKE_AMOUNT])]
    ] = Field(default=None, description="Amount to stake per trade.")
    tradable_balance_ratio: float = Field(
        default=0.99, ge=0.0, le=1, description="Ratio of balance that is tradable."
    )
    available_capital: OptionalSetting[float] = Field(
        default=None, ge=0, description="Total capital available for trading."
    )
    amend_last_stake_amount: bool = Field(
        default=False, description="Whether to amend the last stake amount."
    )
    last_stake_amount_min_ratio: float = Field(
        default=0.5, ge=0.0, le=1.0, description="Minimum ratio for the last stake amount."
    )
    fiat_display_currency: OptionalSetting[Annotated[str, Choices(SUPPORTED_FIAT)]] = Field(
        default=None, description="Fiat currency for display purposes."
    )
    dry_run: OptionalSetting[bool] = Field(
        default=None, description="Enable or disable dry run mode."
    )
    dry_run_wallet: float | dict[Annotated[str, Field(pattern=r"^[a-zA-Z0-9]+$")], float] = Field(
        default=DRY_RUN_WALLET, description="Initial wallet balance for dry run mode."
    )
    cancel_open_orders_on_exit: bool = Field(
        default=False, description="Cancel open orders when exiting."
    )
    process_only_new_candles: OptionalSetting[bool] = Field(
        default=None, description="Process only new candles."
    )
    minimal_roi: OptionalSetting[dict[Annotated[str, Field(pattern=r"^[0-9.]+$")], float]] = Field(
        default=None, description=f"Minimum return on investment. {_IN_STRATEGY}"
    )
    amount_reserve_percent: OptionalSetting[float] = Field(
        default=None, ge=0.0, le=0.5, description="Percentage of amount to reserve."
    )
    stoploss: OptionalSetting[float] = Field(
        default=None,
        lt=0,
        description=f"Value (as ratio) to use as Stoploss value. {_IN_STRATEGY}",
    )
    trailing_stop: OptionalSetting[bool] = Field(
        default=None, description=f"Enable or disable trailing stop. {_IN_STRATEGY}"
    )
    trailing_stop_positive: OptionalSetting[float] = Field(
        default=None,
        ge=0,
        le=1,
        description=f"Positive offset for trailing stop. {_IN_STRATEGY}",
    )
    trailing_stop_positive_offset: OptionalSetting[float] = Field(
        default=None,
        ge=0,
        le=1,
        description=f"Offset for trailing stop to activate. {_IN_STRATEGY}",
    )
    trailing_only_offset_is_reached: OptionalSetting[bool] = Field(
        default=None,
        description=f"Use trailing stop only when offset is reached. {_IN_STRATEGY}",
    )
    use_exit_signal: OptionalSetting[bool] = Field(
        default=None, description=f"Use exit signal for trades. {_IN_STRATEGY}"
    )
    exit_profit_only: OptionalSetting[bool] = Field(
        default=None,
        description=(
            "Exit only when in profit. Exit signals are ignored as long as profit is"
            f" < exit_profit_offset. {_IN_STRATEGY}"
        ),
    )
    exit_profit_offset: OptionalSetting[float] = Field(
        default=None, description=f"Offset for profit exit. {_IN_STRATEGY}"
    )
    recursive_strategy_search: OptionalSetting[bool] = Field(
        default=None, description="Enable recursive strategy search."
    )
    strategy: NullableSetting[str] = Field(
        default=None,
        description=(
            "Strategy class name (must be available in the user directory under "
            "strategies). Additional search paths can be added via strategy_path."
        ),
    )
    strategy_path: OptionalSetting[str] = Field(
        default=None, description="Additional lookup path for strategy classes."
    )
    user_data_dir: OptionalSetting[Any] = Field(
        default=None, description="Path to the user data directory."
    )
    datadir: OptionalSetting[Any] = Field(default=None, description="Path to the data directory.")
    fee: OptionalSetting[float] = Field(
        default=None,
        ge=0,
        le=0.1,
        description="Trading fee percentage. Can help to simulate slippage in backtesting",
    )
    ignore_roi_if_entry_signal: OptionalSetting[bool] = Field(
        default=None, description=f"Ignore ROI if entry signal is present. {_IN_STRATEGY}"
    )
    ignore_buying_expired_candle_after: OptionalSetting[float] = Field(
        default=None, description=f"Ignore buying after candle expiration time. {_IN_STRATEGY}"
    )
    trading_mode: OptionalSetting[Annotated[str, Choices(TRADING_MODES)]] = Field(
        default=None, description="Mode of trading (e.g., spot, futures)."
    )
    margin_mode: OptionalSetting[Annotated[str, Choices(MARGIN_MODES)]] = Field(
        default=None, description="Margin mode for trading."
    )
    reduce_df_footprint: bool = Field(
        default=False,
        description="Reduce DataFrame footprint by casting columns to float32/int32.",
    )
    minimum_trade_amount: float = Field(
        default=10, description="Minimum amount for a trade - only used for lookahead-analysis"
    )
    targeted_trade_amount: float = Field(
        default=20, description="Targeted trade amount for lookahead analysis."
    )
    lookahead_analysis_exportfilename: OptionalSetting[str] = Field(
        default=None, description="csv Filename for lookahead analysis export."
    )
    startup_candle: UniqueList[Any] = Field(
        default=[199, 399, 499, 999, 1999],
        description="Startup candle configuration.",
    )
    liquidation_buffer: float = Field(
        default=0.05, ge=0.0, le=0.99, description="Buffer ratio for liquidation."
    )
    liquidation_warn_ratio: float = Field(
        default=0.2,
        ge=0.0,
        le=0.99,
        description=(
            "Notify when the distance to a position's liquidation stop falls below "
            "this fraction of the price move that would use up its margin - with the"
            " default of 0.2, once the stop is less than 2% away at 10x leverage. "
            "Set to 0 to disable."
        ),
    )
    backtest_breakdown: OptionalSetting[list[Annotated[str, Choices(BACKTEST_BREAKDOWNS)]]] = Field(
        default=None, description="Breakdown configuration for backtesting."
    )
    backtest_cache: OptionalSetting[Annotated[str, Choices(BACKTEST_CACHE_AGE)]] = Field(
        default=None, description="Load a cached backtest result no older than specified age."
    )
    skip_wallet_history_migration: OptionalSetting[bool] = Field(
        default=None, description="Disable wallet history migration."
    )
    hyperopt_path: OptionalSetting[str] = Field(
        default=None, description="Specify additional lookup path for Hyperopt Loss functions."
    )
    epochs: OptionalSetting[int] = Field(
        default=None, ge=1, description="Number of training epochs for Hyperopt."
    )
    early_stop: OptionalSetting[int] = Field(
        default=None,
        ge=0,
        description="Early stop hyperopt if no improvement after <epochs>. Set to 0 to disable.",
    )
    spaces: list[str] = Field(
        default=["default"],
        description=(
            "Hyperopt parameter spaces to optimize. Default is the default set and "
            "includes all spaces except for 'trailing', 'protection', and 'trades'."
        ),
    )
    analyze_per_epoch: OptionalSetting[bool] = Field(
        default=None, description="Perform analysis after each epoch in Hyperopt."
    )
    print_all: bool = Field(
        default=False, description="Print all hyperopt trials, not just the best ones."
    )
    hyperopt_jobs: int = Field(
        default=-1,
        description=(
            "The number of concurrently running jobs for hyperoptimization (hyperopt"
            " worker processes). If -1 (default), all CPUs are used, for -2, all "
            "CPUs but one are used, etc. If 1 is given, no parallel computing is "
            "used."
        ),
    )
    hyperopt_random_state: OptionalSetting[int] = Field(
        default=None, ge=0, description="Random state for hyperopt trials."
    )
    hyperopt_min_trades: OptionalSetting[int] = Field(
        default=None, ge=0, description="Minimum number of trades per epoch for hyperopt."
    )
    hyperopt_loss: OptionalSetting[str] = Field(
        default=None,
        description=(
            "The class name of the hyperopt loss function class (IHyperOptLoss). "
            "Different functions can generate completely different results, "
            "since the target for optimization is different. "
            f"Built-in Hyperopt-loss-functions are: {', '.join(HYPEROPT_LOSS_BUILTIN)}"
        ),
    )
    bot_name: OptionalSetting[str] = Field(
        default=None, description="Name of the trading bot. Passed via API to a client."
    )
    unfilledtimeout: OptionalSetting[UnfilledTimeoutConfig] = Field(
        default=None, description=f"Timeout configuration for unfilled orders. {_IN_STRATEGY}"
    )
    entry_pricing: OptionalSetting[EntryPricingConfig] = Field(
        default=None, description="Configuration for entry pricing."
    )
    exit_pricing: OptionalSetting[ExitPricingConfig] = Field(
        default=None, description="Configuration for exit pricing."
    )
    custom_price_max_distance_ratio: float = Field(
        default=0.02,
        ge=0.0,
        le=1,
        description="Maximum distance ratio between current and custom entry or exit price.",
    )
    order_types: OptionalSetting[OrderTypesConfig] = Field(
        default=None, description=f"Configuration of order types. {_IN_STRATEGY}"
    )
    order_time_in_force: OptionalSetting[OrderTimeInForceConfig] = Field(
        default=None, description=f"Time in force configuration for orders. {_IN_STRATEGY}"
    )
    coingecko: OptionalSetting[CoingeckoConfig] = Field(
        default=None, description="Configuration for CoinGecko API."
    )
    exchange: OptionalSetting[ExchangeConfig] = Field(
        default=None, description="Exchange configuration."
    )
    informative_exchanges: OptionalSetting[dict[str, InformativeExchangeConfig]] = Field(
        default=None,
        description=(
            "Optional settings for exchanges used via `@informative(..., "
            "exchange=...)`, keyed by exchange name. Informative exchanges are "
            "read-only and never use credentials. Only needed to override defaults."
        ),
    )
    log_config: OptionalSetting[LogConfig] = Field(
        default=None, description="Logging configuration."
    )
    freqaimodel: NullableSetting[str] = Field(
        default=None,
        description=(
            "FreqAI model class name (must be available in the user directory under "
            "freqaimodels). Additional search paths can be added via "
            "freqaimodel_path."
        ),
    )
    freqaimodel_path: OptionalSetting[str] = Field(
        default=None, description="Additional lookup path for FreqAI model classes."
    )
    freqai: OptionalSetting[FreqaiConfig] = Field(default=None, description="FreqAI configuration.")
    external_message_consumer: OptionalSetting[ExternalMessageConsumerConfig] = Field(
        default=None, description="Configuration for external message consumer."
    )
    experimental: OptionalSetting[ExperimentalConfig] = Field(
        default=None, description="Experimental configuration."
    )
    pairlists: OptionalSetting[list[PairlistConfig]] = Field(
        default=None, min_length=1, description="Configuration for pairlists."
    )
    telegram: OptionalSetting[TelegramConfig] = Field(
        default=None, description="Telegram settings."
    )
    webhook: OptionalSetting[WebhookConfig] = Field(default=None, description="Webhook settings.")
    discord: OptionalSetting[DiscordConfig] = Field(default=None, description="Discord settings.")
    api_server: OptionalSetting[ApiServerConfig] = Field(
        default=None, description="API server settings."
    )
    db_url: OptionalSetting[str] = Field(default=None, description="Database connection URL.")
    export: Annotated[str, Choices(EXPORT_OPTIONS)] = Field(
        default="trades", description="Type of data to export."
    )
    disableparamexport: OptionalSetting[bool] = Field(
        default=None, description="Disable parameter export."
    )
    initial_state: OptionalSetting[Annotated[str, Choices(["running", "paused", "stopped"])]] = (
        Field(default=None, description="Initial state of the system.")
    )
    force_entry_enable: OptionalSetting[bool] = Field(
        default=None, description="Force enable entry."
    )
    disable_dataframe_checks: OptionalSetting[bool] = Field(
        default=None, description="Disable checks on dataframes."
    )
    internals: InternalsConfig = Field(
        default={}, validate_default=True, description="Internal settings."
    )
    dataformat_ohlcv: Annotated[str, Choices(AVAILABLE_DATAHANDLERS)] = Field(
        default="feather", description="Data format for OHLCV data."
    )
    dataformat_trades: Annotated[str, Choices(AVAILABLE_DATAHANDLERS)] = Field(
        default="feather", description="Data format for trade data."
    )
    position_adjustment_enable: OptionalSetting[bool] = Field(
        default=None, description=f"Enable position adjustment. {_IN_STRATEGY}"
    )
    new_pairs_days: int = Field(
        default=30, description="Download data of new pairs for given number of days"
    )
    download_trades: OptionalSetting[bool] = Field(
        default=None, description="Download trades data by default (instead of ohlcv data)."
    )
    max_entry_position_adjustment: OptionalSetting[float] = Field(
        default=None,
        ge=-1,
        description=f"Maximum entry position adjustment allowed. {_IN_STRATEGY}",
    )
    add_config_files: OptionalSetting[list[str]] = Field(
        default=None, description="Additional configuration files to load."
    )
    orderflow: OptionalSetting[OrderflowConfig] = Field(
        default=None, description="Settings related to order flow."
    )

    @model_validator(mode="after")
    def _check_required_settings(self, info: ValidationInfo) -> Self:
        """
        Which settings are required depends on the runmode - and on whether the strategy
        has been loaded already (preliminary=False), as the strategy can provide some of them.
        """
        runmode = (self.model_extra or {}).get("runmode", RunMode.OTHER)
        preliminary = (info.context or {}).get("preliminary", False)
        missing = [
            key
            for key in get_required_settings(runmode, preliminary=preliminary)
            if getattr(self, key) is None
        ]
        if missing:
            raise PydanticCustomError(
                "missing_settings",
                "Missing required setting(s): {settings}",
                {"settings": ", ".join(missing)},
            )
        return self


SCHEMA_TRADE_REQUIRED = [
    "exchange",
    "timeframe",
    "max_open_trades",
    "stake_currency",
    "stake_amount",
    "tradable_balance_ratio",
    "last_stake_amount_min_ratio",
    "dry_run",
    "dry_run_wallet",
    "exit_pricing",
    "entry_pricing",
    "stoploss",
    "minimal_roi",
    "pairlists",
    "internals",
    "dataformat_ohlcv",
    "dataformat_trades",
]

SCHEMA_BACKTEST_REQUIRED = [
    "exchange",
    "stake_currency",
    "stake_amount",
    "pairlists",
    "dry_run_wallet",
    "dataformat_ohlcv",
    "dataformat_trades",
]
SCHEMA_BACKTEST_REQUIRED_FINAL = [
    *SCHEMA_BACKTEST_REQUIRED,
    "stoploss",
    "minimal_roi",
    "max_open_trades",
]

SCHEMA_MINIMAL_REQUIRED = [
    "exchange",
    "dry_run",
    "dataformat_ohlcv",
    "dataformat_trades",
]
SCHEMA_MINIMAL_WEBSERVER = [*SCHEMA_MINIMAL_REQUIRED, "api_server"]


def get_required_settings(runmode: RunMode, *, preliminary: bool) -> list[str]:
    if runmode in (RunMode.DRY_RUN, RunMode.LIVE):
        return SCHEMA_TRADE_REQUIRED
    if runmode in (RunMode.BACKTEST, RunMode.HYPEROPT):
        return SCHEMA_BACKTEST_REQUIRED if preliminary else SCHEMA_BACKTEST_REQUIRED_FINAL
    if runmode == RunMode.WEBSERVER:
        return SCHEMA_MINIMAL_WEBSERVER
    return SCHEMA_MINIMAL_REQUIRED


class _SchemaGenerator(GenerateJsonSchema):
    """Json schema generator omitting auto-generated titles and defaults of optional settings."""

    def field_title_should_be_set(self, schema: Any) -> bool:
        return False

    def model_schema(self, schema: core_schema.ModelSchema) -> JsonSchemaValue:
        json_schema = super().model_schema(schema)
        for name, field_schema in json_schema.get("properties", {}).items():
            if not has_default(schema["cls"].model_fields[name]):
                # None only represents the missing setting
                field_schema.pop("default", None)
        return json_schema

    def generate(self, schema: Any, mode: JsonSchemaMode = "validation") -> JsonSchemaValue:
        json_schema = super().generate(schema, mode=mode)
        _remove_model_titles(json_schema)
        return json_schema


def _remove_model_titles(json_schema: Any) -> None:
    if isinstance(json_schema, dict):
        if json_schema.get("type") == "object" and isinstance(json_schema.get("title"), str):
            del json_schema["title"]
        for value in json_schema.values():
            _remove_model_titles(value)
    elif isinstance(json_schema, list):
        for value in json_schema:
            _remove_model_titles(value)


def get_config_json_schema() -> dict[str, Any]:
    """Json schema for the configuration file, as published to schema.freqtrade.io."""
    return FtConfig.model_json_schema(schema_generator=_SchemaGenerator)
