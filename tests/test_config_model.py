import json
from copy import deepcopy

import cloudpickle
import orjson
import pytest
import rapidjson

from freqtrade.config_schema import FtConfig
from freqtrade.config_schema.config_model import ConfigModel
from freqtrade.config_schema.config_schema import (
    ExchangeConfig,
    InformativeExchangeConfig,
    InternalsConfig,
    PairlistConfig,
    TelegramNotificationSettings,
)
from freqtrade.configuration.config_validation import validate_config_schema
from freqtrade.exceptions import ConfigurationError


@pytest.fixture
def config(default_conf_usdt) -> FtConfig:
    return FtConfig(default_conf_usdt)


def test_config_model_is_dict(default_conf_usdt):
    default_conf_usdt["my_strategy_setting"] = {"value": 5}
    config = FtConfig(default_conf_usdt)
    assert isinstance(config, dict)
    assert isinstance(config["exchange"], dict)
    assert config == default_conf_usdt
    assert default_conf_usdt == config
    assert list(config) == list(default_conf_usdt)
    assert str(config) == str(default_conf_usdt)


@pytest.mark.parametrize(
    "dumps",
    [
        pytest.param(json.dumps, id="json"),
        pytest.param(rapidjson.dumps, id="rapidjson"),
        pytest.param(orjson.dumps, id="orjson"),
    ],
)
def test_config_model_json(dumps):
    # Strategies may serialize the configuration, or parts of it.
    data = {
        "dry_run": True,
        "exchange": {"name": "binance", "pair_whitelist": ["ETH/USDT"]},
        "pairlists": [{"method": "StaticPairList"}],
        "my_strategy_setting": {"value": 5},
    }
    config = FtConfig(data)
    assert dumps(config) == dumps(data)
    assert dumps(config.exchange) == dumps(data["exchange"])
    # Also with a default, which would be used for unsupported types
    assert dumps(config, default=str) == dumps(data)


def test_config_model_attributes_and_keys(config):
    assert config.exchange.name == config["exchange"]["name"] == "binance"

    config.exchange.name = "kraken"
    assert config["exchange"]["name"] == "kraken"
    config["exchange"]["name"] = "okx"
    assert config.exchange.name == "okx"

    config.exchange.pair_whitelist.append("NEW/USDT")
    assert "NEW/USDT" in config["exchange"]["pair_whitelist"]

    # Random keys are available through the dict interface, even if they match a method name
    config["my_key"] = 5
    config["items"] = 6
    assert config["my_key"] == 5
    assert config["items"] == 6
    assert dict(config.items())["items"] == 6


@pytest.mark.parametrize(
    "assign",
    [
        pytest.param(lambda c, key, value: setattr(c, key, value), id="attribute"),
        pytest.param(lambda c, key, value: c.__setitem__(key, value), id="key"),
        pytest.param(lambda c, key, value: c.update({key: value}), id="update"),
        pytest.param(lambda c, key, value: c.__ior__({key: value}), id="ior"),
    ],
)
def test_config_model_assignment_sets_both_interfaces(config, assign):
    def assert_both(section, key, expected):
        assert key in section
        assert section[key] == expected
        assert section.get(key) == expected
        assert getattr(section, key) == expected
        # Both return the same object, not just an equal one.
        assert getattr(section, key) is section[key]

    # Replaces an existing value
    assert config.stake_currency == "USDT"
    assign(config, "stake_currency", "BTC")
    assert_both(config, "stake_currency", "BTC")

    # Not set before - without and with default
    for key, value in (("proxy_coin", "BNFCR"), ("liquidation_buffer", 0.1)):
        assert key not in config
        assign(config, key, value)
        assert_both(config, key, value)

    # Falsy values don't fall back to the default
    assign(config, "liquidation_buffer", 0)
    assert_both(config, "liquidation_buffer", 0)

    # Nested settings
    assign(config.exchange, "name", "kraken")
    assert_both(config.exchange, "name", "kraken")
    assert config["exchange"]["name"] == "kraken"

    # Complete sections
    assign(config, "exchange", {"name": "okx"})
    assert_both(config, "exchange", {"name": "okx"})
    assert config["exchange"]["name"] == config.exchange.name == "okx"


def test_config_model_unset_settings(config):
    # No default
    assert "proxy_coin" not in config
    assert config.proxy_coin is None
    assert config.get("proxy_coin", "USDC") == "USDC"
    with pytest.raises(KeyError, match="proxy_coin"):
        config["proxy_coin"]

    # Has a default, which is only available as attribute
    assert "liquidation_buffer" not in config
    assert config.liquidation_buffer == 0.05
    assert config.get("liquidation_buffer") is None
    assert "liquidation_buffer" not in config

    # Default sections
    telegram = FtConfig({"telegram": {}}).telegram
    assert isinstance(telegram.notification_settings, TelegramNotificationSettings)
    assert telegram.notification_settings.entry_fill == "off"

    # Required setting
    exchange = ExchangeConfig()
    with pytest.raises(AttributeError, match=r"ExchangeConfig\.name is not set\."):
        _ = exchange.name

    # Mutable defaults are not shared
    FtConfig().spaces.append("buy")
    assert FtConfig().spaces == ["default"]


def test_config_model_dict_interface():
    config = ExchangeConfig({"name": "binance", "other": 1})
    assert list(config) == list(config.keys()) == ["name", "other"]
    assert list(config.values()) == ["binance", 1]
    assert len(config) == 2
    assert {**config} == dict(config) == {"name": "binance", "other": 1}
    assert not ExchangeConfig()

    config.update({"key": "abc"}, secret="def")
    assert config.setdefault("key", "xyz") == "abc"
    assert config.setdefault("uid", "xyz") == "xyz"
    assert config.uid == "xyz"

    assert config.pop("key") == "abc"
    assert config.key is None
    assert config.pop("key", "default") == "default"
    with pytest.raises(KeyError):
        config.pop("key")

    for key in ("other", "uid"):
        del config[key]
        assert key not in config
        with pytest.raises(KeyError):
            del config[key]
    # Required settings don't have a default to fall back to.
    del config.name
    with pytest.raises(AttributeError):
        _ = config.name
    with pytest.raises(AttributeError):
        del config.name

    config.clear()
    assert config == {}

    # Deleting resets to the default
    config.markets_refresh_interval = 5
    assert config["markets_refresh_interval"] == 5
    del config["markets_refresh_interval"]
    assert config.markets_refresh_interval == 60


def test_config_model_sections():
    config = FtConfig()
    config["exchange"] = {"name": "binance", "enable_ws": False}
    assert isinstance(config.exchange, ExchangeConfig)
    assert config.exchange.enable_ws is False
    config.exchange = {"name": "kraken"}
    assert isinstance(config.exchange, ExchangeConfig)
    assert config.exchange.name == "kraken"

    # Sections within lists and dicts
    config.update(
        {
            "pairlists": [{"method": "StaticPairList", "allow_inactive": True}],
            "informative_exchanges": {"kraken": {"trading_mode": "spot"}},
        }
    )
    assert isinstance(config.pairlists[0], PairlistConfig)
    assert config.pairlists[0]["allow_inactive"] is True
    assert isinstance(config.informative_exchanges["kraken"], InformativeExchangeConfig)
    assert config["informative_exchanges"] == {"kraken": {"trading_mode": "spot"}}

    # Existing sections and lists without sections are kept as they are.
    exchange = config.exchange
    config["exchange"] = exchange
    assert config.exchange is exchange
    whitelist = ["ETH/USDT"]
    config.exchange["pair_whitelist"] = whitelist
    assert config.exchange.pair_whitelist is whitelist

    # All ways to assign a section convert it
    config = FtConfig(exchange={"name": "a"}, entry_pricing={})
    config |= {"exit_pricing": {"price_side": "other"}}
    config.setdefault("telegram", {"enabled": True})
    assert isinstance(config, FtConfig)
    assert config.exchange.name == "a"
    assert config.entry_pricing.price_side == "same"
    assert config.exit_pricing.price_side == "other"
    assert config.telegram.enabled is True


def test_config_model_unknown_attributes(config):
    config["my_key"] = 5
    with pytest.raises(AttributeError, match=r"no attribute 'my_key'"):
        _ = config.my_key
    assert config["my_key"] == 5
    with pytest.raises(AttributeError, match=r"FtConfig has no setting 'exchnage'\."):
        config.exchnage = {}
    with pytest.raises(AttributeError, match=r"FtConfig has no setting 'my_key'\."):
        del config.my_key


def test_config_model_validate(default_conf_usdt):
    default_conf_usdt["informative_exchanges"] = {"kraken": {}}
    config = FtConfig(default_conf_usdt)
    assert validate_config_schema(config) is config
    assert config == validate_config_schema(default_conf_usdt)
    # Defaults are added as sections, too
    assert config["telegram"]["notification_settings"]["entry_fill"] == "off"
    assert config.telegram.notification_settings.entry_fill == "off"
    assert isinstance(config["internals"], InternalsConfig)

    # Informative exchanges don't allow unknown keys
    config.informative_exchanges["kraken"]["key"] = "abc"
    with pytest.raises(ConfigurationError, match=r"kraken\.key: Extra inputs are not"):
        validate_config_schema(config)
    del config["informative_exchanges"]
    config.exchange.name = 5
    with pytest.raises(ConfigurationError, match=r"exchange\.name: Input should be a valid string"):
        validate_config_schema(config)


@pytest.mark.parametrize(
    "func",
    [
        pytest.param(deepcopy, id="deepcopy"),
        # Hyperopt pickles the config to pass it to its worker processes.
        pytest.param(lambda x: cloudpickle.loads(cloudpickle.dumps(x)), id="cloudpickle"),
    ],
)
def test_config_model_deepcopy_pickle(config, func):
    config["my_key"] = {"a": [1]}
    new = func(config)
    assert type(new) is FtConfig
    assert new == config
    assert list(new) == list(config)

    new.exchange.name = "kraken"
    new["my_key"]["a"].append(2)
    new["stake_currency"] = "ETH"
    del new["timeframe"]
    assert config.exchange.name == "binance"
    assert config["my_key"] == {"a": [1]}
    assert config.stake_currency == "USDT"
    assert "timeframe" in config


def test_config_model_copy(config):
    config["my_key"] = 1
    new = config.copy()
    assert type(new) is FtConfig
    assert new.exchange is config.exchange
    new["my_key"] = 2
    new["proxy_coin"] = "BNFCR"
    del new["timeframe"]
    assert config["my_key"] == 1
    assert "proxy_coin" not in config
    assert "timeframe" in config


def _config_models(cls=ConfigModel):
    for sub in cls.__subclasses__():
        yield sub
        yield from _config_models(sub)


def test_config_model_no_name_conflicts():
    # Settings with these names would conflict with regular attributes and methods.
    for model in _config_models():
        assert not set(model.model_fields) & set(dir(ConfigModel)), model.__name__
