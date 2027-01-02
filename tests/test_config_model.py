from copy import deepcopy

import cloudpickle
import pytest
import rapidjson

from freqtrade.config_schema import FtConfig
from freqtrade.config_schema.config_model import ConfigModel
from freqtrade.config_schema.config_schema import (
    CoingeckoConfig,
    ExchangeConfig,
    InformativeExchangeConfig,
    PairlistConfig,
    TelegramNotificationSettings,
)


@pytest.fixture
def config(default_conf_usdt) -> FtConfig:
    return FtConfig.from_dict(default_conf_usdt)


def test_config_model_from_dict_to_dict(default_conf_usdt, config):
    default_conf_usdt["my_strategy_setting"] = {"value": 5}
    config = FtConfig.from_dict(default_conf_usdt)
    assert config == default_conf_usdt
    assert default_conf_usdt == config

    result = config.to_dict()
    assert type(result) is dict
    assert type(result["exchange"]) is dict
    assert type(result["pairlists"][0]) is dict
    assert result == default_conf_usdt
    # Converting allows serialization - which isn't possible with the model itself.
    with pytest.raises(TypeError):
        rapidjson.dumps(config.exchange)
    assert (
        rapidjson.loads(rapidjson.dumps(config.exchange.to_dict())) == default_conf_usdt["exchange"]
    )
    assert str(config.exchange) == str(config.exchange.to_dict())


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
    assert "liquidation_buffer" not in config.to_dict()

    # Default sections
    telegram = FtConfig.from_dict({"telegram": {}}).telegram
    assert isinstance(telegram.notification_settings, TelegramNotificationSettings)
    assert telegram.notification_settings.entry_fill == "off"

    # Required setting
    exchange = ExchangeConfig.from_dict({})
    with pytest.raises(AttributeError, match="name"):
        _ = exchange.name

    # Mutable defaults are not shared
    FtConfig.from_dict({}).spaces.append("buy")
    assert FtConfig.from_dict({}).spaces == ["default"]


def test_config_model_dict_interface():
    config = ExchangeConfig.from_dict({"name": "binance", "other": 1})
    assert list(config) == list(config.keys()) == ["name", "other"]
    assert list(config.values()) == ["binance", 1]
    assert len(config) == 2
    assert {**config} == dict(config) == {"name": "binance", "other": 1}
    assert not ExchangeConfig.from_dict({})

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
    config = FtConfig.from_dict({})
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
    assert config.to_dict()["informative_exchanges"] == {"kraken": {"trading_mode": "spot"}}

    # Existing sections and lists without sections are kept as they are.
    exchange = config.exchange
    config["exchange"] = exchange
    assert config.exchange is exchange
    whitelist = ["ETH/USDT"]
    config.exchange["pair_whitelist"] = whitelist
    assert config.exchange.pair_whitelist is whitelist

    # Unknown keys aren't lost for models which don't allow them - so validation will fail.
    coingecko = CoingeckoConfig.from_dict({"unknown": 1})
    assert coingecko.to_dict() == {"unknown": 1}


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
    # Settings with these names would hide the dict interface.
    for model in _config_models():
        assert not set(model.model_fields) & set(dir(ConfigModel)), model.__name__
