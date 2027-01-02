import pytest

from freqtrade.configuration.config_validation import validate_config_schema
from freqtrade.exceptions import OperationalException
from freqtrade.plugins.protectionmanager import ProtectionManager
from freqtrade.resolvers import PairListResolver, ProtectionResolver
from tests.conftest import get_patched_freqtradebot


CUSTOM_PLUGINS = """
from freqtrade.plugins.pairlist.StaticPairList import StaticPairList
from freqtrade.plugins.protections.cooldown_period import CooldownPeriod


class CustomPairList(StaticPairList):
    pass


class CustomProtection(CooldownPeriod):
    pass
"""


@pytest.fixture
def custom_plugin_conf(default_conf_usdt, tmp_path):
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    (plugin_dir / "custom_plugins.py").write_text(CUSTOM_PLUGINS)
    default_conf_usdt["user_data_dir"] = tmp_path
    return default_conf_usdt


def test_custom_plugins_load(mocker, custom_plugin_conf):
    custom_plugin_conf["pairlists"] = [{"method": "CustomPairList"}]
    custom_plugin_conf["_strategy_protections"] = [
        {"method": "CustomProtection", "stop_duration": 5}
    ]
    validate_config_schema(custom_plugin_conf)

    freqtrade = get_patched_freqtradebot(mocker, custom_plugin_conf)

    assert freqtrade.pairlists.name_list == ["CustomPairList"]
    assert freqtrade.protections.name_list == ["CustomProtection"]


def test_custom_plugins_wrong_type(mocker, custom_plugin_conf):
    # Both plugin types share a directory - but must not be mixed up
    with pytest.raises(OperationalException, match=r"Impossible to load Protection 'CustomPair.*"):
        ProtectionManager(custom_plugin_conf, [{"method": "CustomPairList", "stop_duration": 5}])

    custom_plugin_conf["pairlists"] = [{"method": "CustomProtection"}]
    with pytest.raises(OperationalException, match=r"Impossible to load Pairlist 'CustomProt.*"):
        get_patched_freqtradebot(mocker, custom_plugin_conf)


@pytest.mark.parametrize(
    "resolver,expected,builtin",
    [
        pytest.param(PairListResolver, "CustomPairList", "StaticPairList", id="pairlist"),
        pytest.param(ProtectionResolver, "CustomProtection", "CooldownPeriod", id="protection"),
    ],
)
def test_custom_plugins_search_all(custom_plugin_conf, resolver, expected, builtin):
    objects = resolver.search_all_objects(custom_plugin_conf, enum_failed=False)
    custom = [o["name"] for o in objects if not o["location_rel"].startswith("<builtin>")]

    assert custom == [expected]
    assert builtin in [o["name"] for o in objects]
