# Plugins

--8<-- "includes/pairlists.md"
--8<-- "includes/protections.md"

## Custom plugins

You can use your own Pairlist Handlers and Protections without modifying the freqtrade source code by placing them in the `user_data/plugins` directory.
Both plugin types share this directory. Files must be placed directly in it, as sub-directories are not searched.

Pairlist Handlers must inherit from `IPairList`, Protections from `IProtection` - or from one of the existing implementations.
To use a plugin, specify its class name as `method`, the same way as for built-in plugins.

``` python title="user_data/plugins/my_plugins.py"
from freqtrade.plugins.pairlist.VolumePairList import VolumePairList
from freqtrade.plugins.protections.cooldown_period import CooldownPeriod


class MyPairList(VolumePairList):
    """Use as {"method": "MyPairList", ...} in the "pairlists" configuration"""


class MyProtection(CooldownPeriod):
    """Use as {"method": "MyProtection", ...} in the "protections" property of your strategy"""
```

Please refer to the developer documentation for details on how to implement [Pairlist Handlers](developer.md#pairlists) and [Protections](developer.md#protections).

!!! Warning "Plugins are executed as code"
    Plugins are regular python files, and are executed with the same permissions as freqtrade itself. This can be a security risk if untrusted files reside in this directory.
    Listing the available pairlists (for example in freqUI) will load all python files in `user_data/plugins`, executing all module-level code - even for plugins that are not part of your configuration.
    Only use plugins from sources you trust, and review the code before placing it in this directory.

!!! Note "Overriding built-in plugins"
    `user_data/plugins` is searched before the built-in plugins. A custom plugin with the same class name as a built-in plugin will therefore be used instead of the built-in one. We recommend to use unique names to avoid confusion.
