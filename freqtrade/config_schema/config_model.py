from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from types import UnionType, new_class
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    ClassVar,
    Self,
    TypeVar,
    Union,
    get_args,
    get_origin,
)

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, GetCoreSchemaHandler
from pydantic.fields import FieldInfo
from pydantic_core import core_schema
from typing_extensions import TypeIs


T = TypeVar("T")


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
        if self.nullable or type(None) not in get_args(source):
            return handler(source)
        # None only represents the missing setting - it's not a valid value.
        return handler(Union[tuple(a for a in get_args(source) if a is not type(None))])  # noqa: UP007


# Setting without default. The attribute is None if the setting is missing,
# but the configuration can't contain an explicit null.
OptionalSetting = Annotated[T | None, _NoDefault()]
# Same as OptionalSetting - but the configuration may contain an explicit null.
NullableSetting = Annotated[T | None, _NoDefault(nullable=True)]
# Section (ConfigModel) of the configuration. Whether it's mandatory depends on the runmode, and
# is defined in get_required_settings().
# If it's missing, the attribute is a read-only section without any settings. Nested settings can
# therefore be read without checking for the section first, and return their own default.
Section = Annotated[T, Field(default=None), _NoDefault()]


def has_default(field: FieldInfo) -> bool:
    """True if the setting has a default that's added to the configuration if it's missing."""
    return not field.is_required() and not any(isinstance(m, _NoDefault) for m in field.metadata)


class _ValidationModel(BaseModel):
    """Base class for the pydantic models used to validate the configuration."""

    # Strict - so values are validated as they are, without coercion (e.g. "5" for an int).
    model_config = ConfigDict(extra="allow", strict=True)


class ConfigModel(dict[str, Any]):
    """
    Base class for all configuration sections.
    This is a regular dictionary, which also provides its settings as (typed) attributes.

    Settings are declared like the fields of a pydantic model. A pydantic model
    (`ft_validation_model`) is created from this declaration, and is used to validate the
    configuration and to generate the json schema.

    The dictionary only contains settings which have been set explicitly, while attributes
    fall back to the default of the setting (None for settings without default, and an empty
    section for sections). These defaults are not part of the configuration - sections are
    therefore read-only until they're assigned, and modifying other defaults has no effect.
    Unknown keys are only available through the dictionary.

    Assigned values are not validated. Dictionaries assigned to a section are converted to the
    section's class - so later changes to the original dictionary don't impact the configuration.
    This only happens on assignment - items added to an existing list or dictionary of sections
    (e.g. `config.pairlists.append({})`) are not converted.
    """

    ft_validation_model: ClassVar[type[BaseModel]] = _ValidationModel
    model_fields: ClassVar[dict[str, FieldInfo]] = {}
    # Set for sections which are not part of the configuration.
    _ft_read_only: bool = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        namespace = {k: v for k, v in vars(cls).items() if k not in ("__dict__", "__weakref__")}
        cls.ft_validation_model = new_class(
            cls.__name__, (cls.ft_validation_model,), exec_body=lambda ns: ns.update(namespace)
        )
        cls.model_fields = cls.ft_validation_model.model_fields
        # Replace the field declarations with properties reading from the dictionary.
        for name, field in cls.model_fields.items():
            setattr(cls, name, _setting_property(name, field))

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source: Any, handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        return handler(cls.ft_validation_model)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__()
        self.update(*args, **kwargs)

    def __getstate__(self) -> None:
        # Copies are independent of the configuration, so they're not read-only.
        return None

    def __setitem__(self, key: str, value: Any) -> None:
        if self._ft_read_only:
            raise TypeError(
                f"Can't set '{key}', as this {type(self).__name__} is not part of the "
                "configuration. Please assign the section first."
            )
        if isinstance(value, ConfigModel) and value._ft_read_only:
            value = value.copy()
        if field := type(self).model_fields.get(key):
            value = _to_section(field.annotation, value)
        super().__setitem__(key, value)

    # The methods of dict don't use __setitem__, so sections wouldn't be converted.
    def update(self, *args: Any, **kwargs: Any) -> None:
        for key, value in dict(*args, **kwargs).items():
            self[key] = value

    def setdefault(self, key: str, default: Any = None) -> Any:
        if key not in self:
            self[key] = default
        return self[key]

    def __ior__(self, other: Any) -> Self:  # type: ignore[override]
        self.update(other)
        return self

    # dict would return a regular dictionary.
    def __or__(self, other: Any) -> Self:  # type: ignore[override]
        if not isinstance(other, dict):
            return NotImplemented
        new = self.copy()
        new.update(other)
        return new

    def __ror__(self, other: Any) -> Self:  # type: ignore[override]
        if not isinstance(other, dict):
            return NotImplemented
        new = type(self)(other)
        new.update(self)
        return new

    def copy(self) -> Self:
        return type(self)(self)

    if not TYPE_CHECKING:
        # Hidden from type checkers, which would otherwise allow assigning unknown attributes.
        def __setattr__(self, name: str, value: Any) -> None:
            if name not in type(self).model_fields:
                raise AttributeError(f"{type(self).__name__} has no setting '{name}'.")
            self[name] = value

        def __delattr__(self, name: str) -> None:
            if name not in type(self).model_fields or name not in self:
                raise AttributeError(f"{type(self).__name__} has no setting '{name}'.")
            del self[name]


def _is_section(annotation: Any) -> TypeIs[type[ConfigModel]]:
    return isinstance(annotation, type) and issubclass(annotation, ConfigModel)


def _setting_property(name: str, field: FieldInfo) -> property:
    """
    Property returning the setting from the dictionary, or its default if it's not set.
    Properties are a lot faster than __getattr__ - which is only called after a failed lookup.
    """
    default_is_none = not field.is_required() and field.default is None
    default_section: ConfigModel | None = None
    if _is_section(field.annotation) and not field.is_required():
        # Can be shared, as it's read-only.
        default_section = field.annotation(field.default or {})
        object.__setattr__(default_section, "_ft_read_only", True)

    def get_setting(self: ConfigModel) -> Any:
        try:
            return self[name]
        except KeyError:
            if default_section is not None:
                return default_section
            if default_is_none:
                return None
            if field.is_required():
                raise AttributeError(f"{type(self).__name__}.{name} is not set.") from None
            # Create a new object every time, so mutable defaults are not shared.
            return _to_section(field.annotation, field.get_default(call_default_factory=True))

    return property(get_setting, doc=field.description)


def _to_section(annotation: Any, value: Any) -> Any:
    """
    Convert dictionaries to the config section (ConfigModel) the setting is declared as.
    This makes attribute access work for nested settings (e.g. `config.exchange.name`).

    Sample, for `exchange: OptionalSetting[ExchangeConfig]`:
    >>> _to_section(annotation, {"name": "binance"})  # returns an ExchangeConfig instance

    Also converts sections within lists (`list[PairlistConfig]`) and dictionaries
    (`dict[str, InformativeExchangeConfig]`), and sections of a different class.
    :param annotation: Type annotation of the setting
    :param value: Value assigned to the setting
    :return: The converted value - or the original object if there's nothing to convert.
    """
    if not isinstance(value, dict | list):
        return value
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin is Annotated:
        return _to_section(args[0], value)
    if origin in (Union, UnionType):
        for arg in args:
            if (section := _to_section(arg, value)) is not value:
                return section
    elif isinstance(value, list):
        if origin is list:
            items = [_to_section(args[0], item) for item in value]
            # Keep the original list unless it contains sections
            if any(new is not old for new, old in zip(items, value, strict=True)):
                return items
    elif origin is dict:
        sections = {key: _to_section(args[1], item) for key, item in value.items()}
        if any(sections[key] is not item for key, item in value.items()):
            return sections
    elif _is_section(annotation) and not isinstance(value, annotation):
        return annotation(value)
    return value
