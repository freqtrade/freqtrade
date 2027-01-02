from collections.abc import Iterator, MutableMapping, Sequence
from dataclasses import dataclass
from enum import Enum
from types import UnionType
from typing import TYPE_CHECKING, Annotated, Any, Self, TypeVar, Union, get_args, get_origin

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, GetCoreSchemaHandler
from pydantic_core import core_schema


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
        if self.nullable:
            return handler(source)
        # None only represents the missing setting - it's not a valid value.
        return handler(Union[tuple(a for a in get_args(source) if a is not type(None))])  # noqa: UP007


# Setting without default. The attribute is None if the setting is missing,
# but the configuration can't contain an explicit null.
OptionalSetting = Annotated[T | None, _NoDefault()]
# Same as OptionalSetting - but the configuration may contain an explicit null.
NullableSetting = Annotated[T | None, _NoDefault(nullable=True)]


class ConfigModel(BaseModel, MutableMapping[str, Any]):
    """
    Base class for all configuration sections.
    Settings are available as (typed) attributes, as well as through the dict interface.

    The dict interface only contains settings which have been set explicitly, while attributes
    fall back to the default of the setting (None for settings without default).
    Unknown keys are kept, and should be accessed through the dict interface.

    Assigned values are not validated. Dictionaries assigned to a section are converted to the
    section's model - so later changes to the original dictionary don't impact the configuration.
    """

    # Strict - so values are validated as they are, without coercion (e.g. "5" for an int).
    model_config = ConfigDict(extra="allow", strict=True)

    @classmethod
    def from_dict(cls, data: MutableMapping[str, Any]) -> Self:
        """Create the model from a dictionary - without validating it."""
        config = cls.model_construct()
        for name, field in cls.model_fields.items():
            if not field.is_required():
                config.__dict__[name] = _to_section(field.annotation, config.__dict__[name])
        config.update(data)
        return config

    def to_dict(self) -> dict[str, Any]:
        """Convert to a regular dictionary, including all subsections. Use this to serialize."""
        # Values may not match the model, as they're not validated on assignment.
        return self.model_dump(exclude_unset=True, warnings=False)

    @classmethod
    def has_default(cls, name: str) -> bool:
        """True if the setting has a default that's added to the configuration if it's missing."""
        field = cls.model_fields[name]
        return not field.is_required() and not any(
            isinstance(m, _NoDefault) for m in field.metadata
        )

    def __getitem__(self, key: str) -> Any:
        if key in type(self).model_fields:
            if key in self.model_fields_set:
                return self.__dict__[key]
        elif self.model_extra is not None:
            return self.model_extra[key]
        raise KeyError(key)

    def __setitem__(self, key: str, value: Any) -> None:
        if field := type(self).model_fields.get(key):
            self.__dict__[key] = _to_section(field.annotation, value)
            self.model_fields_set.add(key)
        else:
            if self.model_extra is None:
                # Models with extra="forbid". Keep the key, so validation can complain about it.
                object.__setattr__(self, "__pydantic_extra__", {})
            self.model_extra[key] = value  # type: ignore[index]

    def __delitem__(self, key: str) -> None:
        if key not in self:
            raise KeyError(key)
        if field := type(self).model_fields.get(key):
            self.model_fields_set.remove(key)
            del self.__dict__[key]
            if not field.is_required():
                default = field.get_default(call_default_factory=True)
                self.__dict__[key] = _to_section(field.annotation, default)
        elif self.model_extra is not None:
            del self.model_extra[key]

    def __iter__(self) -> Iterator[str]:  # type: ignore[override]
        yield from (key for key in type(self).model_fields if key in self.model_fields_set)
        yield from self.model_extra or {}

    def __len__(self) -> int:
        return sum(1 for _ in self)

    def __contains__(self, key: object) -> bool:
        if key in type(self).model_fields:
            return key in self.model_fields_set
        return key in (self.model_extra or {})

    def __eq__(self, other: object) -> bool:
        return MutableMapping.__eq__(self, other)

    def __repr__(self) -> str:
        return repr(self.to_dict())

    __str__ = __repr__

    def copy(self) -> Self:  # type: ignore[override]
        """Shallow copy, same as dict.copy()"""
        return self.model_copy()

    if not TYPE_CHECKING:
        # Hidden from type checkers, which would otherwise allow assigning unknown attributes.
        def __setattr__(self, name: str, value: Any) -> None:
            if name in type(self).model_fields:
                self[name] = value
            else:
                super().__setattr__(name, value)

        def __delattr__(self, name: str) -> None:
            if name in type(self).model_fields:
                if name not in self:
                    raise AttributeError(name)
                del self[name]
            else:
                super().__delattr__(name)


def _to_section(annotation: Any, value: Any) -> Any:
    """
    Convert dictionaries to the config section (ConfigModel) the setting is declared as.
    This makes attribute access work for nested settings (e.g. `config.exchange.name`).

    Sample, for `exchange: OptionalSetting[ExchangeConfig]`:
    >>> _to_section(annotation, {"name": "binance"})  # returns an ExchangeConfig instance

    Also converts sections within lists (`list[PairlistConfig]`) and dictionaries
    (`dict[str, InformativeExchangeConfig]`).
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
    elif isinstance(annotation, type) and issubclass(annotation, ConfigModel):
        return annotation.from_dict(value)
    return value
