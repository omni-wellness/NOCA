"""Strict model base and omitted-field support."""

# Modified by Omni Wellness, December 2026: plain values are not examined further.

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from enum import Enum
import json
from types import MappingProxyType
from typing import Any, TypeVar, Union

from pydantic import BaseModel, ConfigDict, field_serializer
from pydantic_core import CoreSchema
from pydantic.json_schema import GetJsonSchemaHandler, JsonSchemaValue
from pydantic.json_schema import SkipJsonSchema


CONTRACT_VERSION = 1


class UnsetType:
    """Singleton marker for an omitted field.

    JSON input cannot construct this type.  The marker is excluded from JSON
    Schema and removed by :func:`wire_value`.
    """

    __slots__ = ()

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __repr__(self) -> str:
        return "UNSET"


UNSET = UnsetType()
T = TypeVar("T")
Omittable = Union[T, SkipJsonSchema[UnsetType]]


class FrozenList(Sequence[object]):
    """List-shaped JSON value whose contents cannot change after validation."""

    __slots__ = ("_values",)

    def __init__(self, values=()) -> None:
        object.__setattr__(self, "_values", tuple(values))

    def __getitem__(self, index):
        value = self._values[index]
        if isinstance(index, slice):
            return type(self)(value)
        return value

    def __len__(self) -> int:
        return len(self._values)

    def __iter__(self):
        return iter(self._values)

    def __repr__(self) -> str:
        return repr(list(self._values))

    def __eq__(self, other):
        if isinstance(other, Sequence) and not isinstance(
            other, (str, bytes, bytearray)
        ):
            return self._values == tuple(other)
        return NotImplemented

    __hash__ = None

    def _immutable(self, *args, **kwargs):
        raise TypeError("contract collections are immutable")

    __setattr__ = _immutable
    __setitem__ = _immutable
    __delitem__ = _immutable
    __iadd__ = _immutable
    __imul__ = _immutable
    append = _immutable
    clear = _immutable
    extend = _immutable
    insert = _immutable
    pop = _immutable
    remove = _immutable
    reverse = _immutable
    sort = _immutable

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


class FrozenDict(Mapping[object, object]):
    """Object-shaped JSON value whose contents cannot change after validation."""

    __slots__ = ("_values",)

    def __init__(self, values=()) -> None:
        object.__setattr__(self, "_values", MappingProxyType(dict(values)))

    def __getitem__(self, key: object) -> object:
        return self._values[key]

    def __iter__(self):
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __repr__(self) -> str:
        return repr(dict(self._values))

    def __eq__(self, other):
        if isinstance(other, Mapping):
            return self._values == other
        return NotImplemented

    __hash__ = None

    def _immutable(self, *args, **kwargs):
        raise TypeError("contract collections are immutable")

    __setattr__ = _immutable
    __setitem__ = _immutable
    __delitem__ = _immutable
    __ior__ = _immutable
    clear = _immutable
    pop = _immutable
    popitem = _immutable
    setdefault = _immutable
    update = _immutable

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


def _freeze_value(value: object) -> object:
    if isinstance(value, FrozenList | FrozenDict):
        return value
    if isinstance(value, list):
        return FrozenList(_freeze_value(item) for item in value)
    if isinstance(value, dict):
        return FrozenDict(
            (key, _freeze_value(item)) for key, item in value.items()
        )
    return value


def _serialize_frozen_value(value: object) -> object:
    if isinstance(value, FrozenList):
        return [_serialize_frozen_value(item) for item in value]
    if isinstance(value, FrozenDict):
        return {
            key: _serialize_frozen_value(item) for key, item in value.items()
        }
    return value


class StrictModel(BaseModel):
    """Base for closed, immutable contract messages."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
        validate_default=True,
        frozen=True,
        arbitrary_types_allowed=True,
        populate_by_name=False,
    )

    def model_post_init(self, context: object) -> None:
        del context
        for name, field in type(self).model_fields.items():
            value = getattr(self, name)
            if (
                isinstance(field.json_schema_extra, dict)
                and field.json_schema_extra.get("set_like")
            ):
                if not isinstance(value, Sequence) or isinstance(
                    value, (str, bytes, bytearray)
                ):
                    raise TypeError("set-like contract field must be a sequence")
                seen: set[str] = set()
                for item in value:
                    canonical = json.dumps(
                        wire_value(item),
                        ensure_ascii=False,
                        allow_nan=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                    if canonical in seen:
                        raise ValueError(
                            f"{name} contains a duplicate set-like member"
                        )
                    seen.add(canonical)
            object.__setattr__(self, name, _freeze_value(getattr(self, name)))

    @field_serializer("*", mode="wrap", check_fields=False)
    def _serialize_contract_field(self, value, handler):
        return handler(_serialize_frozen_value(value))

    @classmethod
    def __get_pydantic_json_schema__(
        cls,
        core_schema: CoreSchema,
        handler: GetJsonSchemaHandler,
    ) -> JsonSchemaValue:
        schema = handler(core_schema)

        def rewrite(value: Any) -> None:
            if isinstance(value, dict):
                if value.pop("set_like", False):
                    value["uniqueItems"] = True
                    value["x-set-like"] = True
                for item in value.values():
                    rewrite(item)
            elif isinstance(value, list):
                for item in value:
                    rewrite(item)

        rewrite(schema)
        return schema

    def to_wire(self) -> dict[str, object]:
        value = wire_value(self)
        if not isinstance(value, dict):
            raise TypeError("contract model did not serialize to an object")
        return value

_PLAIN = frozenset({str, int, float, bool, type(None)})


def wire_value(value: object) -> object:
    """Convert contract values to JSON-compatible data while omitting UNSET."""

    # Most of a window's state is plain values; the checks below are slow and change none of them.
    if type(value) in _PLAIN:
        return value
    if value is UNSET:
        return UNSET
    if isinstance(value, BaseModel):
        result: dict[str, object] = {}
        for name, field in type(value).model_fields.items():
            serialized = wire_value(getattr(value, name))
            if serialized is not UNSET:
                if isinstance(field.json_schema_extra, dict) and field.json_schema_extra.get(
                    "set_like"
                ):
                    if not isinstance(serialized, list):
                        raise TypeError("set-like contract field must serialize to a list")
                    serialized = sorted(
                        serialized,
                        key=lambda item: json.dumps(
                            item,
                            ensure_ascii=False,
                            allow_nan=False,
                            sort_keys=True,
                            separators=(",", ":"),
                        ),
                    )
                key = field.serialization_alias or field.alias or name
                result[key] = serialized
        return result
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, bytes):
        return base64.b64encode(value).decode("ascii")
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            serialized = wire_value(item)
            if serialized is not UNSET:
                result[str(key)] = serialized
        return result
    if isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    ):
        result = []
        for item in value:
            serialized = wire_value(item)
            if serialized is not UNSET:
                result.append(serialized)
        return result
    return value
