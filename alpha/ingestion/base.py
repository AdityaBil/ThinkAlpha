"""Parser protocol + registry. One parser per source type."""

from __future__ import annotations

from typing import Protocol, TypeVar, runtime_checkable

from alpha.schemas import RawDocument, SourceType


@runtime_checkable
class Parser(Protocol):
    source_type: SourceType

    def parse(self, payload: bytes | str, **meta) -> RawDocument: ...


TParser = TypeVar("TParser", bound=type[Parser])

_REGISTRY: dict[SourceType, type[Parser]] = {}


def register(parser: TParser) -> TParser:
    _REGISTRY[parser.source_type] = parser
    return parser


def get_parser(source_type: SourceType) -> type[Parser]:
    try:
        return _REGISTRY[source_type]
    except KeyError as exc:
        raise KeyError(f"no parser registered for {source_type}") from exc
