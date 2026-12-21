"""Declarative structural-primitive registry for infergen.acceleration.

Each registered primitive is a self-contained vertical slice declaring:
  - Structural matcher (IR / submodule / parameter shape only; never class or model names)
  - Fail-closed semantic certification callable
  - Certified single-step / chunk reference module class
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class PrimitiveSpec:
    name: str
    family: str
    match: Callable[[Any], bool]
    certify: Callable[[Any], Any]
    step_cls: type
    description: str = ""


class PrimitiveRegistry:
    def __init__(self) -> None:
        self._specs: dict[str, PrimitiveSpec] = {}

    def register(self, spec: PrimitiveSpec) -> PrimitiveSpec:
        existing = self._specs.get(spec.name)
        if existing is not None:
            if existing == spec:
                return existing
            raise ValueError(f"conflicting primitive registration for '{spec.name}'")
        self._specs[spec.name] = spec
        return spec

    def get(self, name: str) -> PrimitiveSpec:
        return self._specs[name]

    def list_specs(self) -> tuple[PrimitiveSpec, ...]:
        return tuple(self._specs.values())

    def registered_names(self) -> tuple[str, ...]:
        return tuple(self._specs.keys())

    def match_module(self, module: Any) -> PrimitiveSpec | None:
        for spec in self._specs.values():
            if spec.match(module):
                return spec
        return None

    def certify_module(self, module: Any) -> tuple[PrimitiveSpec, Any] | None:
        spec = self.match_module(module)
        if spec is None:
            return None
        return spec, spec.certify(module)


REGISTRY = PrimitiveRegistry()
