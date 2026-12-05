"""B5 repro: @tool metadata (read_only/concurrent_safe, func attr, warnings)."""

from __future__ import annotations

import logging

from novakit.tools import registry as registry_module
from novakit.tools.registry import ToolRegistry
from novakit.tools.registry import tool as tool_decorator


def test_b5_read_only_settable_via_decorator_and_direct() -> None:
    @tool_decorator(read_only=False, concurrent_safe=False)
    def _w() -> str:
        """W."""
        return "ok"

    reg = ToolRegistry()
    reg.register(_w)
    got = reg.get("_w")
    assert got is not None
    assert got.read_only is False
    assert got.concurrent_safe is False

    def _d() -> str:
        return "ok"

    reg.register_direct("d", "desc", _d, {}, read_only=False, concurrent_safe=False)
    assert reg.get("d").read_only is False  # type: ignore[union-attr]
    assert reg.get("d").concurrent_safe is False  # type: ignore[union-attr]


def test_b5_register_finds_metadata_when_decorator_name_differs() -> None:
    @tool_decorator(
        name="aliased",
        description="aliased desc",
        parameters={"properties": {"x": {}}, "required": ["x"]},
    )
    def _orig_name() -> str:
        return "ok"

    reg = ToolRegistry()
    reg.register(_orig_name)
    got = reg.get("aliased")
    assert got is not None
    assert got.description == "aliased desc"
    assert got.params_schema == {"properties": {"x": {}}, "required": ["x"]}


def test_b5_empty_desc_and_schema_warns(caplog) -> None:
    def _bare2(x: int) -> int:
        return x + 1

    reg = ToolRegistry()
    with caplog.at_level(logging.WARNING):
        reg.register(_bare2)
    assert any(
        "aliased" in r.message
        or "description" in r.message.lower()
        or "_bare2" in r.message
        for r in caplog.records
    )


def test_b5_global_overwrite_by_different_func_warns(caplog) -> None:
    def _f1() -> str:
        return "1"

    def _f2() -> str:
        return "2"

    with caplog.at_level(logging.WARNING):
        tool_decorator(name="dup-name")(_f1)
        tool_decorator(name="dup-name")(_f2)
    assert any("dup-name" in r.message for r in caplog.records)
    registry_module._tool_metadata.pop("dup-name", None)
